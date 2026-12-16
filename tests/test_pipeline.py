"""Fast unit tests (no images, no pretrained weights): python -m pytest tests -q

Each test checks a property that must hold exactly, so a failure always means a real bug.
"""
import os
import sys

import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import data  # noqa: E402
import evaluate as ev  # noqa: E402
from make_submission import to_frame  # noqa: E402
from model import Heads  # noqa: E402
from wise_ft import interpolate  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")


@pytest.fixture(scope="module")
def df():
    return data.load_train_table(ROOT)


# ---------------------------------------------------------------- splits
@pytest.mark.parametrize("kind", ["novelty", "loso_bird", "loso_dog", "loso_reptile"])
def test_novelty_split_holds_out_whole_classes(df, kind):
    k = None if kind == "novelty" else data.SUPER_NAMES.index(kind.split("_")[1])
    s = data.make_novelty_split(df, seed=0, heldout_super=k)
    train, val = set(s["train"]), set(s["val"])
    assert not train & val and train | val == set(df["image"])
    train_df = df[df["image"].isin(train)]
    # no held-out class is ever trained on, and all of its images are in val
    assert not train_df["subclass_index"].isin(s["novel_sub"]).any()
    assert df[df["subclass_index"].isin(s["novel_sub"])]["image"].isin(val).all()
    # every seen subclass is still trained on
    seen = set(df["subclass_index"]) - set(s["novel_sub"])
    assert set(train_df["subclass_index"]) == seen
    expected_novel = 4 * 3 if k is None else 29 + 4 * 2
    assert len(s["novel_sub"]) == expected_novel


def test_committed_splits_match_maker(df):
    """The JSON files in splits/ are what everyone trains on; they must equal what the code would generate."""
    import json
    for kind, maker in data.SPLIT_MAKERS.items():
        path = os.path.join(os.path.dirname(__file__), "..", "splits", f"{kind}_seed0.json")
        if os.path.exists(path):
            with open(path) as f:
                saved = json.load(f)
            fresh = maker(df, seed=0)
            assert saved["train"] == fresh["train"] and saved["val"] == fresh["val"], kind


def test_apply_split_labels(df):
    s = data.make_novelty_split(df, seed=0, heldout_super=2)
    ys = torch.tensor(df["superclass_index"].values)
    yb = torch.tensor(df["subclass_index"].values)
    ys2, yb2 = data.apply_split_labels(df["image"], ys, yb, s)
    assert (ys2[ys == 2] == data.NOVEL_SUPER).all() and (yb2[ys == 2] == data.NOVEL_SUB).all()
    heldout = torch.isin(yb, torch.tensor(s["novel_sub"]))
    assert (yb2[heldout] == data.NOVEL_SUB).all()
    assert (yb2[~heldout] == yb[~heldout]).all() and (ys2[ys != 2] == ys[ys != 2]).all()
    assert (ys == torch.tensor(df["superclass_index"].values)).all(), "input must not be modified"


def test_sub_to_super(df):
    m = data.sub_to_super(df)
    for sub, sup in zip(df["subclass_index"], df["superclass_index"]):
        assert m[sub] == sup
    assert m[data.NOVEL_SUB] == data.NOVEL_SUPER


# ---------------------------------------------------------------- novelty / calibration
def test_auroc():
    s = torch.tensor([3.0, 2.0, 1.0, 0.0])
    novel = torch.tensor([False, False, True, True])
    assert ev.auroc(s, novel) == 1.0 and ev.auroc(-s, novel) == 0.0 and ev.auroc(torch.zeros(4), novel) == 0.5
    assert ev.auroc(s, torch.zeros(4, dtype=torch.bool)) is None


def test_fit_temperature_recovers_true_T():
    torch.manual_seed(0)
    true_logits = torch.randn(4000, 5) * 2
    y = torch.distributions.Categorical(logits=true_logits).sample()
    # logits that are 3x overconfident -> best temperature is ~3
    assert abs(ev.fit_temperature(true_logits * 3, y) - 3.0) < 0.3


def test_choose_tau_separable():
    score = torch.tensor([5.0, 6.0, 7.0, 1.0, 2.0])
    novel = torch.tensor([False, False, False, True, True])
    tau = ev.choose_tau(score, novel, torch.ones(5, dtype=torch.bool))
    assert 2.0 < tau <= 5.0                       # keeps all known, rejects all novel
    assert ev.choose_tau(score[:3], novel[:3], torch.ones(3, dtype=torch.bool)) == -float("inf")  # no novel: no rejection


def test_full_probs_sum_to_one():
    p = ev.full_probs(torch.randn(10), 0.0, 1.0, torch.softmax(torch.randn(10, 4), 1))
    assert p.shape == (10, 5) and torch.allclose(p.sum(1), torch.ones(10), atol=1e-6)


def _toy_context():
    s2s = torch.tensor([0, 1, 2] * 29 + [data.NOVEL_SUPER])     # sub k belongs to super k % 3
    return {"centroids_super": torch.nn.functional.normalize(torch.randn(3, 8), dim=1),
            "centroids_sub": torch.nn.functional.normalize(torch.randn(87, 8), dim=1),
            "sub_to_super": s2s}


def test_posthoc_predict_rules():
    torch.manual_seed(0)
    ctx = _toy_context()
    n = 50
    sup_l, sub_l, z = torch.randn(n, 3), torch.randn(n, 87) * 3, torch.randn(n, 8)
    ph = ev.PostHoc("energy", consistent=True)
    ph.params = {"super": {"T": 1.0, "tau": float(torch.logsumexp(sup_l, 1).median()), "t": 1.0},
                 "sub": {"T": 1.0, "tau": -float("inf"), "t": 1.0}}
    sp, bp, ps, pb = ph.predict(sup_l, sub_l, z, ctx)
    assert (sp == data.NOVEL_SUPER).sum() > 0
    assert (bp[sp == data.NOVEL_SUPER] == data.NOVEL_SUB).all(), "novel super must imply novel sub"
    known = sp != data.NOVEL_SUPER
    assert (ctx["sub_to_super"][bp[known]] == sp[known]).all(), "consistent: sub must be a child of predicted super"
    assert torch.allclose(ps.sum(1), torch.ones(n), atol=1e-5) and torch.allclose(pb.sum(1), torch.ones(n), atol=1e-5)
    assert (pb[:, -1] >= ps[:, -1] - 1e-6).all(), "p(novel sub) >= p(novel super)"


def test_posthoc_fit_rejects_synthetic_novel():
    """Known images: one large logit. Novel images: flat logits. Fit must learn to reject the flat ones."""
    torch.manual_seed(0)
    n_known, n_novel = 300, 100
    ys = torch.randint(0, 3, (n_known,))
    yb = ys + 3 * torch.randint(0, 29, (n_known,))
    sup_l = torch.cat([torch.nn.functional.one_hot(ys, 3) * 8.0, torch.zeros(n_novel, 3)]) + 0.1 * torch.randn(400, 3)
    sub_l = torch.cat([torch.nn.functional.one_hot(yb, 87) * 8.0, torch.zeros(n_novel, 87)]) + 0.1 * torch.randn(400, 87)
    y_super = torch.cat([ys, torch.full((n_novel,), data.NOVEL_SUPER)])
    y_sub = torch.cat([yb, torch.full((n_novel,), data.NOVEL_SUB)])
    ctx = _toy_context()
    ph = ev.PostHoc("energy").fit(sup_l, sub_l, torch.randn(400, 8), y_super, y_sub, ctx)
    sp, bp, _, _ = ph.predict(sup_l, sub_l, torch.randn(400, 8), ctx)
    m = ev.leaderboard_metrics(sp, bp, y_super, y_sub)
    assert m["super_seen"] > 95 and m["super_unseen"] > 95 and m["sub_unseen"] > 95


# ---------------------------------------------------------------- WiSE-FT
def test_interpolate_endpoints_and_midpoint():
    a = Heads(16).state_dict()
    b = {k: v + 1.0 for k, v in a.items()}
    for k in a:
        assert torch.equal(interpolate(a, b, 0.0)[k], a[k])
        assert torch.equal(interpolate(a, b, 1.0)[k], b[k])
        assert torch.allclose(interpolate(a, b, 0.5)[k], a[k] + 0.5)
    with pytest.raises(ValueError):
        interpolate(a, {**b, "extra": torch.zeros(1)}, 0.5)


def test_interpolated_model_is_interpolated_function():
    """For heads (linear in their weights given fixed buffers), logits at alpha are a lerp of the endpoint logits."""
    torch.manual_seed(0)
    h0, h1 = Heads(16), Heads(16)
    h1.mu.copy_(h0.mu); h1.sigma.copy_(h0.sigma)
    h = Heads(16)
    h.load_state_dict(interpolate(h0.state_dict(), h1.state_dict(), 0.3))
    z = torch.randn(5, 16)
    with torch.no_grad():
        assert torch.allclose(h(z)[1], 0.7 * h0(z)[1] + 0.3 * h1(z)[1], atol=1e-5)


# ---------------------------------------------------------------- submission
def test_submission_format_checks():
    names = [f"{i}.jpg" for i in range(4)]
    df = to_frame(names, torch.tensor([0, 1, 3, 2]), torch.tensor([5, 87, 87, 9]))
    assert list(df.columns) == ["image", "superclass_index", "subclass_index"]
    with pytest.raises(AssertionError):
        to_frame(names, torch.tensor([0, 1, 3, 2]), torch.tensor([5, 87, 4, 9]))   # novel super, known sub
    with pytest.raises(AssertionError):
        to_frame(names, torch.tensor([0, 1, 4, 2]), torch.tensor([5, 87, 87, 9]))  # super index out of range


def test_test_image_order():
    names = data.list_test_images(ROOT) if os.path.isdir(os.path.join(ROOT, "test_images")) else None
    if names is None:
        pytest.skip("test_images/ not unzipped")
    assert names[:3] == ["0.jpg", "1.jpg", "2.jpg"] and names[-1] == f"{len(names) - 1}.jpg"


# ---------------------------------------------------------------- analysis.py (proposal: prototypes, prior shift)
def test_prototype_accuracy_separable_and_chance():
    from analysis import prototype_accuracy
    g = torch.Generator().manual_seed(0)
    means = torch.randn(4, 16, generator=g) * 10
    y = torch.arange(4).repeat_interleave(20)
    z = means[y] + 0.1 * torch.randn(80, 16, generator=g)
    r = prototype_accuracy(torch.randn(200, 16, generator=g), z, y, shots=(1,), episodes=5)
    assert r["1shot"] == 100.0 and r["n_classes"] == 4
    noise = torch.randn(80, 16, generator=g)        # no class signal -> about chance (25%)
    r = prototype_accuracy(torch.randn(200, 16, generator=g), noise, y, shots=(5,), episodes=50)
    assert 10 < r["5shot"] < 45


def test_em_prior_adaptation_recovers_prior():
    from analysis import em_prior_adaptation
    # two classes, equal training priors; the true test prior is 0.9 / 0.1 and the classifier is calibrated
    g = torch.Generator().manual_seed(0)
    y = (torch.rand(20000, generator=g) < 0.1).long()
    x = torch.randn(20000, generator=g) + 2.0 * y            # class 1 shifted by 2
    lik = torch.stack([torch.exp(-0.5 * x ** 2), torch.exp(-0.5 * (x - 2) ** 2)], 1)
    probs = lik / lik.sum(1, keepdim=True)                    # posterior under the 0.5 / 0.5 training prior
    p_new = em_prior_adaptation(probs, torch.tensor([0.5, 0.5]))
    assert abs(float(p_new.mean(0)[1]) - 0.1) < 0.02
    assert (p_new.argmax(1) == y).float().mean() > (probs.argmax(1) == y).float().mean()


def test_scratch_backbone_shape_and_determinism():
    from model import load_backbone
    a, spec = load_backbone("scratch")
    b, _ = load_backbone("scratch")
    x = torch.randn(2, 3, spec["size"], spec["size"])
    assert a(x).shape == (2, 768)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
