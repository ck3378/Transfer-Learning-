"""Superclass rejection with a k-nearest-neighbour score (Sun et al. 2022, "Out-of-distribution detection with deep
nearest neighbors"), replacing the head-based score (energy / msp / centroid) at the SUPERCLASS level only.

Why: head-based scores confuse "new breed of a known animal" with "new animal". On the novelty split, DINOv2 + energy
rejected 19% of held-out-breed images at the superclass level, and 42.5% of the test set overall. The kNN score asks
"is this image close to ANY training image?"; a new dog breed is still close to other dogs, a new animal is not.

    s_knn(x) = cos(z(x), k-th nearest training feature)       (raw backbone features, L2-normalized)
    super = novel  iff  s_knn(x) < tau_knn

tau_knn is fit on the leave-one-superclass-out splits only (balanced accuracy, median over the 3 folds), so no test
labels or leaderboard numbers are used. The subclass level keeps the run's own score; its threshold is refit on the
novelty split given the new superclass rule.

    python knn_super.py --backbone dinov2 --out . --root data [--k 10]          # kNN superclass rule (v3)
    python knn_super.py --backbone dinov2 --out . --root data --super_rule gate  # ImageNet gate (v4, imagenet_gate.py)
    python knn_super.py --backbone dinov2 --super_rule gate --gate_models beitv2_l --tiebreak_knn --tag v5_beitknn  # v5
Writes submissions/<backbone>_lp_novelty_s0_<rule>super.csv and results/<same>.json.
"""
import argparse
import json
import os

import torch
import torch.nn.functional as F

import data
from evaluate import PostHoc, choose_tau, leaderboard_metrics, NOVEL_SUB, NOVEL_SUPER
from make_submission import to_frame, EXPECTED_ROWS
from model import Heads
from run import split_masks

LOSO = ["loso_bird", "loso_dog", "loso_reptile"]


def knn_score(query, bank, k):
    """Cosine similarity to the k-th nearest bank feature (higher = more like the training data)."""
    q, b = F.normalize(query, dim=1), F.normalize(bank, dim=1)
    out = []
    for i in range(0, len(q), 2048):                       # chunked so the similarity matrix stays small
        out.append((q[i:i + 2048] @ b.T).topk(k, dim=1).values[:, -1])
    return torch.cat(out)


def fit_tau_knn(feats, root, seed, k):
    """Balanced-accuracy threshold on each LOSO split (bank = that split's training images), median over folds."""
    taus, folds = [], {}
    for split in LOSO:
        is_val, ys, yb = split_masks(feats, data.get_split(root, split, seed))
        s = knn_score(feats["z"][is_val], feats["z"][~is_val], k)
        new_animal = ys[is_val] == NOVEL_SUPER
        new_breed = (~new_animal) & (yb[is_val] == NOVEL_SUB)
        tau = choose_tau(s, new_animal, torch.ones_like(new_animal), w_seen=0.5)
        taus.append(tau)
        rate = lambda m: round(100 * (s[m] < tau).float().mean().item(), 2)
        folds[split] = {"tau": tau, "reject_seen": rate(~new_animal & ~new_breed),
                        "reject_new_breed": rate(new_breed), "reject_new_animal": rate(new_animal)}
    return float(torch.tensor(taus).median()), folds


class SuperRulePostHoc:
    """Two-level rule: an external superclass rejection mask (kNN or ImageNet gate) at the superclass level, the run's
    PostHoc score at the subclass level. `rej_sup` is a boolean mask over the same rows as the logits."""

    def __init__(self, base: PostHoc):
        self.base = base

    def _sub_scores(self, sub_l, z_std, ctx):
        return self.base._scores("sub", sub_l, z_std, ctx)

    def fit_sub(self, sup_l, sub_l, z_std, y_super, y_sub, ctx, rej_sup):
        kept = ~rej_sup
        sup_pred = torch.where(kept, sup_l.argmax(1), torch.full_like(y_super, NOVEL_SUPER))
        correct = self.base._sub_logits(sub_l, sup_pred, ctx).argmax(1) == y_sub
        s_sub = self._sub_scores(sub_l, z_std, ctx)
        self.tau_sub = choose_tau(s_sub[kept], (y_sub == NOVEL_SUB)[kept], correct[kept], self.base.w["sub"])
        return self

    @torch.no_grad()
    def predict(self, sup_l, sub_l, z_std, ctx, rej_sup):
        super_pred = torch.where(rej_sup, torch.full_like(rej_sup, NOVEL_SUPER, dtype=torch.long), sup_l.argmax(1))
        sub_pred = self.base._sub_logits(sub_l, super_pred, ctx).argmax(1)
        s_sub = self._sub_scores(sub_l, z_std, ctx)
        sub_pred = torch.where(rej_sup | (s_sub < self.tau_sub), torch.full_like(sub_pred, NOVEL_SUB), sub_pred)
        return super_pred, sub_pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--root", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strategy", default="lp", choices=["lp", "ft", "lpft"], help="which run's heads (subclass model)")
    ap.add_argument("--knn_features", default=None, help="frozen features for the superclass kNN (default: --backbone)")
    ap.add_argument("--super_rule", default="knn", choices=["knn", "gate", "mask"],
                    help="mask = precomputed superclass rejection from final_gate.py (v7)")
    ap.add_argument("--consensus_super", action="store_true",
                    help="with --super_rule mask: BEiT+CLIP consensus overrides the head's superclass label")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--gate_tau", type=float, default=0.5, help="ImageNet gate: novel iff mass < this")
    ap.add_argument("--gate_models", nargs="+", default=["supervised"],
                    help="imagenet_gate.MODELS tags whose bird/dog/reptile mass is averaged (v4: supervised; v5: beitv2_l)")
    ap.add_argument("--tiebreak_knn", action="store_true", help="let DINOv2 kNN decide when the gate mass is in --band")
    ap.add_argument("--band", nargs=2, type=float, default=[0.3, 0.7])
    ap.add_argument("--tag", default=None, help="suffix for the output files (default: <super_rule>super)")
    ap.add_argument("--sub_score", default=None, help="subclass score; default = the one run.py picked")
    a = ap.parse_args()

    run = f"{a.backbone}_{a.strategy}_novelty_s{a.seed}"
    ck = os.path.join(a.out, "checkpoints")
    sd = torch.load(os.path.join(ck, run + "_heads.pt"), weights_only=True)
    heads = Heads(sd["mu"].shape[0])          # feature dim from the checkpoint (768, or 1536 for concatenated features)
    heads.load_state_dict(sd)
    heads.eval()
    post = torch.load(os.path.join(ck, run + "_posthoc.pt"), weights_only=False)
    sub_score = a.sub_score or post["best"]
    st = post["states"][sub_score]
    base = PostHoc(sub_score, consistent=st["consistent"])
    base.params, base.w = st["params"], {"super": st["w_seen"]["super"], "sub": st["w_seen"]["sub"]}
    ctx = post["ctx"]

    # heads' features: the frozen backbone for LP, the fine-tuned backbone's re-extracted features for FT / LP-FT
    fname = a.backbone if a.strategy == "lp" else run
    feats = torch.load(os.path.join(a.out, "features", f"{fname}_train.pt"), weights_only=False)
    test = torch.load(os.path.join(a.out, "features", f"{fname}_test.pt"), weights_only=False)
    # the superclass kNN always uses FROZEN features (--knn_features), so changing the subclass model leaves the gate as is
    kf = a.knn_features or a.backbone
    kfeats = torch.load(os.path.join(a.out, "features", f"{kf}_train.pt"), weights_only=False)
    ktest = torch.load(os.path.join(a.out, "features", f"{kf}_test.pt"), weights_only=False)
    assert kfeats["names"] == feats["names"] and ktest["names"] == test["names"]

    is_val, ys, yb = split_masks(feats, data.get_split(a.root, "novelty", a.seed))
    z, ys_v, yb_v = feats["z"][is_val], ys[is_val], yb[is_val]

    # 1. superclass rejection masks for the novelty-split val rows and for test
    info = {"super_rule": a.super_rule}
    if a.super_rule == "knn":    # threshold from the LOSO splits only; bank = novelty-split training images
        tau_knn, folds = fit_tau_knn(kfeats, a.root, a.seed, a.k)
        print(f"tau_knn = {tau_knn:.4f} (k={a.k})")
        for f, r in folds.items():
            print(f"  {f:13s} tau {r['tau']:.4f}  rejected: seen {r['reject_seen']}%  new breed {r['reject_new_breed']}%  "
                  f"new animal {r['reject_new_animal']}%")
        bank = kfeats["z"][~is_val]
        rej_val = knn_score(kfeats["z"][is_val], bank, a.k) < tau_knn
        rej_test = knn_score(ktest["z"], bank, a.k) < tau_knn
        info.update(tau_knn=tau_knn, loso_folds=folds)
    elif a.super_rule == "mask":  # v7: final_gate.py (v4 gate corrected by CLIP; test-informed)
        fg = torch.load(os.path.join(a.out, "features", "final_gate.pt"), weights_only=False)
        rej_val, rej_test = fg["train"][is_val], fg["test"]
        info.update(final_gate=True, train_false_reject=round(100 * fg["train"][is_val].float().mean().item(), 2))
    else:                        # ImageNet-1k head of the supervised ViT: novel iff mass on bird/dog/reptile < 0.5
        from imagenet_gate import gate_path, gate_scores
        m_tr = m_te = 0
        for tag in a.gate_models:                  # average the bird/dog/reptile mass over the gate models
            g_tr = torch.load(gate_path(a.out, "train", tag), weights_only=False)
            g_te = torch.load(gate_path(a.out, "test", tag), weights_only=False)
            assert g_tr["names"] == feats["names"] and g_te["names"] == test["names"]
            m_tr = m_tr + gate_scores(g_tr["logits"])[0] / len(a.gate_models)
            m_te = m_te + gate_scores(g_te["logits"])[0] / len(a.gate_models)
        rej_val, rej_test = m_tr[is_val] < a.gate_tau, m_te < a.gate_tau
        info.update(gate_models=a.gate_models, gate_tau=a.gate_tau,
                    train_false_reject=round(100 * (m_tr < a.gate_tau).float().mean().item(), 2))
        if a.tiebreak_knn:   # uncertain gate (mass in the band) -> DINOv2 kNN decides, threshold from the LOSO splits
            tau_knn, folds = fit_tau_knn(kfeats, a.root, a.seed, a.k)
            bank = kfeats["z"][~is_val]
            lo, hi = a.band
            b_val = (m_tr[is_val] > lo) & (m_tr[is_val] < hi)
            b_te = (m_te > lo) & (m_te < hi)
            rej_val = torch.where(b_val, knn_score(kfeats["z"][is_val], bank, a.k) < tau_knn, rej_val)
            rej_test = torch.where(b_te, knn_score(ktest["z"], bank, a.k) < tau_knn, rej_test)
            info.update(tiebreak_knn=True, band=a.band, tau_knn=tau_knn, n_test_in_band=int(b_te.sum()))
            print(f"kNN tiebreaker: {int(b_te.sum())} test images in band {a.band}, tau_knn {tau_knn:.4f}")
        print(f"ImageNet gate: rejects {info['train_false_reject']}% of training images (all known superclasses)")

    # 2. novelty split: refit the subclass threshold given the superclass rule; 2-fold cross-fit report
    with torch.no_grad():
        sup_l, sub_l = heads(z)
    z_std = (z - heads.mu) / heads.sigma
    g = torch.Generator().manual_seed(a.seed)
    fold = torch.randperm(len(z), generator=g) % 2 == 0
    sp_all, bp_all = torch.empty_like(ys_v), torch.empty_like(yb_v)
    for f in (fold, ~fold):
        ph = SuperRulePostHoc(base).fit_sub(sup_l[~f], sub_l[~f], z_std[~f], ys_v[~f], yb_v[~f], ctx, rej_val[~f])
        sp_all[f], bp_all[f] = ph.predict(sup_l[f], sub_l[f], z_std[f], ctx, rej_val[f])
    crossfit = leaderboard_metrics(sp_all, bp_all, ys_v, yb_v)
    print("novelty val (2-fold cross-fit):", crossfit)

    # 3. final: subclass threshold fit on all of val, predict test
    ph = SuperRulePostHoc(base).fit_sub(sup_l, sub_l, z_std, ys_v, yb_v, ctx, rej_val)
    with torch.no_grad():
        tsup_l, tsub_l = heads(test["z"])
    sp, bp = ph.predict(tsup_l, tsub_l, (test["z"] - heads.mu) / heads.sigma, ctx, rej_test)
    if a.super_rule == "mask" and a.consensus_super:
        # kept images where BEiT and CLIP agree on a different superclass than the head: trust the two experts,
        # and call the subclass a new breed (the head's subclass belongs to the other superclass)
        cons = fg["test_consensus_super"]
        flip = (sp != NOVEL_SUPER) & (cons >= 0) & (cons != sp)
        sp = torch.where(flip, cons, sp)
        bp = torch.where(flip, torch.full_like(bp, NOVEL_SUB), bp)
        info["consensus_overrides"] = int(flip.sum())
        print(f"superclass label overridden by BEiT+CLIP consensus on {int(flip.sum())} test images")
    df = to_frame(test["names"], sp, bp)
    assert test["names"] == data.list_test_images(a.root), "test feature rows don't match test_images/ order"
    assert len(df) == EXPECTED_ROWS, len(df)

    name = f"{run}_{a.tag or a.super_rule + 'super'}"
    os.makedirs(os.path.join(a.out, "submissions"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    path = os.path.join(a.out, "submissions", name + ".csv")
    df.to_csv(path, index=False)
    test_rates = {"novel_super": round(100 * (sp == NOVEL_SUPER).float().mean().item(), 2),
                  "novel_sub": round(100 * (bp == NOVEL_SUB).float().mean().item(), 2)}
    with open(os.path.join(a.out, "results", name + ".json"), "w") as fh:
        json.dump({"run": name, "config": vars(a), "sub_score": sub_score, **info,
                   "tau_sub": ph.tau_sub, "novelty_crossfit": crossfit,
                   "test_pred_rates": test_rates}, fh, indent=2)
    print(f"Wrote {path}  ({len(df)} rows)  test: novel superclass {test_rates['novel_super']}%, "
          f"novel subclass {test_rates['novel_sub']}%")
    print("  superclass counts:", df["superclass_index"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
