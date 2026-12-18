"""Which score best separates SEEN subclasses from NOVEL subclasses?  (subclass level only, cached features, CPU)

Why this experiment
-------------------
On the novelty split the heads are ~98% right when they keep an image (argmax), but seen-subclass accuracy drops to
~88% once rejection is on, and to ~75% on the leaderboard. Nearly all of that loss is seen images wrongly rejected as
novel. The threshold's *level* is already about right (we predict ~80% novel subclasses on test; the leaderboard
implies ~79%), so the errors are a *ranking* problem: the score can't order seen above novel breeds well enough.
Moving tau only trades seen errors for unseen errors, and on test an unseen point is worth ~4x a seen point
(sub_overall ~ 0.21 seen + 0.79 unseen). So the lever is a better score, which this script compares.

Scores (higher = "looks like a subclass we trained on")
-------------------------------------------------------
  msp, energy, centroid   Tanmay's head/centroid scores (evaluate.novelty_score), the baselines.
  knn_class               cos(z, k-th nearest TRAINING image of the predicted subclass)   [transfer-only]
                          A new breed can be close to *some* dog (which is why kNN worked at the superclass level)
                          but should be far from the specific breed the head predicted.
  knn_global              cos(z, k-th nearest training image of any class) (Sun et al. 2022)   [transfer-only]
  mahalanobis             -min_c (z - mu_c)^T Sigma^-1 (z - mu_c), shared covariance (Lee et al. 2018)   [transfer-only]
  in1k_gate               ImageNet-1k head of the supervised ViT: share of its bird/dog/reptile probability that
                          falls on the ImageNet classes of our TRAINED subclasses.   [label-vocabulary overlap]
                          All 87 subclass names are ImageNet-1k class names, so this is not a pure transfer method:
                          it works because the "novel" breeds are known ImageNet classes. Reported separately.
  fusion / fusion+gate    logistic regression on the scores above (without / with the gate), cross-fit.

Protocol: `novelty` split, seeds 0-4 (each seed holds out a different 12 subclasses), 3 backbones. LP heads are
retrained here with run.py's default hyperparameters (seconds on CPU). Everything is 2-fold cross-fit, as in
evaluate.novelty_report: tau (and T, and the fusion weights) are fit on one half of val and measured on the other.

    python subclass_novelty.py --out . --root data            # needs features/<bb>_train.pt, supervised_in1k_train.pt
Writes results/subclass_novelty.json and docs/results_subclass_novelty.md.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import data
from evaluate import NOVEL_SUB, auroc, choose_tau, fit_temperature, novelty_score, class_centroids
from run import split_masks
from train import train_linear_probe

LP_CFG = {"lr": 1e-3, "weight_decay": 1e-4, "epochs": 100, "batch_size": 256, "lam": 1.0}   # run.py defaults
TRANSFER_SCORES = ["msp", "energy", "centroid", "knn_class", "knn_global", "mahalanobis"]
ALL_SCORES = TRANSFER_SCORES + ["in1k_gate", "fusion", "fusion+gate"]
TEST_MIX_SEEN = 0.21 / (0.21 + 0.51)   # among known-superclass test images: ~29% seen sub, ~71% novel sub (README)


# ---------------------------------------------------------------- ImageNet subclass gate
def subclass_to_imagenet(root):
    """(87,) tensor: our subclass index -> ImageNet-1k class index, matched on the exact class-name string."""
    import pandas as pd
    from timm.data import ImageNetInfo
    info = ImageNetInfo()
    idx = {info.index_to_description(i): i for i in range(1000)}
    m = pd.read_csv(os.path.join(root, "subclass_mapping.csv"))
    m = m[m["index"] < NOVEL_SUB].sort_values("index")
    missing = [c for c in m["class"] if c not in idx]
    assert not missing, f"subclass names not found among ImageNet classes: {missing}"
    return torch.tensor([idx[c] for c in m["class"]])


def gate_sub_score(in1k_logits, known_in, animal_in):
    """Probability on the ImageNet classes of our trained subclasses, renormalized over all ImageNet bird/dog/reptile
    classes. A new breed puts its mass on *another* dog/bird/reptile class, so the share drops."""
    p = in1k_logits.float().softmax(1)
    return p[:, known_in].sum(1) / p[:, animal_in].sum(1).clamp_min(1e-12)


# ---------------------------------------------------------------- feature-space scores
def knn_class_score(zq, zb, yb, pred, k):
    """cos sim of each query to the k-th nearest bank image of its *predicted* class (k clipped to the class size)."""
    q, b = F.normalize(zq, dim=1), F.normalize(zb, dim=1)
    sims = q @ b.T                                                    # (Nq, Nb): ~1k x 5k, fine on CPU
    out = torch.empty(len(zq))
    for c in pred.unique():
        rows, cols = pred == c, yb == c
        kk = min(k, int(cols.sum()))
        out[rows] = sims[rows][:, cols].topk(kk, dim=1).values[:, -1]
    return out


def knn_global_score(zq, zb, k):
    q, b = F.normalize(zq, dim=1), F.normalize(zb, dim=1)
    return (q @ b.T).topk(k, dim=1).values[:, -1]


def mahalanobis_score(zq, zb, yb):
    """-min over trained classes of the Mahalanobis distance with one shared covariance (class-centred training
    features, Ledoit-Wolf shrinkage because 768 dims vs ~5k images makes the plain estimate badly conditioned)."""
    from sklearn.covariance import LedoitWolf
    classes = yb.unique()
    mu = torch.stack([zb[yb == c].mean(0) for c in classes]).double()                   # (C, d)
    centred = torch.cat([zb[yb == c] - zb[yb == c].mean(0) for c in classes]).double()
    P = torch.from_numpy(LedoitWolf().fit(centred.numpy()).precision_)                  # Sigma^-1
    z = zq.double()
    # (z - mu)^T P (z - mu) = z P z - 2 z P mu + mu P mu, for all (query, class) pairs at once
    d = (z @ P * z).sum(1, keepdim=True) - 2 * z @ P @ mu.T + (mu @ P * mu).sum(1).unsqueeze(0)
    return -d.min(1).values.float()


# ---------------------------------------------------------------- evaluation
def crossfit_eval(scores, is_novel, correct, fold, w_seen=0.5):
    """Fit tau on one half of val, apply to the other half, swap. Returns seen/unseen accuracy on all of val.
    seen acc   = known image kept AND its subclass argmax correct;  unseen acc = novel image rejected."""
    kept = torch.empty_like(is_novel)
    for f in (fold, ~fold):
        tau = choose_tau(scores[~f], is_novel[~f], correct[~f], w_seen)
        kept[f] = scores[f] >= tau
    seen = (kept & correct)[~is_novel].float().mean().item()
    unseen = (~kept)[is_novel].float().mean().item()
    return {"seen": 100 * seen, "unseen": 100 * unseen,
            "est_test_known_super": 100 * (TEST_MIX_SEEN * seen + (1 - TEST_MIX_SEEN) * unseen)}


def fused_scores(feature_cols, is_novel, fold):
    """Cross-fit logistic regression: weights learned on one half, scores produced for the other half.
    Output = log-odds of 'known'. Columns are standardized on the fitting half."""
    from sklearn.linear_model import LogisticRegression
    X = torch.stack(feature_cols, 1).double().numpy()
    y = (~is_novel).numpy()
    out = np.empty(len(y))
    for f in (fold, ~fold):
        fit, app = (~f).numpy(), f.numpy()
        m, s = X[fit].mean(0), X[fit].std(0) + 1e-9
        clf = LogisticRegression(C=1.0, max_iter=2000).fit((X[fit] - m) / s, y[fit])
        out[app] = clf.decision_function((X[app] - m) / s)
    return torch.from_numpy(out).float()


def run_one(backbone, seed, a, sub2in, animal_in, in1k):
    feats = torch.load(os.path.join(a.out, "features", f"{backbone}_train.pt"), weights_only=False)
    split = data.get_split(a.root, "novelty", seed)
    is_val, ys, yb = split_masks(feats, split)
    z = feats["z"]
    torch.manual_seed(seed)
    heads, _ = train_linear_probe(z[~is_val], ys[~is_val], yb[~is_val], {**LP_CFG, "seed": seed})
    heads.eval()

    zv, ysv, ybv, ztr, ybtr = z[is_val], ys[is_val], yb[is_val], z[~is_val], yb[~is_val]
    with torch.no_grad():
        sup_l, sub_l = heads(zv)
    zv_std, ztr_std = (zv - heads.mu) / heads.sigma, (ztr - heads.mu) / heads.sigma
    # predicted subclass, restricted to children of the predicted superclass (as PostHoc does with consistent=True)
    s2s = torch.as_tensor(data.sub_to_super(data.load_train_table(a.root))[:NOVEL_SUB])
    allowed = s2s.unsqueeze(0) == sup_l.argmax(1).unsqueeze(1)
    pred = sub_l.masked_fill(~allowed, -1e9).argmax(1)
    is_novel = ybv == NOVEL_SUB
    correct = pred == ybv
    g = torch.Generator().manual_seed(seed)
    fold = torch.randperm(len(zv), generator=g) % 2 == 0

    # temperature for msp/energy: fit on known val images (tiny leak, matches how a submission would be fit)
    T = fit_temperature(sub_l[~is_novel], ybv[~is_novel])
    cents = class_centroids(ztr_std, ybtr, NOVEL_SUB)
    S = {
        "msp": novelty_score("msp", sub_l, T),
        "energy": novelty_score("energy", sub_l, T),
        "centroid": novelty_score("centroid", sub_l, z_std=zv_std, centroids=cents),
        "knn_class": knn_class_score(zv, ztr, ybtr, pred, a.k_class),
        "knn_global": knn_global_score(zv, ztr, a.k_global),
        "mahalanobis": mahalanobis_score(zv_std, ztr_std, ybtr),
    }
    # ImageNet gate: "known" = the ImageNet classes of the subclasses TRAINED on in this split (held-out ones excluded)
    trained_subs = torch.tensor(sorted(set(range(NOVEL_SUB)) - set(split["novel_sub"])))
    names = feats["names"]
    assert in1k["names"] == names, "ImageNet logits rows don't match feature rows"
    S["in1k_gate"] = gate_sub_score(in1k["logits"][is_val], sub2in[trained_subs], animal_in)
    S["fusion"] = fused_scores([S[k] for k in TRANSFER_SCORES], is_novel, fold)
    S["fusion+gate"] = fused_scores([S[k] for k in TRANSFER_SCORES] + [S["in1k_gate"]], is_novel, fold)

    res = {"argmax_seen_acc": 100 * correct[~is_novel].float().mean().item(), "scores": {}}
    for name, s in S.items():
        r = {"auroc": auroc(s, is_novel), **crossfit_eval(s, is_novel, correct, fold, a.w_seen)}
        res["scores"][name] = r
    # the gate with NO tuning at all: known iff share >= 0.5 (the rule Charvi used at the superclass level)
    kept = S["in1k_gate"] >= 0.5
    seen, unseen = (kept & correct)[~is_novel].float().mean().item(), (~kept)[is_novel].float().mean().item()
    res["scores"]["in1k_gate@0.5"] = {"auroc": None, "seen": 100 * seen, "unseen": 100 * unseen,
                                      "est_test_known_super": 100 * (TEST_MIX_SEEN * seen + (1 - TEST_MIX_SEEN) * unseen)}
    return res


def summarize(all_res, backbones):
    names = ALL_SCORES + ["in1k_gate@0.5"]
    lines = [f"# Subclass novelty scores — `novelty` split, LP heads, mean ± std over seeds {sorted(all_res[backbones[0]])}",
             "",
             "2-fold cross-fit on validation. *Seen* = seen-subclass images kept and classified correctly; *Unseen* = "
             "held-out-subclass images rejected; *Est. test* = 0.29·seen + 0.71·unseen, the mix of seen vs novel "
             "subclasses among known-superclass test images implied by the leaderboard. AUROC: P(seen scores above novel).",
             "Rows below the line use the ImageNet-1k label head (label-vocabulary overlap), not just transferred features.",
             ""]
    for bb in backbones:
        runs = list(all_res[bb].values())
        am = np.array([r["argmax_seen_acc"] for r in runs])
        lines += [f"## {bb}  (argmax seen acc, no rejection: {am.mean():.1f} ± {am.std():.1f})", "",
                  "| Score | AUROC | Seen | Unseen | Est. test |", "|---|---|---|---|---|"]
        for n in names:
            if n == "in1k_gate":
                lines.append("| *— label-overlap —* | | | | |")
            def ms(key):
                v = [r["scores"][n][key] for r in runs if r["scores"][n][key] is not None]
                if not v:
                    return "–"
                v = np.array(v)
                return f"{v.mean():.3f} ± {v.std():.3f}" if key == "auroc" else f"{v.mean():.1f} ± {v.std():.1f}"
            lines.append(f"| {n} | {ms('auroc')} | {ms('seen')} | {ms('unseen')} | {ms('est_test_known_super')} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--root", default="data")
    ap.add_argument("--backbones", nargs="+", default=["dinov2", "supervised", "clip"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--k_class", type=int, default=5, help="kNN within the predicted class (classes have ~40-90 train images)")
    ap.add_argument("--k_global", type=int, default=10)
    ap.add_argument("--w_seen", type=float, default=0.5, help="choose_tau weight; 0.5 matches run.py's default")
    a = ap.parse_args()

    from imagenet_gate import class_to_super, gate_path
    sub2in = subclass_to_imagenet(a.root)
    animal_in = (class_to_super() >= 0).nonzero().squeeze(1)
    assert torch.isin(sub2in, animal_in).all(), "a training subclass falls outside the ImageNet bird/dog/reptile ranges"
    in1k = torch.load(gate_path(a.out, "train"), weights_only=False)

    all_res = {}
    for bb in a.backbones:
        all_res[bb] = {}
        for seed in a.seeds:
            r = run_one(bb, seed, a, sub2in, animal_in, in1k)
            all_res[bb][seed] = r
            best = max(r["scores"], key=lambda n: r["scores"][n]["est_test_known_super"])
            print(f"{bb:10s} seed {seed}: argmax {r['argmax_seen_acc']:.1f} | energy seen/unseen "
                  f"{r['scores']['energy']['seen']:.1f}/{r['scores']['energy']['unseen']:.1f} | best {best} "
                  f"{r['scores'][best]['seen']:.1f}/{r['scores'][best]['unseen']:.1f}")

    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    with open(os.path.join(a.out, "results", "subclass_novelty.json"), "w") as f:
        json.dump({"config": vars(a), "results": all_res}, f, indent=2)
    md = summarize(all_res, a.backbones)
    os.makedirs("docs", exist_ok=True)
    with open(os.path.join("docs", "results_subclass_novelty.md"), "w") as f:
        f.write(md + "\n")
    print("\n" + md)


if __name__ == "__main__":
    main()
