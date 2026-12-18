"""Did fine-tuning distort the features, and does feature geometry explain the novelty-detection results?

The 3 x 4 matrix (analyze_runs.py) says WHAT happened: fine-tuning raised seen accuracy and novelty AUROC, and LP-FT
was not better than plain FT. This script checks two candidate reasons on cached features (CPU, seconds).

1. Feature drift (Kumar et al. 2022)
   Their claim: with a randomly initialised head, early FT gradients are large and move the backbone features of the
   training (in-distribution) images a lot, while features of out-of-distribution images move less; LP-FT starts from
   a good head, so it should move the features less. We measure, for the same images before and after fine-tuning,

       drift(x) = 1 - cos( f_theta0(x), f_thetaFT(x) )            (same network, same coordinates, so cos is meaningful)

   on three groups: training images, seen-subclass val images, held-out-subclass val images, and linear CKA
   (Kornblith et al. 2019) between the two feature matrices, which ignores rotations of the feature space.
   Prediction to check: drift_FT > drift_LPFT, and drift(train) > drift(held-out).

2. Geometry behind the rejection scores
   A subclass rejection score works when seen images sit closer to a trained class than novel images do. With
   standardized, L2-normalized features zhat and training centroids mu_c:

       near(x)  = max_c cos(zhat(x), mu_c)                  how close x is to its nearest trained class
       gap      = mean near(seen val) - mean near(novel val)
       gap_sd   = gap / pooled std of near(.)                (a d'-style effect size; this is what AUROC measures)
       margin   = cos to own centroid - cos to best other centroid, seen val images

   Prediction to check: models with a larger gap_sd have a higher subclass AUROC (across backbones, strategies, and
   seeds), and fine-tuning helps rejection because it raises near(seen) more than near(novel).

    python distortion.py --out <dir with features/ checkpoints/> --root data [--seeds 0 1 2 3 4]
Writes <out>/results_distortion.json, docs/results_distortion.md and docs/distortion.png.
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

import data
from evaluate import NOVEL_SUB, auroc, class_centroids
from run import split_masks

STRATS = ["lp", "ft", "lpft"]
NAMES = {"lp": "LP", "ft": "FT", "lpft": "LP-FT"}


def cos_drift(z0, z1):
    """Mean of 1 - cos(z0_i, z1_i): how far each image's feature moved. 0 = unchanged direction."""
    return float((1 - F.cosine_similarity(z0, z1, dim=1)).mean())


def linear_cka(X, Y):
    """Linear CKA (Kornblith et al. 2019) between two (N, d) feature matrices of the same N images. 1 = same
    representation up to rotation and isotropic scaling. Computed on column-centred features:
        CKA = ||Y^T X||_F^2 / ( ||X^T X||_F ||Y^T Y||_F )"""
    X = X.double() - X.double().mean(0)
    Y = Y.double() - Y.double().mean(0)
    num = (Y.T @ X).pow(2).sum()
    den = (X.T @ X).pow(2).sum().sqrt() * (Y.T @ Y).pow(2).sum().sqrt()
    return float(num / den)


def geometry(z, is_val, yb, n_classes=NOVEL_SUB):
    """Centroid geometry of one model's features on one split. yb: subclass labels with held-out ones = NOVEL_SUB."""
    ztr = z[~is_val]
    m, s = ztr.mean(0), ztr.std(0) + 1e-6
    zh = F.normalize((z - m) / s, dim=1)
    cents = class_centroids(zh[~is_val], yb[~is_val], n_classes)          # (C, d); rows of unseen classes are zero
    trained = torch.unique(yb[~is_val])
    sims = zh[is_val] @ F.normalize(cents[trained], dim=1).T              # (Nval, n_trained)
    ybv = yb[is_val]
    novel = ybv == NOVEL_SUB
    near = sims.max(1).values
    col = {int(c): i for i, c in enumerate(trained.tolist())}
    own_idx = torch.tensor([col[int(c)] for c in ybv[~novel].tolist()])
    s_seen = sims[~novel]
    own = s_seen.gather(1, own_idx[:, None]).squeeze(1)
    other = s_seen.scatter(1, own_idx[:, None], -2.0).max(1).values
    pooled = torch.sqrt((near[~novel].var() + near[novel].var()) / 2)
    return {"near_seen": float(near[~novel].mean()), "near_novel": float(near[novel].mean()),
            "gap": float(near[~novel].mean() - near[novel].mean()),
            "gap_sd": float((near[~novel].mean() - near[novel].mean()) / pooled),
            "margin_seen": float((own - other).mean()),
            "auroc_centroid": float(auroc(near, novel))}


def fisher_ratio(z, y):
    """trace(between-class scatter) / trace(within-class scatter) over the classes in y. Higher = classes more
    separated relative to their spread. Used on the held-out subclasses only (classes no head was trained on)."""
    mu = z.mean(0)
    sb = sw = 0.0
    for c in torch.unique(y):
        zc = z[y == c]
        sb += len(zc) * (zc.mean(0) - mu).pow(2).sum()
        sw += (zc - zc.mean(0)).pow(2).sum()
    return float(sb / sw)


def load_feats(out, name):
    p = os.path.join(out, "features", f"{name}_train.pt")
    return torch.load(p, weights_only=False) if os.path.exists(p) else None


def auroc_from_matrix(out, bb, st, seed, split):
    """Best-score subclass AUROC that analyze_runs.py / run.py reported for this run, if its JSON exists."""
    p = os.path.join(out, "results", f"{bb}_{st}_{split}_s{seed}.json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p))["metrics"]
    nov = m.get("novelty") or {}
    vals = [v["auroc_sub_within_known_super"] for v in nov.values() if isinstance(v, dict) and "auroc_sub_within_known_super" in v]
    return max(vals) if vals else None


def run(a):
    rows = []
    raw_split = {s: data.get_split(a.root, a.split, s) for s in a.seeds}
    for bb in a.backbones:
        pre = load_feats(a.out, bb)
        if pre is None:
            continue
        for seed in a.seeds:
            split = raw_split[seed]
            is_val, _, yb = split_masks(pre, split)
            novel = yb == NOVEL_SUB                       # held-out subclass images (all of them are in val)
            groups = {"train": ~is_val, "val_seen": is_val & ~novel, "val_novel": is_val & novel}
            y_true = pre["y_sub"]
            for st in STRATS:
                f = pre if st == "lp" else load_feats(a.out, f"{bb}_{st}_{a.split}_s{seed}")
                if f is None:
                    continue
                assert f["names"] == pre["names"], "feature rows don't line up"
                z = f["z"]
                r = {"backbone": bb, "strategy": st, "seed": seed, **geometry(z, is_val, yb)}
                ztr = z[~is_val]
                zh = (z - ztr.mean(0)) / (ztr.std(0) + 1e-6)
                r["fisher_novel"] = fisher_ratio(zh[groups["val_novel"]], y_true[groups["val_novel"]])
                r["auroc_best"] = auroc_from_matrix(a.out, bb, st, seed, a.split)
                if st != "lp":
                    for g, mask in groups.items():
                        r[f"drift_{g}"] = cos_drift(pre["z"][mask], z[mask])
                        r[f"cka_{g}"] = linear_cka(pre["z"][mask], z[mask])
                rows.append(r)
    return rows


def to_markdown(rows, split):
    f3 = lambda v: "–" if v is None else f"{v:.3f}"
    out = [f"# Feature drift and centroid geometry — `{split}` split", "",
           "## 1. How far did fine-tuning move the features?", "",
           "drift = mean 1 − cos(pretrained feature, fine-tuned feature) of the same image; CKA = linear CKA between "
           "the two feature matrices (1 = unchanged up to rotation). Kumar et al. (2022) predict FT > LP-FT and "
           "train > held-out.", "",
           "| Backbone | Strategy | Seed | drift train | drift val seen | drift val novel | CKA train | CKA val novel |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["strategy"] != "lp":
            out.append(f"| {r['backbone']} | {NAMES[r['strategy']]} | {r['seed']} | {f3(r['drift_train'])} | "
                       f"{f3(r['drift_val_seen'])} | {f3(r['drift_val_novel'])} | {f3(r['cka_train'])} | {f3(r['cka_val_novel'])} |")
    out += ["", "## 2. Centroid geometry and novelty detection", "",
            "near = cosine to the nearest trained-class centroid (standardized, L2-normalized features). "
            "gap_sd = (near seen − near novel) / pooled std. margin = own-centroid cosine minus best other, seen val "
            "images. Fisher = between/within scatter of the held-out subclasses among themselves.", "",
            "| Backbone | Strategy | Seed | near seen | near novel | gap_sd | margin seen | Fisher (novel) | AUROC centroid | AUROC best score |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['backbone']} | {NAMES[r['strategy']]} | {r['seed']} | {f3(r['near_seen'])} | {f3(r['near_novel'])} | "
                   f"{r['gap_sd']:.2f} | {f3(r['margin_seen'])} | {r['fisher_novel']:.2f} | {f3(r['auroc_centroid'])} | {f3(r['auroc_best'])} |")
    pts = [(r["gap_sd"], r["auroc_best"]) for r in rows if r["auroc_best"] is not None]
    if len(pts) > 2:
        x, y = np.array(pts).T
        rho = float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1])
        out += ["", f"Spearman correlation between gap_sd and the best-score subclass AUROC over these {len(pts)} "
                    f"models: **{rho:.2f}**."]
    return "\n".join(out) + "\n"


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"supervised": "#2a78b5", "dinov2": "#d9822b", "clip": "#3a9a5b", "scratch": "#777777"}
    marks = {"lp": "o", "ft": "s", "lpft": "^"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ft = [r for r in rows if r["strategy"] != "lp"]
    labels = [f"{r['backbone']}\n{NAMES[r['strategy']]}" + (f" s{r['seed']}" if len({x['seed'] for x in ft}) > 1 else "") for r in ft]
    x = np.arange(len(ft))
    w = 0.27
    for i, (g, lab, c) in enumerate([("train", "train", "#444444"), ("val_seen", "val, seen subclasses", "#8a8a8a"),
                                     ("val_novel", "val, held-out subclasses", "#c44e52")]):
        axes[0].bar(x + (i - 1) * w, [r[f"drift_{g}"] for r in ft], w, label=lab, color=c)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7)
    axes[0].set(ylabel="1 − cos(pretrained, fine-tuned)", title="Feature drift after fine-tuning")
    axes[0].legend(fontsize=7, frameon=False)
    for r in rows:
        if r["auroc_best"] is not None:
            axes[1].scatter(r["gap_sd"], r["auroc_best"], color=colors.get(r["backbone"], "k"), marker=marks[r["strategy"]],
                            s=38, edgecolor="white", linewidth=0.5)
    for bb, c in colors.items():
        if any(r["backbone"] == bb for r in rows):
            axes[1].scatter([], [], color=c, label=bb)
    for st, m in marks.items():
        axes[1].scatter([], [], color="k", marker=m, label=NAMES[st])
    axes[1].set(xlabel="gap_sd: (near seen − near novel) / pooled std", ylabel="subclass AUROC (best score)",
                title="Centroid gap vs novelty detection")
    axes[1].legend(fontsize=7, frameon=False, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--split", default="novelty")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--backbones", nargs="+", default=["supervised", "dinov2", "clip"])
    a = ap.parse_args(argv)
    rows = run(a)
    with open(os.path.join(a.out, "results_distortion.json"), "w") as f:
        json.dump(rows, f, indent=2)
    md = to_markdown(rows, a.split)
    os.makedirs("docs", exist_ok=True)
    with open(os.path.join("docs", "results_distortion.md"), "w") as f:
        f.write(md)
    plot(rows, os.path.join("docs", "distortion.png"))
    print(md)


if __name__ == "__main__":
    main()
