"""Report figures, built from the JSON files that analyze_runs.py and distortion.py write.

    python make_figures.py --out <dir with results_matrix.json, results_seeds.json, results_distortion.json>
Writes figs/ (next to this script): {method,matrix,wise,seeds,distortion}.pdf (+ .png copies for quick viewing).
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

COL = {"supervised": "#2a78b5", "dinov2": "#d9822b", "clip": "#3a9a5b", "scratch": "#777777"}
LABEL = {"supervised": "Supervised", "dinov2": "DINOv2", "clip": "CLIP", "scratch": "Scratch CNN"}
SNAME = {"lp": "LP", "ft": "FT", "lpft": "LP-FT"}
SHORT = {"supervised": "Sup.", "dinov2": "DINOv2", "clip": "CLIP", "scratch": "CNN"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})


def save(fig, d, name):
    fig.savefig(os.path.join(d, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(d, name + ".png"), dpi=170, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, text, fc="#f2f2f2", ec="#333333", fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None)


def arrow(ax, p, q, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333333", **kw))


def fig_method(d):
    """Overview: what is varied (backbone, adaptation), the shared model, and the two-level rejection rule."""
    fig, ax = plt.subplots(figsize=(8.8, 3.3))
    ax.set(xlim=(0, 14), ylim=(0.6, 5.5))
    ax.axis("off")
    box(ax, 0.1, 2.1, 1.3, 1.2, "image $x$\n64×64", fc="white")
    # backbone block (factor 1)
    box(ax, 2.0, 1.2, 2.6, 3.0, "", fc="#e8f0f8", ec=COL["supervised"])
    ax.text(3.3, 3.95, "ViT-B backbone $f_\\theta$", ha="center", fontsize=7.5, fontweight="bold")
    for i, k in enumerate(["supervised", "dinov2", "clip"]):
        box(ax, 2.2, 3.05 - 0.75 * i, 2.2, 0.6, LABEL[k], fc="white", ec=COL[k], fs=7)
    ax.text(3.3, 0.85, "factor 1: pretraining objective", ha="center", fontsize=6.5, style="italic")
    arrow(ax, (1.4, 2.7), (2.0, 2.7))
    box(ax, 5.1, 2.3, 1.1, 0.8, "$z\\in\\mathbb{R}^{768}$", fc="white")
    arrow(ax, (4.6, 2.7), (5.1, 2.7))
    # heads
    box(ax, 6.8, 3.3, 1.9, 0.8, "superclass head\n3 logits", fc="#fdf1e3", ec=COL["dinov2"], fs=7)
    box(ax, 6.8, 1.3, 1.9, 0.8, "subclass head\n87 logits", fc="#fdf1e3", ec=COL["dinov2"], fs=7)
    arrow(ax, (6.2, 2.85), (6.8, 3.6))
    arrow(ax, (6.2, 2.55), (6.8, 1.8))
    # rejection
    box(ax, 9.3, 3.3, 2.0, 0.8, "$s_{\\mathrm{sup}}(x)<\\tau_{\\mathrm{sup}}$ ?", fc="#fbe9ea", ec="#c44e52", fs=7)
    box(ax, 9.3, 1.3, 2.0, 0.8, "$s_{\\mathrm{sub}}(x)<\\tau_{\\mathrm{sub}}$ ?", fc="#fbe9ea", ec="#c44e52", fs=7)
    arrow(ax, (8.7, 3.7), (9.3, 3.7))
    arrow(ax, (8.7, 1.7), (9.3, 1.7))
    box(ax, 11.9, 3.3, 2.0, 0.8, "bird / dog / reptile\nor novel", fc="white", fs=7)
    box(ax, 11.9, 1.3, 2.0, 0.8, "one of 87\nor novel", fc="white", fs=7)
    arrow(ax, (11.3, 3.7), (11.9, 3.7))
    arrow(ax, (11.3, 1.7), (11.9, 1.7))
    arrow(ax, (10.3, 3.3), (10.3, 2.1))
    ax.text(10.4, 2.68, "novel superclass\n⇒ novel subclass", fontsize=6.3, va="center")
    ax.text(10.3, 0.85, "rejection: thresholds fit on held-out subclasses", ha="center", fontsize=6.5, style="italic")
    # adaptation strategies (factor 2)
    box(ax, 0.6, 4.6, 9.4, 0.7, "factor 2: adaptation    LP (train heads)  ·  FT (train all)  ·  LP-FT (heads, then all)  ·  "
        "WiSE-FT (interpolate weights)", fc="#eef6ee", ec=COL["clip"], fs=6.8)
    arrow(ax, (3.3, 4.6), (3.3, 4.2))
    arrow(ax, (7.75, 4.6), (7.75, 4.1))
    save(fig, d, "method")


def fig_matrix(d, M):
    mat, wise = M["matrix"], M["wise"]
    bbs = [b for b in ["supervised", "dinov2", "clip"] if f"{b}_lp" in mat]
    panels = [("argmax_sub_seen", "Seen subclass acc., argmax (%)", (95, 100)),
              ("rej_sub_seen", "Seen subclass acc. with rejection (%)", (65, 95)),
              ("auroc_sub", "Subclass novelty AUROC", (0.8, 1.0)),
              ("proto1", "1-shot prototype acc., held-out (%)", (92, 100))]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.5))
    strat = ["lp", "ft", "lpft", "wise"]
    hatch = {"lp": "", "ft": "//", "lpft": "..", "wise": "xx"}
    for ax, (key, title, ylim) in zip(axes, panels):
        for i, bb in enumerate(bbs):
            for j, st in enumerate(strat):
                if st == "wise":
                    r = [w for w in wise.get(bb, []) if w["ft"] == "ft" and abs(w["alpha"] - 0.5) < 1e-9]
                    v = r[0][key] if r else None
                else:
                    m = mat.get(f"{bb}_{st}")
                    v = None if m is None else (m["prototype_novel_sub"].get("1shot") if key == "proto1" else m[key])
                if v is not None:
                    ax.bar(i + (j - 1.5) * 0.2, v, 0.2, color=COL[bb], alpha=0.55 + 0.15 * (j % 2), hatch=hatch[st],
                           edgecolor="white", linewidth=0.4)
        ax.set_xticks(range(len(bbs)))
        ax.set_xticklabels([LABEL[b] for b in bbs])
        ax.set(title=title, ylim=ylim)
        ax.grid(axis="y", alpha=0.3)
    for st in strat:
        axes[0].bar(0, 0, color="#888888", hatch=hatch[st], label={"wise": "WiSE-FT α=0.5", **SNAME}[st], edgecolor="white")
    axes[0].legend(fontsize=6.5, frameon=False, ncol=2, loc="lower left")
    fig.tight_layout()
    save(fig, d, "matrix")


def fig_wise(d, M):
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.5), sharex=True)
    keys = [("argmax_sub_seen", "Seen subclass acc., argmax (%)"), ("auroc_sub", "Subclass novelty AUROC"),
            ("proto1", "1-shot prototype acc., held-out (%)")]
    for bb, rows in M["wise"].items():
        for ft, ls in (("ft", "-"), ("lpft", "--")):
            r = sorted([x for x in rows if x["ft"] == ft], key=lambda x: x["alpha"])
            if not r:
                continue
            for ax, (k, _) in zip(axes, keys):
                ax.plot([x["alpha"] for x in r], [x[k] for x in r], ls, marker="o", ms=3, color=COL[bb],
                        label=f"{LABEL[bb]}, {SNAME[ft]}")
    for ax, (_, t) in zip(axes, keys):
        ax.set(title=t, xlabel="α   (0 = LP weights, 1 = fine-tuned)")
        ax.grid(alpha=0.3)
    axes[2].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    save(fig, d, "wise")


def fig_seeds(d, S):
    keys = [("argmax_sub_seen", "Seen subclass acc.,\nargmax (%)"), ("rej_sub_seen", "Seen subclass acc.\nwith rejection (%)"),
            ("rej_sub_unseen", "Held-out subclasses\nrejected (%)"), ("auroc_centroid", "Subclass AUROC\n(centroid)")]
    fig, axes = plt.subplots(1, 4, figsize=(9.5, 2.3))
    for ax, (k, t) in zip(axes, keys):
        for i, bb in enumerate([b for b in ["supervised", "dinov2", "clip"] if b in S]):
            v = np.array([r[k] for r in S[bb]], dtype=float)
            ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, color=COL[bb], s=14, zorder=3)
            ax.errorbar(i + 0.28, v.mean(), yerr=v.std(ddof=1), fmt="_", color="k", capsize=2.5, lw=0.9)
        ax.set_xticks(range(len(S)))
        ax.set_xticklabels([LABEL[b] for b in ["supervised", "dinov2", "clip"] if b in S], fontsize=7)
        ax.set_title(t, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, d, "seeds")


def fig_distortion(d, rows):
    marks = {"lp": "o", "ft": "s", "lpft": "^"}
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.6))
    ft_all = [r for r in rows if r["strategy"] != "lp"]
    ft = []                                  # panel (a): one bar group per backbone x strategy, mean over seeds
    for r in ft_all:
        if not any(q["backbone"] == r["backbone"] and q["strategy"] == r["strategy"] for q in ft):
            same = [q for q in ft_all if q["backbone"] == r["backbone"] and q["strategy"] == r["strategy"]]
            ft.append({"backbone": r["backbone"], "strategy": r["strategy"], "seed": 0,
                       **{f"drift_{g}": float(np.mean([q[f"drift_{g}"] for q in same])) for g in ["train", "val_seen", "val_novel"]}})
    many = False
    x = np.arange(len(ft))
    for i, (g, lab, c) in enumerate([("train", "train", "#444444"), ("val_seen", "val, seen subclasses", "#9a9a9a"),
                                     ("val_novel", "val, held-out subclasses", "#c44e52")]):
        axes[0].bar(x + (i - 1) * 0.27, [r[f"drift_{g}"] for r in ft], 0.27, label=lab, color=c)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{SHORT[r['backbone']]}\n{SNAME[r['strategy']]}" + (f" s{r['seed']}" if many else "") for r in ft],
                            fontsize=5 if many else 6.5)
    axes[0].set(ylabel="1 − cos(pretrained, fine-tuned)", title="(a) Feature drift after fine-tuning")
    axes[0].legend(fontsize=6.5, frameon=False)
    for r in rows:
        axes[1].scatter(r["margin_seen"], r["near_seen"] - r["near_novel"], color=COL[r["backbone"]], marker=marks[r["strategy"]],
                        s=26, edgecolor="white", linewidth=0.4)
        if r["auroc_best"] is not None:
            axes[2].scatter(r["gap_sd"], r["auroc_best"], color=COL[r["backbone"]], marker=marks[r["strategy"]], s=26,
                            edgecolor="white", linewidth=0.4)
    axes[1].set(xlabel="seen margin (own − best other centroid)", ylabel="near(seen) − near(held-out)",
                title="(b) Class margin vs seen/novel gap")
    axes[2].set(xlabel="gap in pooled std (gap$_{sd}$)", ylabel="subclass AUROC (best score)",
                title="(c) Gap predicts novelty detection")
    for bb in ["supervised", "dinov2", "clip"]:
        axes[2].scatter([], [], color=COL[bb], label=LABEL[bb])
    for st, m in marks.items():
        axes[2].scatter([], [], color="k", marker=m, label=SNAME[st])
    axes[2].legend(fontsize=6.5, frameon=False, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    save(fig, d, "distortion")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--figs", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs"))
    a = ap.parse_args(argv)
    os.makedirs(a.figs, exist_ok=True)
    fig_method(a.figs)
    load = lambda n: json.load(open(os.path.join(a.out, n))) if os.path.exists(os.path.join(a.out, n)) else None
    M, S, D = load("results_matrix.json"), load("results_seeds.json"), load("results_distortion.json")
    if M:
        fig_matrix(a.figs, M)
        fig_wise(a.figs, M)
    if S:
        fig_seeds(a.figs, S)
    if D:
        fig_distortion(a.figs, D)
    print("wrote", sorted(os.listdir(a.figs)))


if __name__ == "__main__":
    main()
