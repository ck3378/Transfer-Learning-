"""Figures for the report. All numbers are copied from results/*.json, README.md (Tanmay's 3x4 matrix and
5-seed table), the leaderboard, and the validation runs of cluster_vote.py / self_train.py.

    python report/make_figures.py      # writes report/figures/*.pdf
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

# validated reference palette, light mode, first three slots (all-pairs CVD-safe)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
W = 5.5  # NeurIPS text width, inches


def bars(ax, cats, series, colors, labels=None, width=0.26, fmt="{:.1f}", label_values=True, ylim=None):
    """Grouped bars with a 2px-ish gap between neighbours and values printed above each bar."""
    x = np.arange(len(cats))
    n = len(series)
    for i, (vals, col) in enumerate(zip(series, colors)):
        off = (i - (n - 1) / 2) * width
        v = np.array([np.nan if s is None else s for s in vals], dtype=float)
        b = ax.bar(x + off, v, width * 0.9, color=col, label=None if labels is None else labels[i], zorder=2)
        if label_values:
            for xi, vi in zip(x + off, v):
                if not np.isnan(vi):
                    ax.text(xi, vi, fmt.format(vi), ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set_xticks(x, cats)
    if ylim:
        ax.set_ylim(*ylim)
    return x


# ---------------------------------------------------------------- 1. leaderboard progression
def fig_leaderboard():
    names = ["v1\nsup. ViT", "v2\nDINOv2", "v3\nkNN", "v4\nIN gate", "v7\nCLIP-L", "v8\nclusters", "v10\nconsensus"]
    overall = [89.13, 85.28, 92.52, 98.23, 98.09, 98.99, 99.17]
    seen = [87.22, 79.79, 94.44, 98.70, 98.78, None, 99.55]
    unseen = [93.99, 99.21, 87.66, 97.03, 96.36, None, 98.20]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.35), gridspec_kw={"width_ratios": [1, 1.15]})
    x = np.arange(len(names))
    a.plot(x, overall, color=C1, lw=2, marker="o", ms=5, mec="white", mew=1.2, zorder=3)
    for xi, v in zip(x, overall):
        a.annotate(f"{v:.2f}", (xi, v), textcoords="offset points", xytext=(0, 6 if v < 97 and xi != 1 else -11),
                   ha="center", fontsize=6.5, color=INK)
    a.axhline(99.80, color=INK2, lw=0.8, ls="--")
    a.text(-0.3, 99.95, "top-5 cut-off (99.80)", fontsize=6.5, color=INK2, va="bottom")
    a.axhline(80.42, color=INK2, lw=0.8, ls=":")
    a.text(-0.3, 80.9, "CLIP ViT-B/32 baseline (80.42)", fontsize=6.5, color=INK2, va="bottom")
    a.set_ylim(78, 102)
    a.set_xticks(x, [n.split("\n")[0] for n in names], fontsize=7)
    a.set_ylabel("Superclass accuracy, overall (%)")
    a.set_title("(a) Leaderboard superclass accuracy")
    keep = [0, 1, 2, 3, 4, 6]
    bars(b, [names[i].split("\n")[0] for i in keep], [[seen[i] for i in keep], [unseen[i] for i in keep]], [C1, C2],
         labels=["seen superclass", "novel superclass"], width=0.38, ylim=(75, 103))
    b.set_title("(b) Seen vs. novel superclass")
    b.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(OUT, "fig1_leaderboard.pdf"))


# ---------------------------------------------------------------- 2. backbone x strategy (README matrix)
def fig_matrix():
    bbs = ["Supervised\nViT-B/16", "DINOv2\nViT-B/14", "CLIP\nViT-B/16"]
    #                 LP      FT      LP-FT
    seen_rej = [[82.78, 89.26, 89.07], [89.07, 90.93, 88.33], [73.52, 92.22, 84.63]]
    unseen = [[84.56, 87.22, 82.78], [81.67, 84.33, 84.11], [82.56, 84.33, 84.56]]
    auroc = [[0.9469, 0.9603, 0.947], [0.9084, 0.9287, 0.9165], [0.8456, 0.9298, 0.9039]]
    proto = [[99.37, 99.66, 99.68], [99.52, 99.54, 99.76], [94.19, 98.23, 98.36]]
    T = lambda m: [list(r) for r in zip(*m)]  # -> per strategy
    fig, axs = plt.subplots(1, 4, figsize=(W, 2.1))
    specs = [(seen_rej, "(a) Seen subclass acc.\nwith rejection (%)", (60, 100), "{:.0f}"),
             (unseen, "(b) Novel subclass\nrejected (%)", (60, 100), "{:.0f}"),
             (auroc, "(c) AUROC, novel vs.\nseen subclass", (0.8, 1.0), "{:.2f}"),
             (proto, "(d) 1-shot prototype acc.\non held-out subclasses (%)", (90, 100.5), "{:.1f}")]
    for ax, (m, title, yl, fmt) in zip(axs, specs):
        bars(ax, ["Sup.", "DINOv2", "CLIP"], T(m), [C1, C2, C3], labels=["LP", "FT", "LP-FT"],
             width=0.28, fmt=fmt, ylim=yl, label_values=False)
        ax.set_title(title, fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C1, C2, C3)]
    fig.legend(handles, ["LP (frozen)", "FT (full fine-tune)", "LP-FT"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(OUT, "fig2_matrix.pdf"))


# ---------------------------------------------------------------- 3. novelty scores
def fig_scores():
    # LOSO superclass AUROC, folds = held-out bird / dog / reptile (README)
    loso = {"Supervised": {"MSP": [0.94, 0.81, 0.42], "Energy": [0.95, 0.92, 0.72], "Centroid": [0.97, 0.94, 0.75]},
            "DINOv2": {"MSP": [0.98, 0.51, 0.84], "Energy": [1.00, 0.96, 0.86], "Centroid": [1.00, 0.91, 0.84]},
            "CLIP": {"MSP": [0.95, 0.99, 0.51], "Energy": [1.00, 0.99, 0.97], "Centroid": [0.99, 0.99, 0.98]}}
    # novelty split, subclass AUROC, LP, mean +- sd over 5 seeds (README)
    seeds = {"Supervised": {"MSP": (0.875, 0.056), "Energy": (0.891, 0.046), "Centroid": (0.925, 0.038)},
             "DINOv2": {"MSP": (0.892, 0.051), "Energy": (0.910, 0.040), "Centroid": (0.902, 0.049)},
             "CLIP": {"MSP": (0.852, 0.043), "Energy": (0.819, 0.064), "Centroid": (0.834, 0.049)}}
    scores, cols, bbs = ["MSP", "Energy", "Centroid"], [C1, C2, C3], list(loso)
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.2))
    x, w = np.arange(3), 0.27
    for i, (s, c) in enumerate(zip(scores, cols)):
        off = (i - 1) * w
        means = [np.mean(loso[bb][s]) for bb in bbs]
        a.bar(x + off, means, w * 0.9, color=c, label=s, zorder=2)
        for xi, bb in zip(x + off, bbs):
            a.scatter([xi] * 3, loso[bb][s], s=9, color="white", edgecolor=INK, linewidth=0.6, zorder=3)
        m, sd = zip(*[seeds[bb][s] for bb in bbs])
        b.bar(x + off, m, w * 0.9, color=c, zorder=2)
        b.errorbar(x + off, m, yerr=sd, fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
    a.axhline(0.5, color=INK2, lw=0.8, ls=":")
    a.text(-0.45, 0.51, "chance", fontsize=6.5, color=INK2, ha="left", va="bottom")
    a.set_xticks(x, bbs); a.set_ylim(0.3, 1.05)
    a.set_title("(a) Novel superclass (LOSO), LP\nbar = mean of 3 folds, dots = folds", fontsize=7.5)
    a.set_ylabel("AUROC")
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    b.set_xticks(x, bbs); b.set_ylim(0.7, 1.0)
    b.set_title("(b) Novel subclass (novelty split), LP\nmean $\\pm$ s.d. over 5 seeds", fontsize=7.5)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(os.path.join(OUT, "fig3_scores.pdf"))


# ---------------------------------------------------------------- 4. ImageNet-label gates
def fig_gates():
    gates = ["ViT-B\n(v4)", "ConvNeXt\n-L", "BEiT-v2\n-L", "Learned\n(OE)"]
    false_rej = [0.95, 0.57, 0.52, 0.06]      # training images called novel (%)
    cifar_flag = [98.18, 98.42, 98.91, 99.54]  # CIFAR-100 non-reptile images called novel (%)
    rept_kept = [66.0, 64.7, 85.3, 82.7]       # CIFAR-100 reptile images kept as known (%)
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.0))
    for ax, v, t, yl, fmt in [(axs[0], false_rej, "(a) Training images wrongly\ncalled novel (%) $\\downarrow$", (0, 1.15), "{:.2f}"),
                              (axs[1], cifar_flag, "(b) CIFAR-100 non-reptile\nimages caught (%) $\\uparrow$", (95, 100.4), "{:.1f}"),
                              (axs[2], rept_kept, "(c) CIFAR-100 reptiles kept\nas known (%) $\\uparrow$", (0, 100), "{:.1f}")]:
        bars(ax, gates, [v], [C1], width=0.62, fmt=fmt, ylim=yl)
        ax.set_title(t, fontsize=7.5)
        ax.tick_params(axis="x", labelsize=6.2)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(OUT, "fig4_gates.pdf"))


# ---------------------------------------------------------------- 5. transductive steps (cluster_vote / self_train)
def fig_transductive():
    m0 = ["Per-image\n(v4 gate)", "Clusters\n(k=500)", "Consensus\n(9 runs)", "+ self-train\n(9/9)", "+ self-train\n(8/9)"]
    s0 = [[89.44, 95.37, 97.59, 97.22, 97.41], [82.56, 87.78, 90.33, 83.22, 87.56]]
    m1 = ["Consensus\n(9 runs)", "+ self-train\n(9/9)", "+ self-train\n(8/9)"]
    s1 = [[94.34, 97.55, 96.98], [98.30, 94.79, 96.10]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.2), gridspec_kw={"width_ratios": [5, 3.2]})
    bars(a, m0, s0, [C1, C2], labels=["seen breeds: correct breed", "new breeds: called new"], width=0.38, ylim=(75, 101))
    bars(b, m1, s1, [C1, C2], width=0.38, ylim=(75, 101))
    for ax, t in [(a, "(a) Novelty split, seed 0 (1,440 val images)"), (b, "(b) Seed 1 (1,529 images)")]:
        ax.set_title(t, fontsize=7.5); ax.tick_params(axis="x", labelsize=6.2)
    a.set_ylabel("Subclass accuracy (%)")
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(OUT, "fig5_transductive.pdf"))


# ---------------------------------------------------------------- 1b. the journey in errors (how each step improved)
N_TEST, N_NOVEL = 11180, 3161            # novel-superclass count inferred from the leaderboard (report Sec. 3)
N_SEEN = N_TEST - N_NOVEL
LB = [  # version, what changed, super overall / seen / unseen, sub overall / seen / unseen  (None = not recorded)
    ("Baseline", "CLIP ViT-B/32\nstarter", 80.42, 99.14, 32.91, 13.10, 60.75, 0.24),
    ("v1", "sup. ViT LP\n+ centroid", 89.13, 87.22, 93.99, 89.47, 73.50, 93.79),
    ("v2", "DINOv2 LP\n+ energy", 85.28, 79.79, 99.21, 90.06, 75.22, 94.07),
    ("v3", "kNN\nsuperclass", 92.52, 94.44, 87.66, 89.99, 75.73, 93.84),
    ("v4", "ImageNet\nlabel gate", 98.23, 98.70, 97.03, 90.00, 75.47, 93.92),
    ("v7", "CLIP-L gate\n+ LP-FT", 98.09, 98.78, 96.36, 90.15, 77.11, 93.67),
    ("v8", "cluster\nvoting", 98.99, None, None, None, None, None),
    ("v10", "9-run consensus\n+ referee", 99.17, 99.55, 98.20, 95.64, 89.31, 97.34),
    ("v12b", "+ BEiT gate\n(fish fix)", 99.58, 99.54, 99.68, 95.64, 89.31, 97.34),
]


def fig_journey():
    """Superclass errors (log scale) for every submission, annotated with what changed."""
    vs = [r[0] for r in LB]
    err = [round(N_TEST * (100 - r[2]) / 100) for r in LB]
    fig, ax = plt.subplots(figsize=(W, 2.3))
    x = np.arange(len(vs))
    ax.plot(x, err, color=C1, lw=2, marker="o", ms=6, mec="white", mew=1.2, zorder=3)
    for xi, e, r in zip(x, err, LB):
        ax.annotate(f"{e:,} errors\n{r[2]:.2f}%", (xi, e), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=6.3, color=INK)
    for i in range(1, len(err)):
        d = err[i] - err[i - 1]
        col = C1 if d < 0 else C2
        ax.annotate(f"{d:+,}", ((x[i - 1] + x[i]) / 2, np.sqrt(err[i - 1] * err[i])), ha="center", va="center",
                    fontsize=6, color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
    ax.axhline(22, color=INK2, lw=0.8, ls="--")
    ax.text(len(vs) - 0.6, 24, "top-5 cut-off ($\\leq$22 errors, 99.80%)", fontsize=6.3, color=INK2, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(15, 4500)
    ax.set_yticks([25, 50, 100, 200, 500, 1000, 2000], ["25", "50", "100", "200", "500", "1,000", "2,000"])
    ax.minorticks_off()
    ax.set_xticks(x, [f"{r[0]}\n{r[1]}" for r in LB], fontsize=5.8)
    ax.set_xlim(-0.5, len(vs) - 0.5)
    ax.set_ylabel("Superclass errors on 11,180 test images\n(log scale)")
    ax.grid(axis="y", which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_journey.pdf"))


def fig_breakdown():
    """(a) where the superclass errors are; (b) subclass accuracy by version."""
    rows = [r for r in LB if r[3] is not None and r[0] != "Baseline"]
    vs = [r[0] for r in rows]
    seen_err = [round(N_SEEN * (100 - r[3]) / 100) for r in rows]
    nov_err = [round(N_NOVEL * (100 - r[4]) / 100) for r in rows]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.4), gridspec_kw={"width_ratios": [1.1, 1]})
    x = np.arange(len(vs))
    a.bar(x, seen_err, 0.6, color=C1, label="seen image wrong", zorder=2)
    a.bar(x, nov_err, 0.6, bottom=np.array(seen_err) + 8, color=C2, label="novel image missed", zorder=2)
    a.set_ylim(0, 1900)
    for xi, s_, n_, r in zip(x, seen_err, nov_err, rows):
        a.text(xi, s_ + n_ + 30 + (70 if xi % 2 else 0) * (s_ + n_ < 300), f"{s_}+{n_}", ha="center", fontsize=5.8, color=INK)
    a.set_xticks(x, vs, fontsize=7)
    a.set_ylabel("Superclass errors")
    a.set_title("(a) Superclass errors: seen + novel\n(baseline 69+2,121; v8 not broken down)", fontsize=7.5)
    a.legend(loc="upper right", fontsize=6.3)
    sub = [(r[0], r[5], r[6], r[7]) for r in rows if r[0] != "Baseline"]
    xs = np.arange(len(sub))
    for k, (col, lab) in enumerate([(C1, "overall"), (C2, "seen subclasses"), (C3, "novel subclasses")]):
        ys = [r[k + 1] for r in sub]
        b.plot(xs, ys, color=col, lw=2, marker="o", ms=4.5, mec="white", mew=1, zorder=3)
        dy = {"overall": -2.2, "novel subclasses": 1.6}.get(lab, 0)
        b.text(xs[-1] + 0.15, ys[-1] + dy, f"{lab} {ys[-1]:.1f}", fontsize=6.3, color=INK, va="center")
    b.set_xticks(xs, [r[0] for r in sub], fontsize=7)
    b.set_xlim(-0.3, len(sub) + 1.6)
    b.set_ylim(70, 100)
    b.set_ylabel("Subclass accuracy (%)")
    b.set_title("(b) Subclass accuracy by version\n(baseline: 13.1 overall, off the chart)", fontsize=7.5)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(os.path.join(OUT, "fig1b_breakdown.pdf"))


# ---------------------------------------------------------------- 6. synthetic shift set (synth_data.py / synth_eval.py)
def fig_synth():
    import pandas as pd
    import torch
    from PIL import Image
    root = os.path.join(os.path.dirname(OUT), "..")
    T = pd.read_csv(os.path.join(root, "data", "synth_data.csv"))
    E = torch.load(os.path.join(root, "features", "synth_eval.pt"), weights_only=False)
    fig = plt.figure(figsize=(W, 2.55))
    gs = fig.add_gridspec(3, 7, width_ratios=[1, 1, 1, 1, 0.55, 2.6, 0.05], wspace=0.05, hspace=0.12)
    picks = {"novel_super": ["goldfish", "tarantula", "koala", "monarch"],
             "new_breed": ["flamingo", "borzoi", "box turtle", "toucan"],
             "seen": ["Scotch terrier", "Chihuahua", "king penguin", "Komodo dragon"]}
    rowname = {"novel_super": "novel\nsuperclass", "new_breed": "new\nbreed", "seen": "seen\nclass"}
    for r, (g, names) in enumerate(picks.items()):
        for c, n in enumerate(names):
            ax = fig.add_subplot(gs[r, c])
            row = T[(T.group == g) & (T.name.str.split(",").str[0] == n)]
            if len(row):
                ax.imshow(Image.open(os.path.join(root, "data", "synth_images", row.image.iloc[0])))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if c == 0:
                ax.set_ylabel(rowname[g], fontsize=6.5, rotation=0, ha="right", va="center", labelpad=4)
    fig.text(0.29, 0.97, "(a) generated with the dataset's prompt template", ha="center", fontsize=7.5, fontweight="bold")
    ax = fig.add_subplot(gs[:, 5])
    lb = {"v1": 89.13, "v2": 85.28, "v3": 92.52, "v4": 98.23, "v7": 98.09, "v8": 98.99, "v10": 99.17}
    xs = [E["scores"][v]["test_like"] for v in lb]
    ys = list(lb.values())
    ax.scatter(xs, ys, s=28, color=C1, edgecolor="white", linewidth=0.8, zorder=3)
    for v, xv, yv in zip(lb, xs, ys):
        off = {"v4": (-12, -2), "v7": (3, -9), "v8": (-12, 2), "v10": (-4, 4)}.get(v, (4, 3))
        ax.annotate(v, (xv, yv), textcoords="offset points", xytext=off, fontsize=6.5)
    ax.set_xlabel("Synthetic set, test-weighted superclass acc. (%)", fontsize=7)
    ax.set_ylabel("Leaderboard superclass acc. (%)", fontsize=7)
    ax.grid(axis="both")
    ax.set_title(f"(b) proxy vs. leaderboard (Spearman $\\rho$ = {E['spearman']:.2f})", fontsize=7.5)
    ax.tick_params(labelsize=6.5)
    fig.savefig(os.path.join(OUT, "fig6_synth.pdf"))


if __name__ == "__main__":
    for f in (fig_synth, fig_journey, fig_breakdown, fig_matrix, fig_scores, fig_gates, fig_transductive):
        f()
    print("wrote", sorted(os.listdir(OUT)))
