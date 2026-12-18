"""Build the proposal's 3 x 4 matrix (backbone x {LP, FT, LP-FT, WiSE-FT}) from finished runs.

    python analyze_runs.py --out <dir with results/ checkpoints/ features/> --root data [--split novelty]

Every number is recomputed here from each run's saved heads + features with identical settings (no LOSO-transferred
superclass threshold, same seed, same cross-fit), so rows are comparable even if the runs were made with different
run.py flags. Writes <out>/results_matrix.md and <out>/wise_curve.png.

For WiSE-FT, only alphas whose features were saved (wise_ft.py --save_alphas) can be recomputed here; the curve uses
the per-alpha JSONs that wise_ft.py writes (those already include the analysis.py metrics).
"""
import argparse
import glob
import json
import os

import torch

import data
from analysis import extra_metrics
from evaluate import evaluate_heads, make_context, novelty_report
from extract_features import feature_path
from model import Heads
from run import split_masks

STRATS = ["lp", "ft", "lpft"]


def summarize(heads, feats, split, sub_to_super, seed=0):
    """Uniform metrics for one model on one split."""
    is_val, ys, yb = split_masks(feats, split)
    z = feats["z"]
    heads.eval()
    with torch.no_grad():
        arg = evaluate_heads(heads, z[is_val], ys[is_val], yb[is_val])
        ctx = make_context(heads, z[~is_val], ys[~is_val], yb[~is_val], sub_to_super)
        rep, _ = novelty_report(heads, z[is_val], ys[is_val], yb[is_val], ctx, seed=seed)
        extra = extra_metrics(heads, feats, split, seed=seed)
    best = max(rep, key=lambda s: (rep[s]["crossfit"]["sub_seen"] + rep[s]["crossfit"]["sub_unseen"]) / 2)
    return {"argmax_sub_seen": arg["sub_seen"], "argmax_super_seen": arg["super_seen"],
            "best_score": best, "auroc_sub": rep[best]["auroc_sub_within_known_super"],
            "auroc_sub_all": {s: rep[s]["auroc_sub_within_known_super"] for s in rep},
            "rej_sub_seen": rep[best]["crossfit"]["sub_seen"], "rej_sub_unseen": rep[best]["crossfit"]["sub_unseen"],
            "ce_sub": rep[best]["crossfit"]["ce_sub_novel_aware"], **extra}


def load_run(out, run):
    ck = os.path.join(out, "checkpoints")
    post_p = os.path.join(ck, run + "_posthoc.pt")
    if not os.path.exists(post_p):
        return None, None
    post = torch.load(post_p, weights_only=False)
    if not post.get("features"):
        return None, None
    heads = Heads()
    heads.load_state_dict(torch.load(os.path.join(ck, run + "_heads.pt"), weights_only=True))
    feats = torch.load(feature_path(out, post["features"], "train", post.get("limit")), weights_only=False)
    return heads, feats


def wise_rows(out, bb, split, seed):
    rows = []
    for p in glob.glob(os.path.join(out, "results", f"{bb}_wise-*_{split}_s{seed}.json")):
        r = json.load(open(p))
        m = r["metrics"]
        if "prototype_novel_sub" not in m:
            continue
        b = m["best_score"]
        rows.append({"ft": r["run"].split("_")[1].split("-")[1], "alpha": r["config"]["alpha"],
                     "argmax_sub_seen": m["sub_seen"], "rej_sub_seen": m["novelty"][b]["crossfit"]["sub_seen"],
                     "ps_arg": (m.get("prior_shift") or {}).get("shifted_acc_mean"),
                     "ps_em": (m.get("prior_shift") or {}).get("em_acc_mean"),
                     "rej_sub_unseen": m["novelty"][b]["crossfit"]["sub_unseen"],
                     "auroc_sub": m["novelty"][b]["auroc_sub_within_known_super"],
                     "proto1": m["prototype_novel_sub"].get("1shot"), "proto5": m["prototype_novel_sub"].get("5shot"),
                     "seen_ncm": m["seen_ncm_acc"]})
    return sorted(rows, key=lambda x: (x["ft"], x["alpha"]))


def seed_table(a):
    """LP over several seeds. A seed changes which subclasses are held out and the 10% val sample, so the std here
    is the noise floor that single-seed differences in the matrix have to clear."""
    import statistics as st
    s2s = data.sub_to_super(data.load_train_table(a.root))
    keys = [("argmax_sub_seen", "Sub seen (argmax)"), ("rej_sub_seen", "Sub seen (w/ rejection)"),
            ("rej_sub_unseen", "Sub unseen (novel)"), ("auroc_msp", "AUROC msp"), ("auroc_energy", "AUROC energy"),
            ("auroc_centroid", "AUROC centroid"), ("proto1", "Proto 1-shot"), ("ps_arg", "Prior-shift argmax"),
            ("ps_em", "Prior-shift EM")]
    lines = [f"# LP on the `{a.split}` split, mean ± std over seeds {a.seeds}", "",
             "| Backbone | n | " + " | ".join(k[1] for k in keys) + " |", "|---|---|" + "---|" * len(keys)]
    raw = {}
    for bb in a.backbones:
        rows = []
        for seed in a.seeds:
            heads, feats = load_run(a.out, f"{bb}_lp_{a.split}_s{seed}")
            if heads is None:
                continue
            m = summarize(heads, feats, data.get_split(a.root, a.split, seed), s2s, seed)
            ps = m.get("prior_shift") or {}
            rows.append({**m, **{f"auroc_{k}": v for k, v in m["auroc_sub_all"].items()},
                         "proto1": m["prototype_novel_sub"].get("1shot"),
                         "ps_arg": ps.get("shifted_acc_mean"), "ps_em": ps.get("em_acc_mean")})
        if not rows:
            continue
        raw[bb] = rows
        cells = []
        for k, _ in keys:
            v = [r[k] for r in rows]
            d = 3 if k.startswith("auroc") else 1
            cells.append(f"{st.mean(v):.{d}f} ± {st.stdev(v) if len(v) > 1 else 0:.{d}f}")
        lines.append(f"| {bb} | {len(rows)} | " + " | ".join(cells) + " |")
    with open(os.path.join(a.out, "results_seeds.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "results_seeds.json"), "w") as f:
        json.dump(raw, f, indent=2, default=str)
    print("\n".join(lines) + "\n")


def matrix_seed_table(a):
    """LP / FT / LP-FT for every backbone over several seeds: mean and half-range (with 2 seeds a std is not
    meaningful, so we print mean ± |difference|/2 and keep the per-seed values in the JSON)."""
    s2s = data.sub_to_super(data.load_train_table(a.root))
    keys = [("argmax_sub_seen", "Sub seen (argmax)"), ("rej_sub_seen", "Sub seen (w/ rejection)"),
            ("rej_sub_unseen", "Sub unseen (novel)"), ("auroc_sub", "AUROC sub"), ("proto1", "Proto 1-shot")]
    names = {"lp": "LP", "ft": "FT", "lpft": "LP-FT"}
    lines = [f"# LP / FT / LP-FT on the `{a.split}` split over seeds {a.matrix_seeds}: mean ± half-range", "",
             "| Backbone | Strategy | n | " + " | ".join(k[1] for k in keys) + " |", "|---|---|---|" + "---|" * len(keys)]
    raw = {}
    for bb in a.backbones:
        for st in STRATS:
            rows = []
            for seed in a.matrix_seeds:
                heads, feats = load_run(a.out, f"{bb}_{st}_{a.split}_s{seed}")
                if heads is None:
                    continue
                m = summarize(heads, feats, data.get_split(a.root, a.split, seed), s2s, seed)
                rows.append({"seed": seed, **{k: m[k] for k in ("argmax_sub_seen", "rej_sub_seen", "rej_sub_unseen", "auroc_sub")},
                             "proto1": m["prototype_novel_sub"].get("1shot")})
            if not rows:
                continue
            raw[f"{bb}_{st}"] = rows
            cells = []
            for k, _ in keys:
                v = [r[k] for r in rows]
                d = 3 if k.startswith("auroc") else 1
                cells.append(f"{sum(v) / len(v):.{d}f} ± {(max(v) - min(v)) / 2:.{d}f}")
            lines.append(f"| {bb} | {names[st]} | {len(rows)} | " + " | ".join(cells) + " |")
    with open(os.path.join(a.out, "results_matrix_seeds.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "results_matrix_seeds.json"), "w") as f:
        json.dump(raw, f, indent=2)
    print("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--split", default="novelty")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wise_alpha", type=float, default=0.5, help="alpha shown in the WiSE-FT row of the matrix")
    ap.add_argument("--seeds", type=int, nargs="*", default=[],
                    help="also write results_seeds.md: LP mean +- std over these seeds (each seed = different held-out subclasses)")
    ap.add_argument("--backbones", nargs="+", default=["supervised", "dinov2", "clip"])
    ap.add_argument("--matrix_seeds", type=int, nargs="*", default=[],
                    help="also write results_matrix_seeds.md: LP / FT / LP-FT averaged over these seeds")
    a = ap.parse_args(argv)
    if a.seeds:
        seed_table(a)
    if a.matrix_seeds:
        matrix_seed_table(a)
    split = data.get_split(a.root, a.split, a.seed)
    s2s = data.sub_to_super(data.load_train_table(a.root))

    table, wise = {}, {}
    for bb in a.backbones:
        for st in STRATS:
            run = f"{bb}_{st}_{a.split}_s{a.seed}"
            heads, feats = load_run(a.out, run)
            if heads is not None:
                print("summarizing", run)
                table[(bb, st)] = summarize(heads, feats, split, s2s, a.seed)
        wise[bb] = wise_rows(a.out, bb, a.split, a.seed)

    cols = [("argmax_sub_seen", "Sub acc seen (argmax)"), ("rej_sub_seen", "Sub seen (w/ rejection)"),
            ("rej_sub_unseen", "Sub unseen (novel)"), ("auroc_sub", "AUROC sub"),
            ("proto1", "Proto 1-shot (novel)"), ("proto5", "Proto 5-shot (novel)"), ("seen_ncm", "NCM seen"),
            ("ps_arg", "Prior-shift argmax"), ("ps_em", "Prior-shift EM")]
    names = {"lp": "LP", "ft": "FT", "lpft": "LP-FT"}

    def flat(m):
        ps = m.get("prior_shift") or {}
        return {**m, "proto1": m["prototype_novel_sub"].get("1shot"), "proto5": m["prototype_novel_sub"].get("5shot"),
                "seen_ncm": m["seen_ncm_acc"], "ps_arg": ps.get("shifted_acc_mean"), "ps_em": ps.get("em_acc_mean")}

    lines = [f"# 3 x 4 matrix — `{a.split}` split, seed {a.seed}", "",
             "All numbers are % on the validation split, recomputed with identical post-hoc settings. "
             "Rejection columns: 2-fold cross-fit, best of MSP/energy/centroid by mean(seen, unseen). "
             "Proto = few-shot nearest-centroid accuracy among the held-out subclasses (features only, no head). "
             "Prior-shift = seen-subclass accuracy under Dirichlet(0.5) resampled class priors, mean of 50 draws.", "",
             "| Backbone | Strategy | " + " | ".join(c[1] for c in cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for bb in a.backbones:
        for st in STRATS:
            if (bb, st) in table:
                m = flat(table[(bb, st)])
                lines.append(f"| {bb} | {names[st]} | " + " | ".join(str(m.get(k)) for k, _ in cols) + " |")
        for w in wise[bb]:
            if abs(w["alpha"] - a.wise_alpha) < 1e-9:
                lines.append(f"| {bb} | WiSE({names[w['ft']]}, α={w['alpha']:g}) | " + " | ".join(str(w.get(k)) for k, _ in cols) + " |")
    with open(os.path.join(a.out, "results_matrix.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "results_matrix.json"), "w") as f:
        json.dump({"matrix": {f"{k[0]}_{k[1]}": v for k, v in table.items()}, "wise": wise}, f, indent=2)
    print("\n".join(lines))

    if any(wise.values()):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
        colors = {"supervised": "#2a78b5", "dinov2": "#d9822b", "clip": "#3a9a5b", "scratch": "#777777"}
        for bb, rows in wise.items():
            for ft, ls in (("lpft", "-"), ("ft", "--")):
                r = [x for x in rows if x["ft"] == ft]
                if not r:
                    continue
                al = [x["alpha"] for x in r]
                axes[0].plot(al, [x["argmax_sub_seen"] for x in r], ls, color=colors[bb], label=f"{bb} {names[ft]}")
                axes[1].plot(al, [x["proto1"] for x in r], ls, color=colors[bb], label=f"{bb} {names[ft]}")
        axes[0].set(title="Seen subclass accuracy (argmax)", xlabel="α  (0 = LP, 1 = fine-tuned)", ylabel="%")
        axes[1].set(title="Novel subclasses: 1-shot prototype accuracy", xlabel="α  (0 = LP, 1 = fine-tuned)")
        for ax in axes:
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, "wise_curve.png"), dpi=150)
        print("wrote", os.path.join(a.out, "wise_curve.png"))


if __name__ == "__main__":
    main()
