"""One experiment, end to end:  features -> split -> train -> evaluate (argmax + novelty) -> results JSON.

    python run.py --backbone clip --strategy lp   --split novelty --root data --out <drive dir>
    python run.py --backbone clip --strategy lpft --split novelty --root data --out <drive dir>   # GPU

Strategies:
  lp    train heads on cached frozen features (seconds, CPU is fine)
  ft    fine-tune backbone + randomly initialized heads on images (GPU)
  lpft  fine-tune backbone + heads initialized from the LP run with the same backbone/split/seed (GPU)

Writes (one file per run, so teammates never overwrite each other):
  <out>/results/<run>.json               full config + metrics + novelty report
  <out>/checkpoints/<run>_heads.pt       heads state_dict
  <out>/checkpoints/<run>_posthoc.pt     fitted T / tau / t for each novelty score + class centroids (for submissions)
  ft/lpft only: <out>/checkpoints/<run>_model.pt (full fine-tuned weights), <out>/checkpoints/<run>_ft.pt
  (resumable training state), and <out>/features/<run>_<train|test>.pt (features from the fine-tuned backbone)
"""
import argparse
import datetime
import json
import os

import torch

import data
from analysis import extra_metrics
from evaluate import SCORES, evaluate_heads, make_context, novelty_report, novelty_score
from extract_features import extract, extract_with, feature_path
from model import DualHeadModel, Heads, load_backbone
from train import finetune, train_linear_probe


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, help="clip | dinov2 | supervised | scratch (CNN, no pretraining)")
    ap.add_argument("--strategy", default="lp", choices=["lp", "ft", "lpft"])
    ap.add_argument("--split", default="random", help="random | novelty | loso_bird | loso_dog | loso_reptile")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default="data", help="folder with CSVs + train_images/ + test_images/")
    ap.add_argument("--out", default=".", help="where features/, results/, checkpoints/ go (Drive on Colab)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only first N images")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # LP hyperparameters
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lam", type=float, default=1.0, help="weight on the subclass loss")
    # FT / LP-FT hyperparameters
    ap.add_argument("--ft_epochs", type=int, default=10)
    ap.add_argument("--ft_lr_backbone", type=float, default=1e-5)
    ap.add_argument("--ft_lr_heads", type=float, default=1e-3)
    ap.add_argument("--ft_weight_decay", type=float, default=0.05)
    ap.add_argument("--ft_batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)
    # Novelty / post-hoc (fit on val; see evaluate.PostHoc)
    ap.add_argument("--w_seen_super", type=float, default=0.5,
                    help="threshold objective weight on seen-class accuracy vs novel rejection (super level)")
    ap.add_argument("--w_seen_sub", type=float, default=0.5, help="same, subclass level")
    ap.add_argument("--super_q_from_loso", action="store_true",
                    help="if val has no novel superclass (novelty split), set tau_super so it rejects the median "
                         "fraction of known-superclass val images that the LOSO runs' tuned thresholds rejected")
    ap.add_argument("--no_consistent", action="store_true",
                    help="don't restrict the subclass argmax to children of the predicted superclass")
    return ap.parse_args(argv)


def run_name_of(a):
    return f"{a.backbone}_{a.strategy}_{a.split}_s{a.seed}" + (f"_limit{a.limit}" if a.limit else "")


def load_or_extract(a):
    path = feature_path(a.out, a.backbone, "train", a.limit)
    if not os.path.exists(path):
        print(f"No cached features at {path}; extracting...")
        extract(a.backbone, a.root, a.out, a.device, limit=a.limit)
    return torch.load(path, weights_only=False)


def split_masks(feats, split):
    """is_val mask over the rows of a feature file + labels with held-out classes relabeled as novel."""
    val_names = set(split["val"])
    is_val = torch.tensor([n in val_names for n in feats["names"]])
    ys, yb = data.apply_split_labels(feats["names"], feats["y_super"], feats["y_sub"], split)
    return is_val, ys, yb


def get_lp_heads(a, cfg, z_tr, ys_tr, yb_tr):
    """LP heads for this backbone/split/seed: load the LP run's checkpoint if it exists (so LP-FT starts from the
    exact LP model that was evaluated), else train them."""
    lp_ckpt = os.path.join(a.out, "checkpoints",
                           f"{a.backbone}_lp_{a.split}_s{a.seed}" + (f"_limit{a.limit}" if a.limit else "") + "_heads.pt")
    heads = Heads(z_tr.shape[1])
    if a.strategy != "lp" and os.path.exists(lp_ckpt):
        heads.load_state_dict(torch.load(lp_ckpt, weights_only=True))
        print(f"Loaded LP heads from {lp_ckpt}")
        return heads, None
    return train_linear_probe(z_tr, ys_tr, yb_tr, cfg)


def run_finetune(a, cfg, run_name, feats, split, lp_heads):
    """FT / LP-FT on images; then re-extract features with the fine-tuned backbone so evaluation is identical to LP."""
    backbone, spec = load_backbone(a.backbone)
    heads = Heads()
    if a.strategy == "lpft":
        heads.load_state_dict(lp_heads.state_dict())
    elif a.backbone != "scratch":             # FT: random heads, but same input standardization as LP
        heads.mu.copy_(lp_heads.mu)
        heads.sigma.copy_(lp_heads.sigma)
    # scratch: keep mu = 0, sigma = 1. Statistics of a randomly initialized network's features stop describing the
    # features as soon as training moves them (pretrained backbones barely move, so there the LP statistics stay valid).
    model = DualHeadModel(backbone, heads)

    df = data.load_train_table(a.root)
    if a.limit:
        df = df.iloc[: a.limit]
    df = df[df["image"].isin(set(split["train"]))]          # held-out (novel) classes are never trained on
    train_ds = data.ImageDataset(os.path.join(a.root, "train_images"), df["image"], data.get_train_transform(spec),
                                 df["superclass_index"], df["subclass_index"])
    ckpt_dir = os.path.join(a.out, "checkpoints")
    history = finetune(model, train_ds, cfg, os.path.join(ckpt_dir, run_name + "_ft.pt"), a.device)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, run_name + "_model.pt"))
    extract_with(model.backbone, spec, run_name, a.root, a.out, a.device, limit=a.limit)
    ft_feats = torch.load(feature_path(a.out, run_name, "train", a.limit), weights_only=False)
    assert ft_feats["names"] == feats["names"], "feature rows out of order"
    return model.heads.cpu(), ft_feats, history


def main(argv=None):
    a = parse_args(argv)
    cfg = vars(a)
    run_name = run_name_of(a)
    os.makedirs(os.path.join(a.out, "checkpoints"), exist_ok=True)

    # 1. Features from the frozen pretrained backbone (cached: only the first run per backbone pays the GPU cost)
    feats = load_or_extract(a)

    # 2. Split: which rows are val, and relabel held-out classes as novel
    split = data.get_split(a.root, a.split, a.seed)
    is_val, ys, yb = split_masks(feats, split)
    z = feats["z"]
    print(f"train {int((~is_val).sum())} / val {int(is_val.sum())} images "
          f"(val novel-sub {int((yb[is_val] == data.NOVEL_SUB).sum())}, novel-super {int((ys[is_val] == data.NOVEL_SUPER).sum())})")

    # 3. Train
    heads, history = get_lp_heads(a, cfg, z[~is_val], ys[~is_val], yb[~is_val])
    if a.strategy in ("ft", "lpft"):
        heads, feats, history = run_finetune(a, cfg, run_name, feats, split, heads)

    # 4-5. Evaluate (argmax + novelty) and save
    return evaluate_and_save(cfg, run_name, heads, feats, split, history,
                             features_name=a.backbone if a.strategy == "lp" else run_name)


def loso_reject_rates(cfg):
    """Per novelty score: median over the 3 leave-one-superclass-out runs (same backbone/strategy/seed, already run
    into cfg["out"]) of the fraction of known-superclass val images their tuned tau_super rejects.

    Why: the novelty split has no novel-superclass images, so tau_super can't be tuned on it. The LOSO runs can tune
    it (they hold out a real superclass); this transfers their operating point as a rejection rate, which is
    comparable across models even though raw score scales are not."""
    rates = {s: [] for s in SCORES}
    for name in data.SUPER_NAMES:
        run = f"{cfg['backbone']}_{cfg['strategy']}_loso_{name}_s{cfg['seed']}" + (f"_limit{cfg['limit']}" if cfg.get("limit") else "")
        ck = os.path.join(cfg["out"], "checkpoints")
        if not os.path.exists(os.path.join(ck, run + "_posthoc.pt")):
            raise SystemExit(f"--super_q_from_loso needs {run}: run.py --split loso_{name} first")
        heads = Heads()
        heads.load_state_dict(torch.load(os.path.join(ck, run + "_heads.pt"), weights_only=True))
        heads.eval()
        post = torch.load(os.path.join(ck, run + "_posthoc.pt"), weights_only=False)
        lim = cfg.get("limit")
        feats = torch.load(feature_path(cfg["out"], post["features"], "train", lim), weights_only=False)
        is_val, ys, _ = split_masks(feats, data.get_split(cfg["root"], f"loso_{name}", cfg["seed"]))
        z = feats["z"][is_val]
        known = ys[is_val] != data.NOVEL_SUPER
        with torch.no_grad():
            sup_l, _ = heads(z)
        for s in SCORES:
            p = post["states"][s]["params"]["super"]
            sc = novelty_score(s, sup_l, p["T"], (z - heads.mu) / heads.sigma, post["ctx"]["centroids_super"])
            rates[s].append(float((sc[known] < p["tau"]).float().mean()))
    out = {s: float(torch.tensor(r).median()) for s, r in rates.items()}
    print("super rejection rates from LOSO runs (median):", {s: round(v, 3) for s, v in out.items()})
    return out


def evaluate_and_save(cfg, run_name, heads, feats, split, history, features_name):
    """Shared by run.py and wise_ft.py: val metrics (argmax), novelty report (cross-fit), then write
    results/<run>.json, checkpoints/<run>_heads.pt and checkpoints/<run>_posthoc.pt under cfg["out"]."""
    out = cfg["out"]
    is_val, ys, yb = split_masks(feats, split)
    z = feats["z"]
    heads.eval()
    metrics = evaluate_heads(heads, z[is_val], ys[is_val], yb[is_val])
    metrics["train"] = evaluate_heads(heads, z[~is_val], ys[~is_val], yb[~is_val])  # to spot overfitting
    del metrics["train"]["per_superclass"]
    ctx = make_context(heads, z[~is_val], ys[~is_val], yb[~is_val], data.sub_to_super(data.load_train_table(cfg["root"])))
    q = loso_reject_rates(cfg) if cfg.get("super_q_from_loso") else 0.0
    report, fitted = novelty_report(heads, z[is_val], ys[is_val], yb[is_val], ctx, seed=cfg["seed"],
                                    w_seen_super=cfg["w_seen_super"], w_seen_sub=cfg["w_seen_sub"],
                                    consistent=not cfg["no_consistent"], super_fallback_q=q)
    metrics["super_fallback_q"] = q
    metrics.update(extra_metrics(heads, feats, split, seed=cfg["seed"]))   # prototype + prior-shift (analysis.py)

    def objective(r):     # pick the score with the best balanced cross-fit accuracy on val
        c = r["crossfit"]
        vals = [v for v in (c["sub_seen"], c["sub_unseen"], c["super_unseen"]) if v is not None]
        return sum(vals) / len(vals)
    best = max(SCORES, key=lambda s: objective(report[s]))
    metrics["novelty"] = report
    metrics["best_score"] = best

    result = {"run": run_name, "time": datetime.datetime.now().isoformat(timespec="seconds"),
              "config": cfg, "split_info": {k: split.get(k) for k in ("kind", "novel_sub", "novel_super")},
              "metrics": metrics, "loss_history": history}
    for d in ("results", "checkpoints"):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    with open(os.path.join(out, "results", run_name + ".json"), "w") as f:
        json.dump(result, f, indent=2)
    torch.save(heads.state_dict(), os.path.join(out, "checkpoints", run_name + "_heads.pt"))
    torch.save({"best": best, "states": {s: fitted[s].state() for s in SCORES}, "ctx": ctx,
                "features": features_name, "limit": cfg.get("limit")},
               os.path.join(out, "checkpoints", run_name + "_posthoc.pt"))

    m = metrics
    print(f"\n=== {run_name} (val, argmax) ===")
    print(f"super acc {m['super_overall']}  |  sub acc {m['sub_overall']}  |  CE super {m['ce_super']}  sub {m['ce_sub']}")
    for name, s in m["per_superclass"].items():
        print(f"  {name:8s} n={s['n']:4d}  super {s['super_acc']}  sub {s['sub_acc']}")
    print(f"train: super {m['train']['super_overall']}  sub {m['train']['sub_overall']}")
    pn = m["prototype_novel_sub"]
    print(f"prototype acc on {pn['n_classes']} held-out subclasses: 1-shot {pn.get('1shot')}  5-shot {pn.get('5shot')}"
          f"  |  seen NCM acc {m['seen_ncm_acc']}")
    ps = m["prior_shift"]
    if ps:
        print(f"prior shift (Dir({ps['dirichlet_a']})): argmax {ps['shifted_acc_mean']} (worst {ps['shifted_acc_worst']})"
              f"  EM-adapted {ps['em_acc_mean']} (worst {ps['em_acc_worst']})  balanced {ps['balanced_acc']}")
    print("\n=== novelty rejection (val, 2-fold cross-fit) ===")
    print(f"{'score':9s} {'AUROCsup':>8s} {'AUROCsub':>8s} {'sup_seen':>8s} {'sup_unsn':>8s} {'sub_seen':>8s} "
          f"{'sub_unsn':>8s} {'CEsup':>6s} {'CEsub':>6s} {'estTest':>7s}")
    for s in SCORES:
        r, c = report[s], report[s]["crossfit"]
        print(f"{s:9s} {str(r['auroc_super']):>8s} {str(r['auroc_sub_within_known_super']):>8s} {str(c['super_seen']):>8s} "
              f"{str(c['super_unseen']):>8s} {str(c['sub_seen']):>8s} {str(c['sub_unseen']):>8s} "
              f"{c['ce_super_novel_aware']:6.3f} {c['ce_sub_novel_aware']:6.3f} {str(c['est_test_sub_overall']):>7s}"
              + ("  <- best" if s == best else ""))
    return result


if __name__ == "__main__":
    main()
