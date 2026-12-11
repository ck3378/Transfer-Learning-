"""One experiment, end to end:  features (cached) -> split -> train heads -> evaluate -> results JSON.

    python run.py --backbone clip --strategy lp --split random --seed 0 --root data --out <drive dir>

Writes <out>/results/<backbone>_<strategy>_<split>_s<seed>.json (full config + metrics; one file per run so
teammates never overwrite each other) and <out>/checkpoints/<same name>_heads.pt.
"""
import argparse
import datetime
import json
import os

import torch

import data
from evaluate import evaluate_heads
from extract_features import extract, feature_path
from train import train_linear_probe


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, help="clip | dinov2 | supervised")
    ap.add_argument("--strategy", default="lp", choices=["lp"])  # ft / lpft added later
    ap.add_argument("--split", default="random")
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
    return ap.parse_args()


def main():
    a = parse_args()
    cfg = vars(a)
    run_name = f"{a.backbone}_{a.strategy}_{a.split}_s{a.seed}" + (f"_limit{a.limit}" if a.limit else "")

    # 1. Features: reuse the cache if it exists (only the first run per backbone pays the GPU cost)
    path = feature_path(a.out, a.backbone, "train", a.limit)
    if not os.path.exists(path):
        print(f"No cached features at {path}; extracting...")
        extract(a.backbone, a.root, a.out, a.device, limit=a.limit)
    feats = torch.load(path)

    # 2. Split: boolean masks selecting train / val rows of the cached features, by image name
    split = data.get_split(a.root, a.split, a.seed)
    val_names = set(split["val"])
    is_val = torch.tensor([n in val_names for n in feats["names"]])
    z, ys, yb = feats["z"], feats["y_super"], feats["y_sub"]
    print(f"train {int((~is_val).sum())} / val {int(is_val.sum())} images")

    # 3. Train heads on the train rows
    heads, history = train_linear_probe(z[~is_val], ys[~is_val], yb[~is_val], cfg)

    # 4. Evaluate on the val rows
    metrics = evaluate_heads(heads, z[is_val], ys[is_val], yb[is_val])
    metrics["train"] = evaluate_heads(heads, z[~is_val], ys[~is_val], yb[~is_val])  # to spot overfitting
    del metrics["train"]["per_superclass"]

    # 5. Save results + heads
    result = {"run": run_name, "time": datetime.datetime.now().isoformat(timespec="seconds"),
              "config": cfg, "metrics": metrics, "loss_history": history}
    os.makedirs(os.path.join(a.out, "results"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "checkpoints"), exist_ok=True)
    with open(os.path.join(a.out, "results", run_name + ".json"), "w") as f:
        json.dump(result, f, indent=2)
    torch.save(heads.state_dict(), os.path.join(a.out, "checkpoints", run_name + "_heads.pt"))

    m = metrics
    print(f"\n=== {run_name} (val) ===")
    print(f"super acc {m['super_overall']}  |  sub acc {m['sub_overall']}  |  CE super {m['ce_super']}  sub {m['ce_sub']}")
    for name, s in m["per_superclass"].items():
        print(f"  {name:8s} n={s['n']:4d}  super {s['super_acc']}  sub {s['sub_acc']}")
    print(f"train: super {m['train']['super_overall']}  sub {m['train']['sub_overall']}")


if __name__ == "__main__":
    main()
