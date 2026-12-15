"""WiSE-FT (Wortsman et al. 2022): average the weights of the LP model and the fine-tuned model. Eval only.

    theta_alpha = (1 - alpha) * theta_LP + alpha * theta_FT          (every weight, heads included)

theta_LP = pretrained backbone + LP heads (the starting point that preserves pretrained, general features);
theta_FT = the fine-tuned model (better on the training classes). alpha = 0 is LP, alpha = 1 is FT.
Weight averaging works here because LP-FT/FT start from the same pretrained weights and stay in one low-loss
basin, so points on the straight line between them are also good models -- often more robust than either end.

    python wise_ft.py --backbone dinov2 --ft_strategy lpft --split novelty --root data --out <dir>
        [--alphas 0 0.1 ... 1] [--save_alphas 0.5]

Needs <out>/checkpoints/<bb>_lp_<split>_s<seed>_heads.pt and <bb>_<ft_strategy>_<split>_s<seed>_model.pt
(i.e. run.py --strategy lp and --strategy <ft_strategy> first). Each alpha is evaluated exactly like run.py and
writes results/<bb>_wise-<ft_strategy>-a<alpha>_<split>_s<seed>.json. Alphas in --save_alphas also get test features
extracted (for make_submission.py).
"""
import argparse
import os

import torch

import data
from extract_features import build_datasets, compute_z, extract_with, feature_path
from model import DualHeadModel, Heads, load_backbone


def interpolate(state_lp: dict, state_ft: dict, alpha: float) -> dict:
    """Elementwise (1 - alpha) * lp + alpha * ft for every floating-point tensor. Non-float entries (integer
    counters some modules keep) can't be averaged meaningfully, so they're taken from the FT model."""
    if state_lp.keys() != state_ft.keys():
        raise ValueError(f"state dicts differ: {sorted(set(state_lp) ^ set(state_ft))[:5]}")
    out = {}
    for k, lp in state_lp.items():
        ft = state_ft[k]
        if lp.shape != ft.shape:
            raise ValueError(f"shape mismatch for {k}: {tuple(lp.shape)} vs {tuple(ft.shape)}")
        out[k] = torch.lerp(lp.float(), ft.float(), alpha).to(ft.dtype) if ft.is_floating_point() else ft.clone()
    return out


def main(argv=None):
    from run import evaluate_and_save   # local import: run.py imports this repo's modules too

    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--ft_strategy", default="lpft", choices=["ft", "lpft"])
    ap.add_argument("--split", default="novelty")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=".")
    ap.add_argument("--alphas", type=float, nargs="+", default=[round(0.1 * i, 1) for i in range(11)])
    ap.add_argument("--save_alphas", type=float, nargs="*", default=[])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only first N images")
    ap.add_argument("--w_seen_super", type=float, default=0.5)
    ap.add_argument("--w_seen_sub", type=float, default=0.5)
    ap.add_argument("--no_consistent", action="store_true")
    a = ap.parse_args(argv)
    cfg = vars(a)

    lim = f"_limit{a.limit}" if a.limit else ""
    ck = os.path.join(a.out, "checkpoints")
    lp_heads = torch.load(os.path.join(ck, f"{a.backbone}_lp_{a.split}_s{a.seed}{lim}_heads.pt"), weights_only=True)
    ft_state = torch.load(os.path.join(ck, f"{a.backbone}_{a.ft_strategy}_{a.split}_s{a.seed}{lim}_model.pt"),
                          weights_only=True, map_location="cpu")

    backbone, spec = load_backbone(a.backbone)
    model = DualHeadModel(backbone, Heads())
    lp_state = {**{"backbone." + k: v for k, v in backbone.state_dict().items()},
                **{"heads." + k: v for k, v in lp_heads.items()}}
    split = data.get_split(a.root, a.split, a.seed)
    train_ds = build_datasets(a.root, spec, a.limit)["train"]

    for alpha in a.alphas:
        model.load_state_dict(interpolate(lp_state, ft_state, alpha))
        model.to(a.device).eval()
        run_name = f"{a.backbone}_wise-{a.ft_strategy}-a{alpha:g}_{a.split}_s{a.seed}{lim}"
        print(f"\n##### alpha = {alpha:g} #####")
        if alpha in a.save_alphas:   # also extract test features so this alpha can be submitted
            extract_with(model.backbone, spec, run_name, a.root, a.out, a.device, limit=a.limit)
            feats = torch.load(feature_path(a.out, run_name, "train", a.limit), weights_only=False)
            features_name = run_name
        else:
            feats = compute_z(model.backbone, train_ds, a.device, tag=f"alpha={alpha:g}")
            features_name = None
        cfg_a = {**cfg, "alpha": alpha}
        evaluate_and_save(cfg_a, run_name, model.heads.cpu(), feats, split, history=None, features_name=features_name)
        model.heads.to(a.device)


if __name__ == "__main__":
    main()
