"""Write the leaderboard CSV for a finished run.

Format (from the leaderboard site): columns image,superclass_index,subclass_index, one row per test image
(11,180 images: 0.jpg ... 11179.jpg). Hard labels only; novel = superclass 3 / subclass 87.
Max 10 graded submissions per team; always use the same team name. This script only WRITES the file.

    python make_submission.py --run dinov2_lp_novelty_s0 --out <dir> [--score energy] [--root data]

Uses <out>/checkpoints/<run>_heads.pt + <run>_posthoc.pt (written by run.py / wise_ft.py) and the run's test
features. The post-hoc parameters (T, tau, t) were fit on that run's validation split; --score picks which
novelty score to use (default: the one run.py found best on val).
Also writes <run>_<score>_probs.pt with the full probability vectors, for local analysis.
"""
import argparse
import os

import pandas as pd
import torch

import data
from evaluate import PostHoc
from extract_features import feature_path
from model import Heads

EXPECTED_ROWS = 11180


def build_posthoc(state):
    ph = PostHoc(state["score"], consistent=state["consistent"])
    ph.params = state["params"]
    return ph


def predict_test(run, out, score=None):
    ck = os.path.join(out, "checkpoints")
    heads = Heads()
    heads.load_state_dict(torch.load(os.path.join(ck, f"{run}_heads.pt"), weights_only=True))
    heads.eval()
    post = torch.load(os.path.join(ck, f"{run}_posthoc.pt"), weights_only=False)
    if post["features"] is None:
        raise SystemExit(f"{run} has no saved test features (wise_ft.py: rerun with --save_alphas <alpha>)")
    score = score or post["best"]
    test = torch.load(feature_path(out, post["features"], "test", post.get("limit")), weights_only=False)
    with torch.no_grad():
        sup_l, sub_l = heads(test["z"])
        z_std = (test["z"] - heads.mu) / heads.sigma
    sp, bp, ps, pb = build_posthoc(post["states"][score]).predict(sup_l, sub_l, z_std, post["ctx"])
    return test["names"], sp, bp, ps, pb, score


def to_frame(names, super_pred, sub_pred):
    df = pd.DataFrame({"image": names, "superclass_index": super_pred.tolist(), "subclass_index": sub_pred.tolist()})
    # sanity checks: the leaderboard silently mis-scores a malformed file
    assert list(df.columns) == ["image", "superclass_index", "subclass_index"]
    assert df["superclass_index"].between(0, data.NOVEL_SUPER).all()
    assert df["subclass_index"].between(0, data.NOVEL_SUB).all()
    assert ((df["superclass_index"] != data.NOVEL_SUPER) | (df["subclass_index"] == data.NOVEL_SUB)).all(), \
        "novel superclass must imply novel subclass"
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--score", default=None, choices=[None, "msp", "energy", "centroid"])
    ap.add_argument("--root", default="data", help="only used to check the image list")
    a = ap.parse_args(argv)

    names, sp, bp, ps, pb, score = predict_test(a.run, a.out, a.score)
    df = to_frame(names, sp, bp)
    test_dir = os.path.join(a.root, "test_images")
    if os.path.isdir(test_dir):
        assert names == data.list_test_images(a.root)[: len(names)], "test feature rows don't match test_images/ order"
    if len(df) != EXPECTED_ROWS:
        print(f"WARNING: {len(df)} rows, expected {EXPECTED_ROWS} (smoke-test features?)")

    os.makedirs(os.path.join(a.out, "submissions"), exist_ok=True)
    path = os.path.join(a.out, "submissions", f"{a.run}_{score}.csv")
    df.to_csv(path, index=False)
    torch.save({"names": names, "p_super": ps, "p_sub": pb}, path.replace(".csv", "_probs.pt"))
    n = len(df)
    print(f"Wrote {path}  ({n} rows, score={score})")
    print(f"  predicted novel superclass: {100 * (sp == data.NOVEL_SUPER).float().mean():.1f}%   "
          f"novel subclass: {100 * (bp == data.NOVEL_SUB).float().mean():.1f}%")
    print("  superclass counts:", df["superclass_index"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
