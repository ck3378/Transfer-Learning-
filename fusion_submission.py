"""Leaderboard CSV: ImageNet superclass gate (as in submission #24) + a chosen subclass rule, with the option to
train the final heads on ALL training data.

Why --heads all matters
-----------------------
Every earlier submission loaded the heads of `<bb>_lp_novelty_s0`, which were trained on the novelty split. That
split holds out 12 of the 87 subclasses (to simulate novel breeds for tuning), so the submitted heads never saw those
12 real, seen subclasses and can never predict them on test (checked: 0 test predictions). About 14% of seen-subclass
test images fall in those classes, which matches the leaderboard: 87.6% (val seen with rejection) x 0.86 = 75.4%
vs 75.47% observed.

Standard practice fixes it: use the validation split only to CHOOSE things (score, threshold tau, temperature,
fusion weights), then refit the model on all labeled data. Here:
  1. Calibrate on the novelty split (seed --seed): train heads on its train part, score its val part, fit T and
     tau (and for fusion: two cross-fit logistic regressions, tau picked on their out-of-fold scores).
  2. Final heads: --heads all retrains them on all 6,288 images (all 87 subclasses); the kNN / Mahalanobis /
     centroid banks also use all training images. --heads novelty keeps the old behaviour (for comparison).
  3. Test: superclass = novel iff the ImageNet gate's bird/dog/reptile mass < 0.5 (Charvi's v4 rule); otherwise
     superclass = argmax, subclass = argmax among that superclass's children, rejected as novel if score < tau.

Caveat: tau is fit on scores from the calibration heads and applied to scores from the final heads. Same recipe,
~10% more data, so the score scale should barely move; the printed test novel-rates are the sanity check (they
should stay near the ~79% novel-subclass rate the leaderboard implies).

    python fusion_submission.py --heads all --sub_rule fusion   --out . --root data
    python fusion_submission.py --heads all --sub_rule energy   --out . --root data
Writes submissions/<name>.csv and results/<name>.json.
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

import data
from evaluate import NOVEL_SUB, NOVEL_SUPER, choose_tau, class_centroids, fit_temperature, novelty_score
from imagenet_gate import gate_path, gate_scores
from make_submission import EXPECTED_ROWS, to_frame
from run import split_masks
from imagenet_gate import class_to_super
from subclass_novelty import (LP_CFG, TRANSFER_SCORES, gate_sub_score, knn_class_score, knn_global_score,
                              mahalanobis_score, subclass_to_imagenet)
from train import train_linear_probe


class Scorer:
    """Heads + the training-image bank they were trained on. Computes the consistent subclass prediction and all
    transfer-only scores for a batch of features."""

    def __init__(self, z_tr, ys_tr, yb_tr, seed, root, a):
        torch.manual_seed(seed)
        self.heads, _ = train_linear_probe(z_tr, ys_tr, yb_tr, {**LP_CFG, "seed": seed})
        self.heads.eval()
        self.z_tr, self.yb_tr, self.a = z_tr, yb_tr, a
        self.z_tr_std = (z_tr - self.heads.mu) / self.heads.sigma
        self.cents = class_centroids(self.z_tr_std, yb_tr, NOVEL_SUB)
        self.s2s = torch.as_tensor(data.sub_to_super(data.load_train_table(root))[:NOVEL_SUB])
        self.T = 1.0

    @torch.no_grad()
    def __call__(self, z):
        sup_l, sub_l = self.heads(z)
        allowed = self.s2s.unsqueeze(0) == sup_l.argmax(1).unsqueeze(1)
        pred = sub_l.masked_fill(~allowed, -1e9).argmax(1)
        z_std = (z - self.heads.mu) / self.heads.sigma
        S = {"msp": novelty_score("msp", sub_l, self.T),
             "energy": novelty_score("energy", sub_l, self.T),
             "centroid": novelty_score("centroid", sub_l, z_std=z_std, centroids=self.cents),
             "knn_class": knn_class_score(z, self.z_tr, self.yb_tr, pred, self.a.k_class),
             "knn_global": knn_global_score(z, self.z_tr, self.a.k_global),
             "mahalanobis": mahalanobis_score(z_std, self.z_tr_std, self.yb_tr)}
        return sup_l, sub_l, pred, S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="dinov2")
    ap.add_argument("--heads", choices=["all", "novelty"], default="all")
    ap.add_argument("--sub_rule", choices=["fusion"] + TRANSFER_SCORES, default="fusion")
    ap.add_argument("--seed", type=int, default=0, help="novelty split used for calibration")
    ap.add_argument("--gate_tau", type=float, default=0.5)
    ap.add_argument("--w_seen", type=float, default=0.5,
                    help="threshold objective weight on seen accuracy; 0.29 = seen share among known-superclass test images")
    ap.add_argument("--fusion_gate", action="store_true",
                    help="add the ImageNet subclass-gate score to the fusion (label-vocabulary overlap)")
    ap.add_argument("--k_class", type=int, default=5)
    ap.add_argument("--k_global", type=int, default=10)
    ap.add_argument("--out", default=".")
    ap.add_argument("--root", default="data")
    a = ap.parse_args()

    feats = torch.load(os.path.join(a.out, "features", f"{a.backbone}_train.pt"), weights_only=False)
    test = torch.load(os.path.join(a.out, "features", f"{a.backbone}_test.pt"), weights_only=False)
    g_tr = torch.load(gate_path(a.out, "train"), weights_only=False)
    g_te = torch.load(gate_path(a.out, "test"), weights_only=False)
    assert g_tr["names"] == feats["names"] and g_te["names"] == test["names"] == data.list_test_images(a.root)

    # ---- 1. calibration on the novelty split
    split = data.get_split(a.root, "novelty", a.seed)
    is_val, ys, yb = split_masks(feats, split)
    cal = Scorer(feats["z"][~is_val], ys[~is_val], yb[~is_val], a.seed, a.root, a)
    yb_v = yb[is_val]
    is_novel = yb_v == NOVEL_SUB
    with torch.no_grad():
        _, sub_l_v = cal.heads(feats["z"][is_val])
    cal.T = fit_temperature(sub_l_v[~is_novel], yb_v[~is_novel])
    _, _, pred_v, S_v = cal(feats["z"][is_val])
    correct_v = pred_v == yb_v
    cols = list(TRANSFER_SCORES)
    if a.fusion_gate:   # 'known' ImageNet classes = subclasses the calibration heads trained on (75) / final heads (87)
        sub2in, animal_in = subclass_to_imagenet(a.root), (class_to_super() >= 0).nonzero().squeeze(1)
        trained = torch.tensor(sorted(set(range(NOVEL_SUB)) - set(split["novel_sub"])))
        S_v["in1k_gate"] = gate_sub_score(g_tr["logits"][is_val], sub2in[trained], animal_in)
        cols.append("in1k_gate")
    gate_keep_v = gate_scores(g_tr["logits"][is_val])[0] >= a.gate_tau    # subclass tau is fit on gate-kept images

    if a.sub_rule == "fusion":
        X_v = torch.stack([S_v[k] for k in cols], 1).double().numpy()
        gen = torch.Generator().manual_seed(a.seed)
        fold = (torch.randperm(len(yb_v), generator=gen) % 2 == 0).numpy()
        models, oof = [], np.empty(len(yb_v))
        for f in (fold, ~fold):                    # out-of-fold scores on val -> honest tau
            fit = ~f
            m, s = X_v[fit].mean(0), X_v[fit].std(0) + 1e-9
            clf = LogisticRegression(C=1.0, max_iter=2000).fit((X_v[fit] - m) / s, (~is_novel).numpy()[fit])
            oof[f] = clf.decision_function((X_v[f] - m) / s)
            models.append((clf, m, s))

        def score_fn(S):                           # test score = average of the two fold models
            X = torch.stack([S[k] for k in cols], 1).double().numpy()
            return torch.from_numpy(np.mean([c.decision_function((X - m) / s) for c, m, s in models], 0)).float()
        s_v = torch.from_numpy(oof).float()
    else:
        score_fn = lambda S: S[a.sub_rule]
        s_v = S_v[a.sub_rule]
    tau = choose_tau(s_v[gate_keep_v], is_novel[gate_keep_v], correct_v[gate_keep_v], a.w_seen)
    val_kept = s_v >= tau
    val_seen = 100 * (val_kept & correct_v)[~is_novel].float().mean().item()
    val_unseen = 100 * (~val_kept)[is_novel].float().mean().item()
    print(f"calibration (novelty s{a.seed}, in-sample tau): seen {val_seen:.1f}  unseen {val_unseen:.1f}  tau {tau:.4f}")

    # ---- 2. final heads
    if a.heads == "all":
        final = Scorer(feats["z"], feats["y_super"], feats["y_sub"], a.seed, a.root, a)
    else:
        final = cal
    final.T = cal.T   # same recipe -> reuse the calibration temperature (refitting on training logits would skew it)

    # ---- 3. test predictions
    sup_l, _, pred, S_t = final(test["z"])
    rej_sup = gate_scores(g_te["logits"])[0] < a.gate_tau
    if a.fusion_gate:
        known_test = torch.arange(NOVEL_SUB) if a.heads == "all" else trained
        S_t["in1k_gate"] = gate_sub_score(g_te["logits"], sub2in[known_test], animal_in)
    s_t = score_fn(S_t)
    super_pred = torch.where(rej_sup, torch.full_like(pred, NOVEL_SUPER), sup_l.argmax(1))
    sub_pred = torch.where(rej_sup | (s_t < tau), torch.full_like(pred, NOVEL_SUB), pred)

    df = to_frame(test["names"], super_pred, sub_pred)
    assert len(df) == EXPECTED_ROWS, len(df)
    name = (f"{a.backbone}_gate_{a.sub_rule}{'+gate' if a.fusion_gate else ''}_heads{a.heads}_s{a.seed}"
            + (f"_w{a.w_seen:g}" if a.w_seen != 0.5 else ""))
    for d in ("submissions", "results"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    df.to_csv(os.path.join(a.out, "submissions", name + ".csv"), index=False)
    known = ~rej_sup
    rates = {"novel_super": round(100 * rej_sup.float().mean().item(), 2),
             "novel_sub": round(100 * (sub_pred == NOVEL_SUB).float().mean().item(), 2),
             "novel_sub_within_known_super": round(100 * (sub_pred[known] == NOVEL_SUB).float().mean().item(), 2),
             "distinct_subclasses_predicted": int(sub_pred[sub_pred != NOVEL_SUB].unique().numel())}
    with open(os.path.join(a.out, "results", name + ".json"), "w") as f:
        json.dump({"run": name, "config": vars(a), "tau": tau, "T": final.T,
                   "calibration_in_sample": {"seen": val_seen, "unseen": val_unseen}, "test_pred_rates": rates}, f, indent=2)
    print(f"wrote submissions/{name}.csv  test rates: {rates}")


if __name__ == "__main__":
    main()
