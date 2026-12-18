"""Self-training (pseudo-labeling) on top of consensus cluster voting (cluster_vote.py).

1. Consensus cluster voting gives every unlabeled image a superclass and subclass decision from 9 clusterings
   (k in {1000,1400,1800} x 3 seeds on test; scaled down on validation), plus how many of the 9 runs agree.
2. Unanimous decisions are treated as pseudo-labels: confidently-novel clusters become real examples of a 4th
   superclass 'novel'; confident new breeds become examples of a subclass 'new breed' (index 87).
3. Two softmax-regression classifiers are trained on [DINOv2, CLIP-L] features of training images + pseudo-labeled
   unlabeled images: superclass (bird / dog / reptile / novel) and subclass (87 known + new breed).
4. Only the NON-unanimous images are re-predicted by these classifiers (hierarchy enforced: novel superclass ->
   new-breed subclass; a known subclass must belong to the predicted superclass).

No test labels are used. The consensus runs are cached in features/cluster_runs_<mode>.pt.

    python self_train.py --mode val       # novelty split: compare consensus vs consensus + self-training
    python self_train.py --mode test      # writes submissions/dinov2_lpft_novelty_s0_v11_selftrain.csv
"""
import argparse
import os

import torch
import torch.nn.functional as F

import data
from cluster_vote import cluster_decide, features, gate_novel, head_predictions, report
from evaluate import NOVEL_SUB, NOVEL_SUPER
from make_submission import EXPECTED_ROWS, to_frame
from run import split_masks

SUB_TO_SUPER = None


def cached_runs(path, X_lab, ys, yb, X_unl, gate, sup, sub, rej, ks, seeds):
    if os.path.exists(path):
        d = torch.load(path, weights_only=False)
        if d["ks"] == ks and d["seeds"] == seeds and d["n_unl"] == len(X_unl):
            return d["SP"], d["BP"]
    runs = [cluster_decide(X_lab, ys, yb, X_unl, gate, sup, sub, rej, k, sd, 0.6, 2, 0.15)[:2] for k in ks for sd in seeds]
    SP, BP = torch.stack([r[0] for r in runs], 1), torch.stack([r[1] for r in runs], 1)
    torch.save({"SP": SP, "BP": BP, "ks": ks, "seeds": seeds, "n_unl": len(X_unl)}, path)
    return SP, BP


def consensus_with_agreement(SP, BP):
    sp = torch.mode(SP, 1).values
    agree_sup = (SP == sp.unsqueeze(1)).float().mean(1)
    BPm = torch.where(SP == sp.unsqueeze(1), BP, torch.full_like(BP, -1))
    bp = torch.empty_like(sp)
    agree_sub = torch.empty(len(sp))
    for i in range(len(sp)):
        v = BPm[i][BPm[i] >= 0]
        m = torch.mode(v).values
        bp[i], agree_sub[i] = m, (BP[i] == m).float().mean()
    return sp, bp, agree_sup, agree_sub


def train_softmax(X, y, n_classes, epochs=300, lr=0.05, wd=1e-4, seed=0):
    """Multinomial logistic regression on standardized features, class-balanced loss. Returns predict(X) -> probs."""
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Z = (X - mu) / sd
    W = torch.zeros(X.shape[1], n_classes, requires_grad=True)
    b = torch.zeros(n_classes, requires_grad=True)
    counts = torch.bincount(y, minlength=n_classes).float()
    weight = torch.where(counts > 0, counts.sum() / (counts.clamp_min(1) * (counts > 0).sum()), torch.zeros_like(counts))
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(Z @ W + b, y, weight=weight).backward()
        opt.step()
    return lambda Xq: ((Xq - mu) / sd @ W + b).softmax(1).detach()


def self_train(X_lab, ys, yb, X_unl, sp, bp, agree_sup, agree_sub, s2s, conf=1.0):
    """Train on labeled + unanimous pseudo-labels; re-predict non-unanimous unlabeled rows."""
    conf_sup, conf_sub = agree_sup >= conf, (agree_sup >= conf) & (agree_sub >= conf)
    Xs = torch.cat([X_lab, X_unl[conf_sup]])
    ys_all = torch.cat([ys, sp[conf_sup]])                         # 0..3 (3 = novel)
    sup_clf = train_softmax(Xs, ys_all, 4)
    keep_sub = conf_sub & (sp != NOVEL_SUPER)                      # subclass model: known-superclass images only
    Xb = torch.cat([X_lab, X_unl[keep_sub]])
    yb_all = torch.cat([yb, bp[keep_sub]])                         # 0..86 known, 87 = new breed
    sub_clf = train_softmax(Xb, yb_all, 88)

    sp2, bp2 = sp.clone(), bp.clone()
    redo_sup = ~conf_sup
    if redo_sup.any():
        sp2[redo_sup] = sup_clf(X_unl[redo_sup]).argmax(1)
    redo_sub = ~conf_sub | redo_sup
    if redo_sub.any():
        p = sub_clf(X_unl[redo_sub])
        sup_r = sp2[redo_sub]
        allowed = torch.cat([s2s.unsqueeze(0) == sup_r.unsqueeze(1), torch.ones(len(sup_r), 1, dtype=torch.bool)], 1)
        bp2[redo_sub] = p.masked_fill(~allowed, -1).argmax(1)
    bp2[sp2 == NOVEL_SUPER] = NOVEL_SUB
    return sp2, bp2, {"unanimous_super": int(conf_sup.sum()), "unanimous_sub": int(conf_sub.sum()),
                      "redo_super": int(redo_sup.sum()), "redo_sub": int(redo_sub.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--root", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--conf", type=float, default=1.0, help="fraction of the 9 runs that must agree to be a pseudo-label")
    ap.add_argument("--referee", action="store_true", help="apply the BEiT+CLIP superclass label referee (test only)")
    ap.add_argument("--tag", default="v11_selftrain")
    a = ap.parse_args()

    X_tr, ftr = features(a.out, "train")
    g_tr = gate_novel(a.out, "train")
    sup_tr, sub_tr, rej_tr = head_predictions(a.out, "lpft", a.seed, "train")
    s2s = torch.tensor(data.load_train_table(a.root).groupby("subclass_index").superclass_index.first().values)

    if a.mode == "val":
        for split_seed in [0, 1]:
            is_val, ys, yb = split_masks(ftr, data.get_split(a.root, "novelty", split_seed))
            L, U = ~is_val, is_val
            SP, BP = cached_runs(os.path.join(a.out, "features", f"cluster_runs_val{split_seed}.pt"), X_tr[L], ys[L],
                                 yb[L], X_tr[U], g_tr[U], sup_tr[U], sub_tr[U], rej_tr[U], [360, 500, 640], [0, 1, 2])
            sp, bp, asup, asub = consensus_with_agreement(SP, BP)
            print(f"--- novelty split seed {split_seed}: {int(U.sum())} unlabeled")
            report("consensus (v10-style)", sp, bp, ys[U], yb[U])
            for conf in [1.0, 8 / 9]:
                sp2, bp2, st = self_train(X_tr[L], ys[L], yb[L], X_tr[U], sp, bp, asup, asub, s2s, conf)
                report(f"+ self-training (conf {conf:.2f}, redo sub {st['redo_sub']})", sp2, bp2, ys[U], yb[U])
        return

    X_te, fte = features(a.out, "test")
    g_te = gate_novel(a.out, "test")
    sup_te, sub_te, rej_te = head_predictions(a.out, "lpft", a.seed, "test")
    SP, BP = cached_runs(os.path.join(a.out, "features", "cluster_runs_test.pt"), X_tr, ftr["y_super"], ftr["y_sub"],
                         X_te, g_te, sup_te, sub_te, rej_te, [1000, 1400, 1800], [0, 1, 2])
    sp, bp, asup, asub = consensus_with_agreement(SP, BP)
    sp2, bp2, st = self_train(X_tr, ftr["y_super"], ftr["y_sub"], X_te, sp, bp, asup, asub, s2s, a.conf)
    if a.referee:
        cons = torch.load(os.path.join(a.out, "features", "final_gate.pt"), weights_only=False)["test_consensus_super"]
        flip = (sp2 != NOVEL_SUPER) & (cons >= 0) & (cons != sp2)
        sp2 = torch.where(flip, cons, sp2)
        bp2 = torch.where(flip, torch.full_like(bp2, NOVEL_SUB), bp2)
        st["referee_overrides"] = int(flip.sum())
    df = to_frame(fte["names"], sp2, bp2)
    assert fte["names"] == data.list_test_images(a.root) and len(df) == EXPECTED_ROWS
    path = os.path.join(a.out, "submissions", f"dinov2_lpft_novelty_s0_{a.tag}.csv")
    df.to_csv(path, index=False)
    print(st)
    print(f"superclass changed by self-training: {int((sp2 != sp).sum())}  subclass changed: {int((bp2 != bp).sum())}")
    print(f"test novel superclass {int((sp2 == NOVEL_SUPER).sum())}   wrote {path}")


if __name__ == "__main__":
    main()
