"""Transductive cluster voting: decide superclass / subclass per CLUSTER of near-identical images, not per image.

The dataset is synthetic: every class was generated from one prompt, so images of a class are near-duplicates in
feature space. We cluster labeled training images and unlabeled target images together and apply, per cluster:

  cluster contains training images (enough of them)  ->  KNOWN class
      superclass = majority training superclass
      subclass   = dominant training subclass if it holds >= --dom of the cluster's training images
                   (no 'new breed' rejection for those images), else the per-image head prediction
  cluster has no training images  ->  new breed or novel animal: the members VOTE with the per-image gate
      mean gate 'novel' vote > 0.5  ->  whole cluster novel superclass (and novel subclass)
      otherwise                     ->  whole cluster = new breed (novel subclass) of the majority predicted superclass

Features: [DINOv2 ViT-B/14 (frozen) , CLIP ViT-L/14 image embedding], each L2-normalized.

    python cluster_vote.py --mode val      # simulate on the novelty split (val rows = unlabeled), compare to per-image
    python cluster_vote.py --mode test --k 1400 --min_frac 0.15 --tag v8_cluster_k1400       # v8 (submitted)
    python cluster_vote.py --mode test --k 1000 1400 1800 --seeds 0 1 2 --min_frac 0.15 --tag v9_consensus  # v9
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

import data
from clip_gate import emb_path
from evaluate import NOVEL_SUB, NOVEL_SUPER, PostHoc
from imagenet_gate import class_to_super, gate_path
from make_submission import EXPECTED_ROWS, to_frame
from model import Heads
from run import split_masks


def features(out, which):
    d = torch.load(os.path.join(out, "features", f"dinov2_{which}.pt"), weights_only=False)
    c = torch.load(emb_path(out, which), weights_only=False)["emb"]
    return torch.cat([F.normalize(d["z"], dim=1), F.normalize(c, dim=1)], 1) / np.sqrt(2), d


def head_predictions(out, strategy, seed, which):
    """Per-image baseline from a run: superclass argmax, subclass (hierarchy-consistent) argmax, and the run's
    energy-based subclass rejection. Returns super_pred, sub_pred (no rejection), sub_reject mask."""
    run = f"dinov2_{strategy}_novelty_s{seed}"
    sd = torch.load(os.path.join(out, "checkpoints", run + "_heads.pt"), weights_only=True)
    heads = Heads(sd["mu"].shape[0])
    heads.load_state_dict(sd)
    heads.eval()
    post = torch.load(os.path.join(out, "checkpoints", run + "_posthoc.pt"), weights_only=False)
    st = post["states"]["energy"]
    ph = PostHoc("energy", consistent=True)
    ph.params = st["params"]
    fname = "dinov2" if strategy == "lp" else run
    z = torch.load(os.path.join(out, "features", f"{fname}_{which}.pt"), weights_only=False)["z"]
    with torch.no_grad():
        sup_l, sub_l = heads(z)
    z_std = (z - heads.mu) / heads.sigma
    sup = sup_l.argmax(1)
    sub = ph._sub_logits(sub_l, sup, post["ctx"]).argmax(1)
    s_sub = ph._scores("sub", sub_l, z_std, post["ctx"])
    return sup, sub, s_sub < st["params"]["sub"]["tau"]


def gate_novel(out, which, soft=False, gate="vitb"):
    """Per-image superclass 'novel' vote from the ImageNet-label gate(s). Hard: mass on bird/dog/reptile < 0.5.
    Soft: 1 - mass, so a cluster's mean is the average probability of 'something else'.
    gate='vitb' (v4-v10): supervised ViT-B only. gate='vitb_or_beit' (v12): novel if ViT-B OR BEiT-v2-L puts < 0.5
    on bird/dog/reptile. Chosen with the synthetic shift set (synth_variants.py): BEiT recognises fish that ViT-B
    maps to bird/reptile classes."""
    c2s = class_to_super()
    m = lambda tag: torch.load(gate_path(out, which, tag), weights_only=False)["logits"].float().softmax(1)[:, c2s >= 0].sum(1)
    mv = m("supervised")
    if gate == "vitb_or_beit":
        mv = torch.minimum(mv, m("beitv2_l"))
    return (1 - mv) if soft else (mv < 0.5)


def nn_superclass(X_lab, ys_lab, X_unl, k=10):
    """Majority superclass of the k most similar labeled images (cosine), for every unlabeled row."""
    out = []
    for i in range(0, len(X_unl), 2048):
        idx = (F.normalize(X_unl[i:i + 2048], dim=1) @ F.normalize(X_lab, dim=1).T).topk(k, dim=1).indices
        out.append(torch.mode(ys_lab[idx], dim=1).values)
    return torch.cat(out)


def cluster_decide(X_lab, ys_lab, yb_lab, X_unl, gate_unl, sup_unl, sub_unl, subrej_unl, k, seed, dom, min_train,
                   min_frac=0.0, vote_sup=None):
    """Cluster labeled + unlabeled rows together; return (super_pred, sub_pred, info) for the unlabeled rows."""
    X = torch.cat([X_lab, X_unl]).numpy()
    km = KMeans(n_clusters=k, n_init=2, random_state=seed).fit(X)
    lab_c, unl_c = km.labels_[: len(X_lab)], km.labels_[len(X_lab):]
    sp, bp = torch.empty(len(X_unl), dtype=torch.long), torch.empty(len(X_unl), dtype=torch.long)
    stats = {"known_clusters": 0, "vote_clusters": 0, "vote_novel_clusters": 0}
    for c in np.unique(unl_c):
        u = torch.from_numpy(unl_c == c)
        l = torch.from_numpy(lab_c == c)
        if int(l.sum()) >= min_train and int(l.sum()) >= min_frac * int((l | False).sum() + u.sum()):  # known class
            stats["known_clusters"] += 1
            sup_c = int(torch.mode(ys_lab[l]).values)
            subs, counts = torch.unique(yb_lab[l], return_counts=True)
            sp[u] = sup_c
            if counts.max().item() / counts.sum().item() >= dom:
                bp[u] = int(subs[counts.argmax()])
            else:                                            # mixed cluster: per-image subclass, no rejection
                bp[u] = torch.where(sup_unl[u] == sup_c, sub_unl[u], torch.full_like(sub_unl[u], NOVEL_SUB))
        else:                                                # vote
            stats["vote_clusters"] += 1
            if gate_unl[u].float().mean() > 0.5:
                stats["vote_novel_clusters"] += 1
                sp[u], bp[u] = NOVEL_SUPER, NOVEL_SUB
            else:                     # new breed: superclass from the head (default) or the nearest training images
                sp[u] = int(torch.mode((sup_unl if vote_sup is None else vote_sup)[u]).values)
                bp[u] = NOVEL_SUB
    return sp, bp, stats


def consensus(runs):
    """Per-image majority over several clusterings. runs = list of (super_pred, sub_pred). Subclass = most common
    subclass among the runs that agree with the majority superclass."""
    SP = torch.stack([r[0] for r in runs], 1)
    BP = torch.stack([r[1] for r in runs], 1)
    sp = torch.mode(SP, dim=1).values
    bp = torch.mode(torch.where(SP == sp.unsqueeze(1), BP, torch.full_like(BP, -1)), dim=1).values
    # mode may pick -1 when fewer than half agree on a subclass; fall back to the most common valid value
    bad = bp < 0
    if bad.any():
        for i in torch.nonzero(bad).flatten().tolist():
            v = BP[i][SP[i] == sp[i]]
            bp[i] = torch.mode(v).values
    return sp, bp


def run_variant(X_lab, ys_lab, yb_lab, X_unl, gate_unl, sup_unl, sub_unl, rej_unl, ks, seeds, dom, mt, mf, vote_sup):
    runs = [cluster_decide(X_lab, ys_lab, yb_lab, X_unl, gate_unl, sup_unl, sub_unl, rej_unl, k, sd, dom, mt, mf,
                           vote_sup)[:2] for k in ks for sd in seeds]
    return runs[0] if len(runs) == 1 else consensus(runs)


def per_image(gate_unl, sup_unl, sub_unl, subrej_unl):
    sp = torch.where(gate_unl, torch.full_like(sup_unl, NOVEL_SUPER), sup_unl)
    bp = torch.where(gate_unl | subrej_unl, torch.full_like(sub_unl, NOVEL_SUB), sub_unl)
    return sp, bp


def report(name, sp, bp, ys, yb):
    seen = yb != NOVEL_SUB
    r = {"super": 100 * (sp == ys).float().mean().item(),
         "sub_seen": 100 * (bp[seen] == yb[seen]).float().mean().item(),
         "sub_new": 100 * (bp[~seen] == NOVEL_SUB).float().mean().item()}
    print(f"  {name:34s} super {r['super']:6.2f}   sub seen {r['sub_seen']:6.2f}   sub new-breed {r['sub_new']:6.2f}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val", "test"], required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--root", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strategy", default="lpft")
    ap.add_argument("--k", type=int, nargs="+", default=[300, 500, 800])
    ap.add_argument("--dom", type=float, default=0.6)
    ap.add_argument("--min_train", type=int, nargs="+", default=[2])
    ap.add_argument("--min_frac", type=float, nargs="+", default=[0.0],
                    help="cluster is 'known' only if training images are at least this fraction of its members")
    ap.add_argument("--tag", default="v8_cluster")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], help="k-means seeds; several k x seeds -> consensus")
    ap.add_argument("--referee", action="store_true",
                    help="BEiT-L + CLIP-L superclass consensus overrides the label of kept images (final_gate.py)")
    ap.add_argument("--gate", default="vitb", choices=["vitb", "vitb_or_beit"], help="per-image novel vote for clusters")
    ap.add_argument("--nn_super", action="store_true",
                    help="new-breed clusters take the superclass of their 10 nearest training images")
    a = ap.parse_args()

    X_tr, ftr = features(a.out, "train")
    g_tr = gate_novel(a.out, "train")
    sup_tr, sub_tr, rej_tr = head_predictions(a.out, a.strategy, a.seed, "train")

    if a.mode == "val":
        is_val, ys, yb = split_masks(ftr, data.get_split(a.root, "novelty", a.seed))
        lab, unl = ~is_val, is_val
        print(f"novelty split: {int(lab.sum())} labeled, {int(unl.sum())} unlabeled "
              f"({int((yb[unl] == NOVEL_SUB).sum())} new-breed images)")
        report("per-image (current method)", *per_image(g_tr[unl], sup_tr[unl], sub_tr[unl], rej_tr[unl]), ys[unl], yb[unl])
        for k in a.k:
            for mt in a.min_train:
                for mf in a.min_frac:
                    sp, bp, st = cluster_decide(X_tr[lab], ys[lab], yb[lab], X_tr[unl], g_tr[unl], sup_tr[unl],
                                                sub_tr[unl], rej_tr[unl], k, a.seed, a.dom, mt, mf)
                    report(f"k={k} min_train={mt} min_frac={mf}", sp, bp, ys[unl], yb[unl])
        return

    X_te, fte = features(a.out, "test")
    g_te = gate_novel(a.out, "test", gate=a.gate)
    sup_te, sub_te, rej_te = head_predictions(a.out, a.strategy, a.seed, "test")
    vote_sup = nn_superclass(X_tr, ftr["y_super"], X_te) if a.nn_super else None
    sp, bp = run_variant(X_tr, ftr["y_super"], ftr["y_sub"], X_te, g_te, sup_te, sub_te, rej_te, a.k, a.seeds,
                         a.dom, a.min_train[0], a.min_frac[0], vote_sup)
    st = {"k": a.k, "seeds": a.seeds, "nn_super": a.nn_super, "gate": a.gate}
    if a.referee:
        # kept images where BEiT-L and CLIP-L (both pretrained, independent of our training) agree on a different
        # bird/dog/reptile than ours: take their superclass; subclass becomes a new breed of it
        cons = torch.load(os.path.join(a.out, "features", "final_gate.pt"), weights_only=False)["test_consensus_super"]
        flip = (sp != NOVEL_SUPER) & (cons >= 0) & (cons != sp)
        sp = torch.where(flip, cons, sp)
        bp = torch.where(flip, torch.full_like(bp, NOVEL_SUB), bp)
        st["referee_overrides"] = int(flip.sum())
    df = to_frame(fte["names"], sp, bp)
    assert fte["names"] == data.list_test_images(a.root) and len(df) == EXPECTED_ROWS
    path = os.path.join(a.out, "submissions", f"dinov2_{a.strategy}_novelty_s{a.seed}_{a.tag}.csv")
    df.to_csv(path, index=False)
    v4 = g_te
    print(f"settings: {st}")
    print(f"test novel superclass {int((sp == NOVEL_SUPER).sum())} (v4 {int(v4.sum())}; leaderboard implies ~3132-3146)  "
          f"changes vs v4 gate: +{int(((sp == NOVEL_SUPER) & ~v4).sum())} / -{int(((sp != NOVEL_SUPER) & v4).sum())}")
    print(f"novel subclass {100 * (bp == NOVEL_SUB).float().mean():.1f}%   wrote {path}")


if __name__ == "__main__":
    main()
