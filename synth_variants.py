"""Try variants of the cluster-voting superclass rule, scored on the synthetic shift set (synth_data.py) AND compared
with v10 on the real test set. The 9 k-means clusterings of training + test + synthetic images are computed once and
cached (features/synth_km_labels.pt); each variant only changes how a cluster is decided.

    python synth_variants.py
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans

import data
from clip_gate import emb_path, known_mass, text_embeddings, vocabulary
from evaluate import NOVEL_SUB, NOVEL_SUPER
from imagenet_gate import class_to_super, gate_path
from run import split_masks
from synth_eval import head_outputs

OUT = "."
c2s = class_to_super()
mass = lambda l: l.float().softmax(1)[:, c2s >= 0].sum(1)
per_super = lambda l: torch.stack([l.float().softmax(1)[:, c2s == s].sum(1) for s in range(3)], 1)


def decide(lab_c, unl_c, ys, yb, gate_score, sup, sub, min_train=2, min_frac=0.15, dom=0.6, vote_thr=0.5):
    """cluster_vote.cluster_decide with precomputed cluster labels; gate_score = per-image P(novel) in [0, 1]."""
    sp, bp = torch.empty(len(unl_c), dtype=torch.long), torch.empty(len(unl_c), dtype=torch.long)
    lab_c, unl_c = torch.from_numpy(lab_c), torch.from_numpy(unl_c)
    for c in torch.unique(unl_c):
        u, l = unl_c == c, lab_c == c
        nl = int(l.sum())
        if nl >= min_train and nl >= min_frac * (nl + int(u.sum())):
            sp[u] = int(torch.mode(ys[l]).values)
            subs, counts = torch.unique(yb[l], return_counts=True)
            bp[u] = int(subs[counts.argmax()]) if counts.max() / counts.sum() >= dom else \
                torch.where(sup[u] == sp[u][0], sub[u], torch.full_like(sub[u], NOVEL_SUB))
        elif gate_score[u].float().mean() > vote_thr:
            sp[u], bp[u] = NOVEL_SUPER, NOVEL_SUB
        else:
            sp[u] = int(torch.mode(sup[u]).values)
            bp[u] = NOVEL_SUB
    return sp, bp


def main():
    S = torch.load("features/synth_all.pt", weights_only=False)
    T = S["table"]
    feats = torch.load("features/dinov2_train.pt", weights_only=False)
    test = torch.load("features/dinov2_test.pt", weights_only=False)
    emb = lambda z, c: torch.cat([F.normalize(z, dim=1), F.normalize(c, dim=1)], 1) / np.sqrt(2)
    X_tr = emb(feats["z"], torch.load(emb_path(OUT, "train"), weights_only=False)["emb"])
    X_te = emb(test["z"], torch.load(emb_path(OUT, "test"), weights_only=False)["emb"])
    X_sy = emb(S["dinov2"], S["clipL14"])
    X_unl = torch.cat([X_te, X_sy])
    n_tr, n_te = len(X_tr), len(X_te)

    cache = "features/synth_km_labels.pt"
    if os.path.exists(cache):
        labels = torch.load(cache, weights_only=False)
    else:
        X = torch.cat([X_tr, X_unl]).numpy()
        labels = {}
        for k in [1000, 1400, 1800]:
            for sd in [0, 1, 2]:
                labels[(k, sd)] = KMeans(n_clusters=k, n_init=2, random_state=sd).fit(X).labels_
                print(f"  k-means k={k} seed={sd}", flush=True)
        torch.save(labels, cache)

    # per-image signals for test + synthetic rows
    gl = lambda tag: torch.cat([torch.load(gate_path(OUT, "test", tag), weights_only=False)["logits"],
                                S[f"gate_{tag}"]])
    m = {t: mass(gl(t)) for t in ["supervised", "beitv2_l", "convnext_l"]}
    known, novel = vocabulary(extra_novel=[])            # ImageNet concepts only: no test-informed vocabulary
    txt, scale = text_embeddings(known + novel)
    clip_emb = torch.cat([torch.load(emb_path(OUT, "test"), weights_only=False)["emb"], S["clipL14"]])
    m_clip, p = known_mass(clip_emb, txt, scale, len(known))
    k_sup = c2s[c2s >= 0]
    clip_sup = torch.stack([p[:, :len(known)][:, k_sup == s].sum(1) for s in range(3)], 1).argmax(1)
    beit_sup = per_super(gl("beitv2_l")).argmax(1)
    referee = torch.where(clip_sup == beit_sup, beit_sup, torch.full_like(beit_sup, -1))
    sup_te, sub_te, _ = head_outputs(OUT, test["z"])
    sup_sy, sub_sy, _ = head_outputs(OUT, S["dinov2"])
    sup, sub = torch.cat([sup_te, sup_sy]), torch.cat([sub_te, sub_sy])

    variants = {
        "v10 (ViT-B gate)": (m["supervised"] < 0.5).float(),
        "mean of 3 gates": 1 - (m["supervised"] + m["beitv2_l"] + m["convnext_l"]) / 3,
        "ViT-B AND BEiT": ((m["supervised"] < 0.5) & (m["beitv2_l"] < 0.5)).float(),
        "ViT-B OR BEiT": ((m["supervised"] < 0.5) | (m["beitv2_l"] < 0.5)).float(),
        "majority of 4 (3 gates+CLIP)": (((m["supervised"] < .5).int() + (m["beitv2_l"] < .5).int()
                                          + (m["convnext_l"] < .5).int() + (m_clip < .5).int()) >= 2).float(),
        "soft ViT-B (1 - mass)": 1 - m["supervised"],
    }
    v10_csv = pd.read_csv("submissions/dinov2_lpft_novelty_s0_v10_consensus_ref.csv").superclass_index.values
    y = torch.tensor(T.superclass_index.values)
    grp = {g: torch.tensor((T.group == g).values) for g in ["novel_super", "new_breed", "seen"]}
    print(f"\n{'variant':30} {'syn missed':>10} {'syn known→novel':>15} {'syn wrong sup':>13} {'syn errors':>10}"
          f" | {'test novel':>10} {'Δ vs v10 csv':>12}")
    results = {}
    for name, g in variants.items():
        runs = [decide(lab[:n_tr], lab[n_tr:], feats["y_super"], feats["y_sub"], g, sup, sub)[0]
                for lab in labels.values()]
        SP = torch.stack(runs, 1)
        sp = torch.mode(SP, 1).values
        flip = (sp != NOVEL_SUPER) & (referee >= 0) & (referee != sp)
        sp = torch.where(flip, referee, sp)
        te, sy = sp[:n_te], sp[n_te:]
        missed = int((sy[grp["novel_super"]] != 3).sum())
        kn = grp["new_breed"] | grp["seen"]
        fa = int((sy[kn] == 3).sum())
        wrong = int(((sy[kn] != 3) & (sy[kn] != y[kn])).sum())
        d = int((te.numpy() != v10_csv).sum())
        results[name] = te
        print(f"{name:30} {missed:10d} {fa:15d} {wrong:13d} {missed + fa + wrong:10d} | {int((te == 3).sum()):10d} {d:12d}")
    torch.save(results, "features/synth_variants_test.pt")


if __name__ == "__main__":
    main()
