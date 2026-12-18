"""Score every superclass rule we submitted on the synthetic shift set (synth_data.py), and check whether the synthetic
set ranks them the way the real leaderboard did. If it does, it is a usable local proxy for the novel superclass.

Groups (synth_data.py): novel_super (should be called novel), new_breed (known superclass, unseen breed: must NOT be
called a new superclass), seen (training subclasses). A test-like score weights them by the test composition
inferred from the leaderboard: 28% novel superclass, 51% new breeds, 21% seen.

Rules re-created per image from the same code paths as the submissions:
  v1 supervised LP + posthoc thresholds     v2 DINOv2 LP + posthoc thresholds     v3 kNN rule
  v4 ViT-B ImageNet gate                    v5 BEiT gate + kNN tie-break           v7 v4 + CLIP rescue/pterosaur
  v8 cluster voting (k=1400)                v9 consensus of 9 clusterings          v10 v9 + BEiT/CLIP referee
Cluster rules cluster training + real test + synthetic images together with the test-time k, so the synthetic images
are decided exactly as test images would be. Per-image heads are the DINOv2 LP heads for every rule (the v7-v10
submissions used LP-FT heads; superclass decisions barely depend on that choice).

    python synth_eval.py
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

import data
from clip_gate import emb_path, known_mass, text_embeddings, vocabulary
from cluster_vote import cluster_decide, consensus
from evaluate import NOVEL_SUB, NOVEL_SUPER
from final_gate import PTERO
from imagenet_gate import class_to_super, gate_path
from knn_super import fit_tau_knn, knn_score
from make_submission import build_posthoc
from model import Heads
from run import split_masks

LEADERBOARD = {"v1": 89.13, "v2": 85.28, "v3": 92.52, "v4": 98.23, "v7": 98.09, "v8": 98.99, "v10": 99.17}
WEIGHTS = {"novel_super": 0.283, "new_breed": 0.510, "seen": 0.207}


def load_heads(out, run):
    ck = os.path.join(out, "checkpoints")
    sd = torch.load(os.path.join(ck, f"{run}_heads.pt"), weights_only=True)
    h = Heads(sd["mu"].shape[0])
    h.load_state_dict(sd)
    h.eval()
    return h, torch.load(os.path.join(ck, f"{run}_posthoc.pt"), weights_only=False)


def posthoc_predict(out, run, z, score=None):
    """Superclass / subclass predictions exactly as make_submission.py would make them for features z."""
    h, post = load_heads(out, run)
    with torch.no_grad():
        sup_l, sub_l = h(z)
    sp, bp, _, _ = build_posthoc(post["states"][score or post["best"]]).predict(sup_l, sub_l, (z - h.mu) / h.sigma,
                                                                                 post["ctx"])
    return sp, bp


def head_outputs(out, z):
    """DINOv2 LP heads: superclass argmax, hierarchy-consistent subclass argmax, energy subclass rejection."""
    h, post = load_heads(out, "dinov2_lp_novelty_s0")
    st = post["states"]["energy"]
    ph = build_posthoc(st)
    with torch.no_grad():
        sup_l, sub_l = h(z)
    sup = sup_l.argmax(1)
    sub = ph._sub_logits(sub_l, sup, post["ctx"]).argmax(1)
    rej = ph._scores("sub", sub_l, (z - h.mu) / h.sigma, post["ctx"]) < st["params"]["sub"]["tau"]
    return sup, sub, rej


def score(pred_sup, table):
    y = torch.tensor(table.superclass_index.values)
    res = {}
    for g in WEIGHTS:
        m = torch.tensor((table.group == g).values)
        res[g] = 100 * (pred_sup[m] == y[m]).float().mean().item()
    res["test_like"] = sum(WEIGHTS[g] * res[g] for g in WEIGHTS)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--root", default="data")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    S = torch.load(os.path.join(a.out, "features", "synth_all.pt"), weights_only=False)
    T = S["table"]
    c2s = class_to_super()
    mass = lambda logits: logits.float().softmax(1)[:, c2s >= 0].sum(1)
    per_super = lambda logits: torch.stack([logits.float().softmax(1)[:, c2s == s].sum(1) for s in range(3)], 1)

    feats = torch.load(os.path.join(a.out, "features", "dinov2_train.pt"), weights_only=False)
    test = torch.load(os.path.join(a.out, "features", "dinov2_test.pt"), weights_only=False)
    is_val, _, _ = split_masks(feats, data.get_split(a.root, "novelty", a.seed))
    tau_knn, _ = fit_tau_knn(feats, a.root, a.seed, a.k)
    knn = knn_score(S["dinov2"], feats["z"][~is_val], a.k)
    sup_h, sub_h, rej_h = head_outputs(a.out, S["dinov2"])

    m_vitb, m_beit = mass(S["gate_supervised"]), mass(S["gate_beitv2_l"])
    v4 = m_vitb < 0.5
    preds = {}
    preds["v1"] = posthoc_predict(a.out, "supervised_lp_novelty_s0", S["supervised"], "centroid")[0]
    preds["v2"] = posthoc_predict(a.out, "dinov2_lp_novelty_s0", S["dinov2"], "energy")[0]
    known_sup = lambda novel: torch.where(novel, torch.full_like(sup_h, NOVEL_SUPER), sup_h)
    preds["v3"] = known_sup(knn < tau_knn)
    preds["v4"] = known_sup(v4)
    band = (m_beit > 0.3) & (m_beit < 0.7)
    preds["v5"] = known_sup(torch.where(band, knn < tau_knn, m_beit < 0.5))

    # v7: CLIP rescue + pterosaur override + BEiT/CLIP superclass consensus for kept images
    known, novel = vocabulary()
    concepts = known + novel
    txt, scale = text_embeddings(concepts)
    m_clip, p = known_mass(S["clipL14"], txt, scale, len(known))
    ptero = torch.isin(p.argmax(1), torch.tensor([concepts.index(c) for c in PTERO]))
    rescue = v4 & (m_clip >= 0.5) & ((m_beit >= 0.5) | (knn >= tau_knn))
    k_sup = c2s[c2s >= 0]
    clip_sup = torch.stack([p[:, :len(known)][:, k_sup == s].sum(1) for s in range(3)], 1).argmax(1)
    beit_sup = per_super(S["gate_beitv2_l"]).argmax(1)
    referee = torch.where(clip_sup == beit_sup, beit_sup, torch.full_like(beit_sup, -1))
    v7_novel = (v4 & ~rescue) | ptero
    v7 = torch.where((referee >= 0) & ~v7_novel, referee, known_sup(v7_novel))
    preds["v7"] = v7

    # v8-v10: cluster training + real test + synthetic images together, test-time k
    emb = lambda z, c: torch.cat([F.normalize(z, dim=1), F.normalize(c, dim=1)], 1) / np.sqrt(2)
    X_tr = emb(feats["z"], torch.load(emb_path(a.out, "train"), weights_only=False)["emb"])
    X_te = emb(test["z"], torch.load(emb_path(a.out, "test"), weights_only=False)["emb"])
    X_sy = emb(S["dinov2"], S["clipL14"])
    g_te = mass(torch.load(gate_path(a.out, "test", "supervised"), weights_only=False)["logits"]) < 0.5
    sup_te, sub_te, rej_te = head_outputs(a.out, test["z"])
    X_unl = torch.cat([X_te, X_sy])
    gate, sup, sub, rej = (torch.cat([g_te, v4]), torch.cat([sup_te, sup_h]), torch.cat([sub_te, sub_h]),
                           torch.cat([rej_te, rej_h]))
    n_te = len(X_te)
    cache = os.path.join(a.out, "features", "synth_cluster_runs.pt")
    if os.path.exists(cache):
        runs = torch.load(cache, weights_only=False)
    else:
        runs = {}
        for k in [1000, 1400, 1800]:
            for sd in [0, 1, 2]:
                sp_, bp_, _ = cluster_decide(X_tr, feats["y_super"], feats["y_sub"], X_unl, gate, sup, sub, rej, k, sd,
                                             0.6, 2, 0.15)
                runs[(k, sd)] = (sp_, bp_)
                print(f"  clustering k={k} seed={sd} done", flush=True)
        torch.save(runs, cache)
    preds["v8"] = runs[(1400, 0)][0][n_te:]
    sp9, _ = consensus(list(runs.values()))
    preds["v9"] = sp9[n_te:]
    v10 = preds["v9"].clone()
    flip = (v10 != NOVEL_SUPER) & (referee >= 0) & (referee != v10)
    preds["v10"] = torch.where(flip, referee, v10)

    print(f"\nsynthetic set: {T.group.value_counts().to_dict()}")
    print(f"{'rule':5} {'novel caught':>13} {'new breed ok':>13} {'seen ok':>8} {'test-like':>10} {'leaderboard':>12}")
    rows = {}
    for name, pr in preds.items():
        r = score(pr, T)
        rows[name] = r
        lb = LEADERBOARD.get(name)
        print(f"{name:5} {r['novel_super']:13.2f} {r['new_breed']:13.2f} {r['seen']:8.2f} {r['test_like']:10.2f} "
              f"{'' if lb is None else f'{lb:12.2f}'}")
    sub = [v for v in LEADERBOARD]
    rho, pv = spearmanr([rows[v]["test_like"] for v in sub], [LEADERBOARD[v] for v in sub])
    print(f"\nSpearman rank correlation, synthetic test-like vs leaderboard ({len(sub)} submissions): {rho:.3f} (p={pv:.3f})")
    torch.save({"preds": preds, "scores": rows, "spearman": rho}, os.path.join(a.out, "features", "synth_eval.pt"))


if __name__ == "__main__":
    main()
