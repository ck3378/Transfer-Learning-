"""Open-vocabulary cluster voting, v2: several per-image voters, decisions per cluster, consensus over clusterings.

Voters (all label-free on test):
  novel vs known : zero-shot probability on non-bird/dog/reptile ANIMAL classes of ImageNet-1k (several prompt sets,
                   CLIP ViT-H/14 DFN-5B) and 1 - mass of the supervised ViT-B ImageNet head on bird/dog/reptile classes.
  which superclass: superclass of the 10 nearest TRAINING images (DFN and DINOv2 spaces), zero-shot superclass mass,
                   ImageNet-head superclass mass.
Cluster rule (k-means on [DFN, DINOv2] embeddings of train + test):
  mean novel vote > 0.5                      -> novel superclass, novel subclass
  else superclass = training majority if the cluster holds enough training images, otherwise the voters' argmax
  subclass: see sub_rule()

    python lb/pipeline2.py val
    python lb/pipeline2.py test --name v12
"""
import argparse, time
from sklearn.cluster import KMeans
from common import *
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data
from run import split_masks

PROMPTS = ["gen_hyp+nat_syn", "nat_syn", "photo_hyp"]
NA = 398                                   # ImageNet-1k classes 0..397 are animals


def zs_probs(E, T, mode):
    txt = F.normalize(sum(T[m] for m in mode.split("+")), dim=1)[:NA]
    return (100 * E @ txt.T).softmax(1)


def knn_super(X_bank, y_bank, X, k=10, exclude_self=False):
    out = []
    for i in range(0, len(X), 2048):
        s = X[i:i + 2048] @ X_bank.T
        if exclude_self:
            s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -1
        out.append(F.one_hot(y_bank[s.topk(k, 1).indices], 3).float().mean(1))
    return torch.cat(out)


class Evidence:
    """Per-image voters for a set of 'unlabeled' rows given a labeled bank."""

    def __init__(self, tags=("dfnH",)):
        self.ys, self.yb, self.ntr, self.nte = labels()
        self.tags = list(tags)
        self.T = load(f"txt_{self.tags[0]}.pt")
        self.sup = self.T["sup"]
        self.Es = [{w: emb(t, w) for w in ["train", "test"]} for t in self.tags]
        self.E = self.Es[0]
        self.D = {w: F.normalize(load(f"dinov2_{w}.pt")["z"].float(), dim=1) for w in ["train", "test"]}
        self.G = {w: load(f"logits_in1kB_{w}.pt")["x"].softmax(1) for w in ["train", "test"]}
        self.P = {w: [] for w in ["train", "test"]}
        for t, E in zip(self.tags, self.Es):
            T = load(f"txt_{t}.pt")
            for w in ["train", "test"]:
                self.P[w] += [zs_probs(E[w], T, m) for m in PROMPTS]
        self.s2i = sub_to_in1k()

    def X(self, which, n_clip=None):
        parts = [E[which] for E in self.Es[:n_clip]] + [self.D[which]]
        return torch.cat(parts, 1) / np.sqrt(len(parts))

    def voters(self, which, rows, bank_rows):
        """novel votes (n, m) in [0,1]; superclass votes (n, m, 3)."""
        sa = self.sup[:NA]
        nov, sup3 = [], []
        for P in self.P[which]:
            P = P[rows]
            nov.append(P[:, sa == 3].sum(1))
            m = torch.stack([P[:, sa == i].sum(1) for i in range(3)], 1)
            sup3.append(m / m.sum(1, keepdim=True).clamp_min(1e-9))
        G = self.G[which][rows]
        gm = torch.stack([G[:, self.sup == i].sum(1) for i in range(3)], 1)
        nov.append(1 - gm.sum(1))
        sup3.append(gm / gm.sum(1, keepdim=True).clamp_min(1e-9))
        for S in self.Es + [self.D]:
            sup3.append(knn_super(S["train"][bank_rows], self.ys[bank_rows], S[which][rows]))
        zs_cls = torch.stack([P[rows] for P in self.P[which]]).mean(0)          # (n, 398) mean zero-shot class probs
        return torch.stack(nov, 1), torch.stack(sup3, 1), zs_cls


def decide(lab_c, unl_c, ys_lab, yb_lab, nov, sup3, zs_cls, sa, train_cls, a):
    """train_cls: dict in1k index -> training subclass index (classes that have labeled images)."""
    n = len(unl_c)
    sp, bp = torch.empty(n, dtype=torch.long), torch.empty(n, dtype=torch.long)
    is_train_cls = torch.zeros(NA, dtype=torch.bool)
    is_train_cls[list(train_cls)] = True
    sub_of = torch.full((NA,), NOVEL_SUB, dtype=torch.long)
    for k, v in train_cls.items():
        sub_of[k] = v
    wn = torch.tensor(a.w_nov) if a.w_nov else torch.ones(nov.shape[1])
    ws = torch.tensor(a.w_sup) if a.w_sup else torch.ones(sup3.shape[1])
    for c in np.unique(unl_c):
        u = torch.from_numpy(unl_c == c)
        l = torch.from_numpy(lab_c == c)
        nl, nu = int(l.sum()), int(u.sum())
        v_nov = float((nov[u].mean(0) * wn).sum() / wn.sum())
        known_by_train = nl >= 2 and nl >= a.min_frac * (nl + nu)
        if v_nov > a.tau_nov and not (known_by_train and v_nov < a.tau_nov_train):
            sp[u], bp[u] = NOVEL_SUPER, NOVEL_SUB
            continue
        if known_by_train:
            s = int(torch.mode(ys_lab[l]).values)
        else:
            s = int(((sup3[u].mean(0) * ws[:, None]).sum(0)).argmax())
        sp[u] = s
        # ---- subclass
        pm = zs_cls[u].mean(0).clone()
        pm[sa != s] = 0
        pm = pm / pm.sum().clamp_min(1e-9)
        top = int(pm.argmax())
        p_seen = float(pm[is_train_cls].sum())            # zero-shot mass on classes that have training images
        dom_sub, dom_frac = NOVEL_SUB, 0.0
        if nl:
            subs, cnt = torch.unique(yb_lab[l][ys_lab[l] == s], return_counts=True)
            if len(cnt):
                dom_sub, dom_frac = int(subs[cnt.argmax()]), cnt.max().item() / nl
        if a.sub_rule == "train":
            bp[u] = dom_sub if (known_by_train and dom_frac >= a.dom) else NOVEL_SUB
        elif a.sub_rule == "zs":
            bp[u] = int(sub_of[top])
        elif a.sub_rule == "and":      # seen only if training images dominate AND zero-shot names a training class
            bp[u] = dom_sub if (known_by_train and dom_frac >= a.dom and p_seen >= a.tau_seen) else NOVEL_SUB
        elif a.sub_rule == "or":
            if known_by_train and dom_frac >= a.dom:
                bp[u] = dom_sub
            else:
                bp[u] = int(sub_of[top]) if p_seen >= a.tau_seen2 else NOVEL_SUB
        elif a.sub_rule == "mix":      # train-dominated unless zero-shot is confident it is a new class; rescue by zero-shot
            if known_by_train and dom_frac >= a.dom:
                bp[u] = dom_sub if p_seen >= a.tau_seen else NOVEL_SUB
            else:
                bp[u] = int(sub_of[top]) if (p_seen >= a.tau_seen2 and is_train_cls[top]) else NOVEL_SUB
    return sp, bp


def consensus(runs):
    SP = torch.stack([r[0] for r in runs], 1)
    BP = torch.stack([r[1] for r in runs], 1)
    sp = torch.mode(SP, dim=1).values
    bp = torch.empty_like(sp)
    for i in range(len(sp)):
        bp[i] = torch.mode(BP[i][SP[i] == sp[i]]).values
    return sp, bp, (SP == sp.unsqueeze(1)).float().mean(1)


def rep(name, sp, bp, ys, yb):
    seen = yb != NOVEL_SUB
    print(f"  {name:34s} super {100 * (sp == ys).float().mean():6.2f} (wrong {int((sp != ys).sum())}, called novel {int((sp == 3).sum())})"
          f"   sub seen {100 * (bp[seen] == yb[seen]).float().mean():6.2f}   new-breed {100 * (bp[~seen] == NOVEL_SUB).float().mean():6.2f}", flush=True)
    return (sp == ys).float().mean().item(), (bp[seen] == yb[seen]).float().mean().item(), (bp[~seen] == NOVEL_SUB).float().mean().item()


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["val", "test"])
    ap.add_argument("--k", type=int, nargs="+", default=[1000, 1400, 1800])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--min_frac", type=float, default=0.15)
    ap.add_argument("--dom", type=float, default=0.6)
    ap.add_argument("--tau_nov", type=float, default=0.5)
    ap.add_argument("--tau_nov_train", type=float, default=0.8, help="a train-anchored cluster needs this much novel vote to be called novel")
    ap.add_argument("--tags", nargs="+", default=["dfnH"])
    ap.add_argument("--n_cluster_clip", type=int, default=None, help="use only the first n CLIP models for clustering")
    ap.add_argument("--w_nov", type=float, nargs="+", default=None)
    ap.add_argument("--w_sup", type=float, nargs="+", default=None)
    ap.add_argument("--sub_rule", default="train")
    ap.add_argument("--tau_seen", type=float, default=0.5)
    ap.add_argument("--tau_seen2", type=float, default=0.7)
    ap.add_argument("--split_seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--name", default="cand")
    return ap.parse_args()


def main():
    a = args()
    ev = Evidence(a.tags)
    sa = ev.sup[:NA]
    Xtr, Xte = ev.X("train", a.n_cluster_clip), ev.X("test", a.n_cluster_clip)
    ntr = len(Xtr)
    if a.mode == "val":
        feats = load("dinov2_train.pt")
        tot = []
        for ss in a.split_seeds:
            is_val, ys2, yb2 = split_masks(feats, data.get_split("data", "novelty", ss))
            lab, unl = torch.nonzero(~is_val).flatten(), torch.nonzero(is_val).flatten()
            train_cls = {int(ev.s2i[s]): int(s) for s in torch.unique(yb2[lab]).tolist()}
            nv_v, s3_v, zc_v = ev.voters("train", unl, lab)
            nv_t, s3_t, zc_t = ev.voters("test", torch.arange(len(Xte)), lab)
            nov, sup3, zc = torch.cat([nv_v, nv_t]), torch.cat([s3_v, s3_t]), torch.cat([zc_v, zc_t])
            X = torch.cat([Xtr[lab], Xtr[unl], Xte]).numpy()
            nl, nu = len(lab), len(unl)
            runs = []
            for k in a.k:
                for sd in a.seeds:
                    c = KMeans(n_clusters=k, n_init=1, random_state=sd, max_iter=60).fit(X).labels_
                    runs.append(decide(c[:nl], c[nl:], ev.ys[lab], yb2[lab], nov, sup3, zc, sa, train_cls, a))
            sp, bp, _ = consensus(runs) if len(runs) > 1 else (*runs[0], None)
            tot.append(rep(f"split{ss} ({len(runs)} runs)", sp[:nu], bp[:nu], ys2[unl], yb2[unl]))
        t = np.array(tot).mean(0) * 100
        print(f"  MEAN over splits: super {t[0]:.2f}  sub seen {t[1]:.2f}  new-breed {t[2]:.2f}   est. test sub = {0.21 * t[1] + 0.51 * t[2] + 28:.2f}")
        return
    lab = torch.arange(ntr)
    train_cls = {int(ev.s2i[s]): int(s) for s in range(len(ev.s2i))}
    nov, sup3, zc = ev.voters("test", torch.arange(len(Xte)), lab)
    X = torch.cat([Xtr, Xte]).numpy()
    runs = []
    for k in a.k:
        for sd in a.seeds:
            c = KMeans(n_clusters=k, n_init=1, random_state=sd, max_iter=60).fit(X).labels_
            sp, bp = decide(c[:ntr], c[ntr:], ev.ys, ev.yb, nov, sup3, zc, sa, train_cls, a)
            runs.append((sp, bp))
            print(f"k={k} seed={sd}: super counts {torch.bincount(sp, minlength=4).tolist()}  novel sub {int((bp == NOVEL_SUB).sum())}", flush=True)
    sp, bp, agree = consensus(runs)
    import pandas as pd
    df = pd.DataFrame({"image": ev.nte, "superclass_index": sp.tolist(), "subclass_index": bp.tolist()})
    assert len(df) == 11180 and ((df.superclass_index != 3) | (df.subclass_index == 87)).all()
    path = os.path.join(OUT, "submissions", f"{a.name}.csv")
    df.to_csv(path, index=False)
    torch.save({"sp": sp, "bp": bp, "agree": agree, "nov": nov, "sup3": sup3, "args": vars(a)}, path.replace(".csv", ".pt"))
    print(f"CONSENSUS super counts {torch.bincount(sp, minlength=4).tolist()} (novel target ~3161)  novel sub {int((bp == 87).sum())}  "
          f"seen sub {int((bp != 87).sum())} (target ~2350)  unanimous {100 * (agree == 1).float().mean():.1f}%  wrote {path}")


if __name__ == "__main__":
    main()
