"""Zero-shot check on TRAINING images (labels known): how well does each prompt template name the class and the
superclass when the image is treated as unlabeled?  python lb/zs_eval.py dfnH"""
import sys
from common import *

tag = sys.argv[1]
E = emb(tag, "train")
T = load(f"txt_{tag}.pt")
ys, yb, _, _ = labels()
s2i = sub_to_in1k()
gt = s2i[yb]
sup = T["sup"]
print("scale", T["scale"])


def rep(name, txt, tags, n_in=1000):
    L = 100 * E @ txt.T
    top = L.argmax(1)
    p = L.softmax(1)
    mass = torch.stack([p[:, tags == i].sum(1) for i in range(4)], 1)
    print(f"{name:28s} class top1 {100 * (top == gt).float().mean():6.2f}  super(argmax) {100 * (tags[top] == ys).float().mean():6.2f}"
          f"  super(mass) {100 * (mass.argmax(1) == ys).float().mean():6.2f}  called other {int((tags[top] == 3).sum())}")
    return L


def gen_mix(prefix=""):
    """generator-format prompt with the right group word for bird/dog/reptile classes and 'animal' for the rest"""
    out = T["gen_animal"].clone()
    for i, g in enumerate(["bird", "dog", "reptile"]):
        out[sup == i] = T[f"gen_{g}"][sup == i]
    return out


for k in ["nat_syn", "gen_nog", "gen_hyp", "nat_hyp", "photo_hyp"]:
    rep(k, T[k], sup)
rep("gen (true group word)", gen_mix(), sup)
ens = F.normalize(T["gen_hyp"] + T["nat_hyp"] + T["photo_hyp"], dim=1)
rep("ens hyp x3", ens, sup)
rep("ens hyp x3 + nat_syn", F.normalize(ens + T["nat_syn"], dim=1), sup)
wn = torch.cat([ens, F.normalize(T["wn_nat"] + T["wn_gen_nog"], dim=1)])
rep("ens + wordnet", wn, torch.cat([sup, T["wn_sup"]]))
