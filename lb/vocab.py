"""Vocabulary for the open-vocabulary superclass rule.

Every training subclass is an ImageNet-1k class and the training prompt is
"nature photograph of a <superclass>, specifically a <ImageNet class description>, ...". So the label space we score
against is ImageNet-1k (1000 classes), optionally extended with WordNet animals that ImageNet-1k lacks.
Superclass of a concept: bird / dog / reptile(+amphibian) by ImageNet index range (same ranges as imagenet_gate.py),
or by WordNet hypernym for the extra concepts; everything else is "other" (= novel superclass, index 3).
"""
import torch

RANGES = {0: [(7, 24), (80, 100), (127, 146)], 1: [(151, 268)], 2: [(25, 68)]}
TEMPLATES = {
    "gen": "nature photograph of a {g}, specifically a {d}, centered composition, photorealistic, 8k, the animal is fully visible within frame and not cut off",
    "gen_nog": "nature photograph of a {d}, centered composition, photorealistic, 8k, the animal is fully visible within frame and not cut off",
    "nat": "nature photograph of a {n}.",
    "photo": "a photo of a {n}.",
}
GROUP = {0: "bird", 1: "dog", 2: "reptile"}


def in1k():
    from timm.data import ImageNetInfo
    info = ImageNetInfo()
    desc = [info.index_to_description(i) for i in range(1000)]
    sup = torch.full((1000,), 3, dtype=torch.long)
    for s, rs in RANGES.items():
        for lo, hi in rs:
            sup[lo:hi + 1] = s
    return desc, sup


def wordnet_extra(desc, ptero_other=False):
    """WordNet animal synsets whose names are not already an ImageNet-1k class name. Returns names, superclass."""
    import nltk
    nltk.download("wordnet", quiet=True)
    from nltk.corpus import wordnet as wn
    have = set()
    for d in desc:
        for n in d.split(","):
            have.add(n.strip().lower())
    hyp = lambda s: s.hyponyms()
    down = lambda name: set(wn.synset(name).closure(hyp)) | {wn.synset(name)}
    bird, dog = down("bird.n.01"), down("dog.n.01")
    rept = down("reptile.n.01") | down("amphibian.n.03")
    ptero = down("pterosaur.n.01")
    names, sup = [], []
    for s in sorted(down("animal.n.01"), key=lambda s: s.name()):
        if s.hyponyms() and s not in ptero:        # leaves only: inner nodes ("bird", "hound") are not image classes
            continue
        n = s.lemma_names()[0].replace("_", " ")
        if n.lower() in have:
            continue
        have.add(n.lower())
        t = 0 if s in bird else 1 if s in dog else 2 if s in rept else 3
        if ptero_other and s in ptero:
            t = 3
        names.append(n); sup.append(t)
    return names, torch.tensor(sup)
