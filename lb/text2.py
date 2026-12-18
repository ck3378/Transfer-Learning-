"""Hypernym-aware prompts: every ImageNet-1k class gets its coarse WordNet category in the prompt
("nature photograph of a bird, specifically a kite, ..."), which removes word-sense errors (kite the toy).
    python lb/text2.py ViT-H-14-quickgelu dfn5b dfnH      -> adds keys gen_hyp, nat_hyp, hyp to features/txt_<tag>.pt"""
import os, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vocab
from text import enc, OUT, dev

COARSE = ["bird", "dog", "fish", "reptile", "amphibian", "insect", "arachnid", "crustacean", "mollusk", "primate",
          "feline", "canine", "bear", "rodent", "ungulate", "marsupial", "aquatic_mammal", "mammal", "invertebrate",
          "animal", "fungus", "fruit", "vegetable", "plant", "food", "vehicle", "musical_instrument", "clothing",
          "furniture", "building", "structure", "tool", "container", "device", "geological_formation"]


def hypernyms():
    import nltk
    nltk.download("wordnet", quiet=True)
    from nltk.corpus import wordnet as wn
    from timm.data import ImageNetInfo
    info = ImageNetInfo()
    coarse = {}
    for c in COARSE:
        for s in wn.synsets(c, pos="n")[:2]:
            coarse.setdefault(s, c.replace("_", " "))
    out = []
    for wnid in info.label_names():
        s = wn.synset_from_pos_and_offset("n", int(wnid[1:]))
        best, depth = "object", 10 ** 6
        for path in s.hypernym_paths():
            for d, anc in enumerate(reversed(path)):
                if anc in coarse and d < depth:
                    best, depth = coarse[anc], d
        out.append(best)
    return out


def main(name, pre, tag):
    import open_clip
    path = os.path.join(OUT, "features", f"txt_{tag}.pt")
    res = torch.load(path, weights_only=False)
    desc, sup = res["desc"], res["sup"]
    hyp = hypernyms()
    for i in range(1000):                       # our three superclasses use the dataset's own words
        if sup[i] < 3:
            hyp[i] = vocab.GROUP[int(sup[i])]
    model, _, _ = open_clip.create_model_and_transforms(name, pretrained=pre)
    model = model.eval().to(dev)
    tok = open_clip.get_tokenizer(name)
    first = [d.split(",")[0].strip() for d in desc]
    res["hyp"] = hyp
    res["gen_hyp"] = enc(model, tok, [vocab.TEMPLATES["gen"].format(g=h, d=d) for h, d in zip(hyp, desc)])
    res["nat_hyp"] = enc(model, tok, [f"nature photograph of a {n}, a type of {h}." for h, n in zip(hyp, first)])
    res["photo_hyp"] = enc(model, tok, [f"a photo of a {n}, a type of {h}." for h, n in zip(hyp, first)])
    torch.save(res, path)
    import collections
    print(collections.Counter(hyp).most_common(40))


if __name__ == "__main__":
    main(*sys.argv[1:4])
