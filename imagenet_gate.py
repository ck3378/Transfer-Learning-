"""Superclass gate from the supervised ViT's ORIGINAL ImageNet-1k classifier (the head model.py removes).

All 87 training subclasses are ImageNet-1k classes, and ImageNet groups its classes in contiguous index ranges:
birds 7-24, 80-100, 127-146; reptiles 33-68 (+ amphibians 25-32, which this dataset counts as reptiles); dogs 151-268. The pretrained classifier therefore already knows what
"some bird / dog / reptile" looks like, including breeds we never trained on, and it also knows what a fish, insect,
or object looks like. The gate score is the probability mass the ImageNet head puts on our three superclasses:

    m(x) = sum_{c in BIRD u DOG u REPTILE} softmax(f_IN(x))_c          (known-ness, in [0, 1])
    super = novel  iff  m(x) < 0.5    (more probability on "something else" than on bird/dog/reptile)

0.5 is the Bayes decision between "one of our superclasses" and "anything else"; nothing is tuned on test labels.

    python imagenet_gate.py extract --root data --out .      # caches <out>/features/supervised_in1k_<train|test>.pt
"""
import argparse
import os

import torch
from torch.utils.data import DataLoader

import data

RANGES = {0: [(7, 24), (80, 100), (127, 146)],   # bird   (superclass index 0)
          1: [(151, 268)],                        # dog    (1)
          2: [(25, 68)]}   # reptile (2): ImageNet amphibians 25-32 + reptiles 33-68 (7 train subclasses are amphibians)


def class_to_super():
    """(1000,) tensor: ImageNet class -> our superclass index, or -1 for everything else."""
    m = torch.full((1000,), -1, dtype=torch.long)
    for sup, ranges in RANGES.items():
        for lo, hi in ranges:
            m[lo:hi + 1] = sup
    return m


def gate_path(out, which):
    return os.path.join(out, "features", f"supervised_in1k_{which}.pt")


@torch.no_grad()
def extract(root, out, device, batch_size=128):
    import timm
    net = timm.create_model("vit_base_patch16_224", pretrained=True).eval().to(device)   # keep the 1000-way head
    cfg = timm.data.resolve_model_data_config(net)
    tf = data.get_transform({"size": cfg["input_size"][-1], "mean": tuple(cfg["mean"]), "std": tuple(cfg["std"])})
    df = data.load_train_table(root)
    sets = {"train": data.ImageDataset(os.path.join(root, "train_images"), df["image"], tf),
            "test": data.ImageDataset(os.path.join(root, "test_images"), data.list_test_images(root), tf)}
    for which, ds in sets.items():
        logits = []
        for i, (x, _, _) in enumerate(DataLoader(ds, batch_size=batch_size, num_workers=2)):
            logits.append(net(x.to(device)).float().cpu().half())
            if i % 20 == 0:
                print(f"  {which}: batch {i + 1}")
        os.makedirs(os.path.join(out, "features"), exist_ok=True)
        torch.save({"logits": torch.cat(logits), "names": ds.names}, gate_path(out, which))
        print("saved", gate_path(out, which))


def gate_scores(logits):
    """Returns (mass on our 3 superclasses, per-superclass mass (N,3), top-1 ImageNet class)."""
    p = logits.float().softmax(1)
    c2s = class_to_super()
    per = torch.stack([p[:, c2s == k].sum(1) for k in range(3)], 1)
    return per.sum(1), per, p.argmax(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract"])
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=".")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    extract(a.root, a.out, a.device)
