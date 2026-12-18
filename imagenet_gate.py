"""Superclass gate from the supervised ViT's ORIGINAL ImageNet-1k classifier (the head model.py removes).

All 87 training subclasses are ImageNet-1k classes, and ImageNet groups its classes in contiguous index ranges:
birds 7-24, 80-100, 127-146; reptiles 33-68 (+ amphibians 25-32, which this dataset counts as reptiles); dogs 151-268. The pretrained classifier therefore already knows what
"some bird / dog / reptile" looks like, including breeds we never trained on, and it also knows what a fish, insect,
or object looks like. The gate score is the probability mass the ImageNet head puts on our three superclasses:

    m(x) = sum_{c in BIRD u DOG u REPTILE} softmax(f_IN(x))_c          (known-ness, in [0, 1])
    super = novel  iff  m(x) < 0.5    (more probability on "something else" than on bird/dog/reptile)

0.5 is the Bayes decision between "one of our superclasses" and "anything else"; nothing is tuned on test labels.

    python imagenet_gate.py extract --root data --out .      # v4: caches <out>/features/supervised_in1k_<train|test>.pt
    python imagenet_gate.py extract --model beitv2_l --flip  # v5: stronger classifiers (also convnext_l, deit3_l)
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


# v5 gate: an ensemble of stronger ImageNet-1k classifiers (different architectures make different mistakes)
MODELS = {"supervised": "vit_base_patch16_224",                             # v4 gate (the project's supervised ViT-B)
          "beitv2_l": "beitv2_large_patch16_224.in1k_ft_in22k_in1k",
          "convnext_l": "convnext_large.fb_in22k_ft_in1k",
          "deit3_l": "deit3_large_patch16_224.fb_in22k_ft_in1k"}


def gate_path(out, which, tag="supervised"):
    name = "supervised_in1k" if tag == "supervised" else f"gate_{tag}"   # keep the v4 file name
    return os.path.join(out, "features", f"{name}_{which}.pt")


@torch.no_grad()
def extract(root, out, device, tag="supervised", flip=False, batch_size=64):
    """Save ImageNet-1k predictions for train + test. With flip=True, the softmax is averaged over the image and its
    mirror (test-time augmentation); stored as log-probabilities so gate_scores' softmax returns the average."""
    import timm
    net = timm.create_model(MODELS[tag], pretrained=True).eval().to(device)   # keep the 1000-way head
    cfg = timm.data.resolve_model_data_config(net)
    tf = data.get_transform({"size": cfg["input_size"][-1], "mean": tuple(cfg["mean"]), "std": tuple(cfg["std"])})
    df = data.load_train_table(root)
    sets = {"train": data.ImageDataset(os.path.join(root, "train_images"), df["image"], tf),
            "test": data.ImageDataset(os.path.join(root, "test_images"), data.list_test_images(root), tf)}
    for which, ds in sets.items():
        logits = []
        for i, (x, _, _) in enumerate(DataLoader(ds, batch_size=batch_size, num_workers=2)):
            x = x.to(device)
            if flip:
                p = (net(x).float().softmax(1) + net(torch.flip(x, dims=[3])).float().softmax(1)) / 2
                logits.append(p.clamp_min(1e-12).log().cpu())
            else:
                logits.append(net(x).float().cpu().half())
            if i % 40 == 0:
                print(f"  {tag}/{which}: batch {i + 1}")
        os.makedirs(os.path.join(out, "features"), exist_ok=True)
        path = gate_path(out, which, tag)
        torch.save({"logits": torch.cat(logits), "names": ds.names, "model": MODELS[tag], "flip": flip}, path)
        print("saved", path)


# Outside-image stand-in for novel superclasses: CIFAR-100 test set (generic everyday classes, not chosen to match
# our test set). Its 5 reptile classes count as KNOWN superclass; every other class counts as novel.
CIFAR_REPTILES = ["crocodile", "dinosaur", "lizard", "snake", "turtle"]


class _PILDataset(torch.utils.data.Dataset):
    def __init__(self, ds, tf):
        self.ds, self.tf = ds, tf

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        img, y = self.ds[i]
        return self.tf(img.convert("RGB")), y


def cifar_path(out, tag):
    return os.path.join(out, "features", f"cifar100_{tag}.pt")


@torch.no_grad()
def extract_cifar(out, device, tag, flip=True, batch_size=64, per_class=30,
                  cifar_root=os.path.expanduser("~/.cache/cifar100")):
    """ImageNet predictions (gate models) or backbone features (tag 'dinov2_feat') for the CIFAR-100 test set.
    Uses the first `per_class` test images of every class (deterministic, so all models see the same images)."""
    import timm
    import torchvision
    from model import load_backbone
    ds = torchvision.datasets.CIFAR100(root=cifar_root, train=False, download=True)
    seen, keep = {}, []
    for i, t in enumerate(ds.targets):
        if seen.get(t, 0) < per_class:
            seen[t] = seen.get(t, 0) + 1
            keep.append(i)
    classes = ds.classes
    ds = torch.utils.data.Subset(ds, keep)
    if tag == "dinov2_feat":
        net, spec = load_backbone("dinov2")
    else:
        net = timm.create_model(MODELS[tag], pretrained=True).eval()
        cfg = timm.data.resolve_model_data_config(net)
        spec = {"size": cfg["input_size"][-1], "mean": tuple(cfg["mean"]), "std": tuple(cfg["std"])}
    net = net.to(device)
    loader = DataLoader(_PILDataset(ds, data.get_transform(spec)), batch_size=batch_size, num_workers=2)
    outs, ys = [], []
    for x, y in loader:
        x = x.to(device)
        if tag == "dinov2_feat":
            outs.append(net(x).float().cpu())
        elif flip:
            p = (net(x).float().softmax(1) + net(torch.flip(x, dims=[3])).float().softmax(1)) / 2
            outs.append(p.clamp_min(1e-12).log().cpu())
        else:
            outs.append(net(x).float().cpu())
        ys.append(y)
    y = torch.cat(ys)
    known = torch.isin(y, torch.tensor([classes.index(c) for c in CIFAR_REPTILES]))
    key = "z" if tag == "dinov2_feat" else "logits"
    torch.save({key: torch.cat(outs), "y": y, "classes": classes, "known_super": known}, cifar_path(out, tag))
    print("saved", cifar_path(out, tag))


def gate_scores(logits):
    """Returns (mass on our 3 superclasses, per-superclass mass (N,3), top-1 ImageNet class)."""
    p = logits.float().softmax(1)
    c2s = class_to_super()
    per = torch.stack([p[:, c2s == k].sum(1) for k in range(3)], 1)
    return per.sum(1), per, p.argmax(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["extract", "extract_cifar"])
    ap.add_argument("--model", default="supervised", choices=list(MODELS) + ["dinov2_feat"])
    ap.add_argument("--flip", action="store_true", help="average over horizontal flip (test-time augmentation)")
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=".")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(a.root, a.out, a.device, a.model, a.flip)
    else:
        extract_cifar(a.out, a.device, a.model, a.flip)
