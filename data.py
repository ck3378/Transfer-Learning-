"""Data loading, preprocessing, and validation splits.

Split kinds (get_split):
  random        naive 90/10 stratified split; val has no novel classes (can't tune novelty thresholds)
  novelty       4 whole subclasses per superclass held out as "novel subclass" + 10% of the rest
  loso_<super>  like novelty, plus one whole superclass held out as a "novel superclass" proxy

Expected layout under --root (same locally and on Colab):
    root/train_data.csv, superclass_mapping.csv, subclass_mapping.csv
    root/train_images/*.jpg   root/test_images/*.jpg
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

NOVEL_SUPER = 3   # superclass_mapping.csv: 0 bird, 1 dog, 2 reptile, 3 novel
NOVEL_SUB = 87    # subclass_mapping.csv: 0..86 seen, 87 novel
N_SUPER = 3       # known superclasses the heads predict
N_SUB = 87        # known subclasses the heads predict
SUPER_NAMES = ["bird", "dog", "reptile"]
UNLABELED = -1    # label value for test images (and, later, outside "novel proxy" images)


def get_transform(spec: dict):
    """Image -> normalized tensor in the format a backbone was pretrained on.

    `spec` comes from model.load_backbone(): {"size": 224, "mean": (...), "std": (...)}.
    Resize 64 -> 224 because ViTs are pretrained at 224 (their position embeddings expect that many patches).
    Normalize with the backbone's own pretraining mean/std; the starter's mean=0, std=1 did nothing.
    No augmentation yet: linear probing caches one feature vector per image, so random crops wouldn't be seen.
    """
    return transforms.Compose([
        transforms.Resize((spec["size"], spec["size"]), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),                      # PIL uint8 HxWxC -> float CxHxW in [0, 1]
        transforms.Normalize(spec["mean"], spec["std"]),
    ])


def get_train_transform(spec: dict):
    """Augmented version of get_transform, for fine-tuning only (FT sees each image many times, so random
    crops/flips act as a regularizer; LP caches one feature per image, so it can't use them).
    Mild crop scale (0.7-1): images are 64x64 and the animal fills most of the frame."""
    return transforms.Compose([
        transforms.RandomResizedCrop(spec["size"], scale=(0.7, 1.0),
                                     interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(spec["mean"], spec["std"]),
    ])


class ImageDataset(Dataset):
    """Returns (image_tensor, y_super, y_sub). Works for train (labels given) and test (labels = UNLABELED)."""

    def __init__(self, img_dir, names, transform, y_super=None, y_sub=None):
        self.img_dir, self.names, self.transform = img_dir, list(names), transform
        n = len(self.names)
        self.y_super = np.full(n, UNLABELED) if y_super is None else np.asarray(y_super)
        self.y_sub = np.full(n, UNLABELED) if y_sub is None else np.asarray(y_sub)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img = Image.open(os.path.join(self.img_dir, self.names[i])).convert("RGB")
        return self.transform(img), int(self.y_super[i]), int(self.y_sub[i])


def load_train_table(root):
    return pd.read_csv(os.path.join(root, "train_data.csv"))


def list_test_images(root):
    """Test images are 0.jpg ... N-1.jpg; sort numerically so row order matches the submission."""
    names = [f for f in os.listdir(os.path.join(root, "test_images")) if f.endswith(".jpg")]
    return sorted(names, key=lambda f: int(f.split(".")[0]))


def make_random_split(df, val_frac=0.1, seed=0):
    """Random split, stratified by subclass so every subclass has ~val_frac of its images in val.

    This is the "naive" condition: val contains no novel classes, so it can't tune novelty thresholds.
    """
    rng = np.random.default_rng(seed)
    val = []
    for _, group in df.groupby("subclass_index"):
        names = group["image"].to_numpy()
        n_val = max(1, round(len(names) * val_frac))
        val.extend(rng.choice(names, size=n_val, replace=False).tolist())
    val_set = set(val)
    train = [n for n in df["image"] if n not in val_set]
    return {"kind": "random", "seed": seed, "val_frac": val_frac,
            "train": sorted(train), "val": sorted(val_set)}


def sub_to_super(df):
    """LongTensor-ready array: entry s = superclass of subclass s (subclass indices are interleaved across
    superclasses, e.g. 0 = Scotch terrier (dog), 1 = chameleon (reptile)). Novel sub 87 -> novel super 3."""
    m = np.full(N_SUB + 1, NOVEL_SUPER)
    for sub, sup in df.groupby("subclass_index")["superclass_index"].first().items():
        m[sub] = sup
    return m


def make_novelty_split(df, val_frac=0.1, seed=0, n_heldout_sub=4, heldout_super=None):
    """Validation set that contains *simulated novel classes*, so novelty thresholds can be tuned and measured.

    - In every known superclass, `n_heldout_sub` whole subclasses are held out: none of their images are trained
      on, all of them go to val, and in val they are relabeled subclass = novel (87). This mimics the test set's
      "novel subclass of a known superclass".
    - If `heldout_super` is given (0/1/2), that entire superclass is held out too and relabeled super = novel (3),
      sub = novel (87). This "leave-one-superclass-out" proxy is the only novel-superclass signal we have without
      outside data. The super head still has 3 outputs; the held-out one simply never gets a positive example.
    - Of the remaining (seen) subclasses, val_frac of each subclass's images go to val, as in the random split.
    """
    rng = np.random.default_rng(seed)
    novel_sub, novel_super = [], ([] if heldout_super is None else [int(heldout_super)])
    for sup in sorted(df["superclass_index"].unique()):
        subs = sorted(df.loc[df["superclass_index"] == sup, "subclass_index"].unique())
        if sup in novel_super:
            novel_sub.extend(int(s) for s in subs)
        else:
            novel_sub.extend(int(s) for s in rng.choice(subs, size=n_heldout_sub, replace=False))
    novel_sub = sorted(novel_sub)

    val = df.loc[df["subclass_index"].isin(novel_sub), "image"].tolist()
    for sub, group in df[~df["subclass_index"].isin(novel_sub)].groupby("subclass_index"):
        names = group["image"].to_numpy()
        n_val = max(1, round(len(names) * val_frac))
        val.extend(rng.choice(names, size=n_val, replace=False).tolist())
    val_set = set(val)
    train = [n for n in df["image"] if n not in val_set]
    return {"kind": "novelty" if heldout_super is None else f"loso_{SUPER_NAMES[heldout_super]}",
            "seed": seed, "val_frac": val_frac, "n_heldout_sub": n_heldout_sub,
            "novel_sub": novel_sub, "novel_super": novel_super,
            "train": sorted(train), "val": sorted(val_set)}


SPLIT_MAKERS = {
    "random": make_random_split,
    "novelty": make_novelty_split,
    **{f"loso_{name}": (lambda df, seed=0, k=k: make_novelty_split(df, seed=seed, heldout_super=k))
       for k, name in enumerate(SUPER_NAMES)},
}


def apply_split_labels(names, y_super, y_sub, split):
    """Relabel held-out classes as novel (the rows' true labels in train_data.csv are their real classes).

    Only val rows can belong to held-out classes (they never appear in train), so this is safe to call on all rows.
    Returns new (y_super, y_sub) tensors; the inputs are not modified.
    """
    import torch
    y_super, y_sub = y_super.clone(), y_sub.clone()
    nsub = torch.tensor(split.get("novel_sub", []), dtype=y_sub.dtype)
    nsup = torch.tensor(split.get("novel_super", []), dtype=y_super.dtype)
    sup_mask = torch.isin(y_super, nsup)
    sub_mask = torch.isin(y_sub, nsub) | sup_mask
    y_super[sup_mask] = NOVEL_SUPER
    y_sub[sub_mask] = NOVEL_SUB
    return y_super, y_sub


def get_split(root, kind="random", seed=0, splits_dir="splits"):
    """Load splits/<kind>_seed<seed>.json if it exists, otherwise create and save it.

    The file is committed to git, so every teammate trains and validates on exactly the same images.
    """
    path = os.path.join(splits_dir, f"{kind}_seed{seed}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    split = SPLIT_MAKERS[kind](load_train_table(root), seed=seed)
    os.makedirs(splits_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f)
    print(f"Created new split file {path} -- commit it so teammates use the same split.")
    return split
