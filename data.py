"""Data loading, preprocessing, and validation splits.

Minimal version: random stratified split only. The novelty-aware split (held-out subclasses + novel-superclass
proxy) plugs in as another `kind` in get_split().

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


SPLIT_MAKERS = {"random": make_random_split}  # add "novelty": make_novelty_split here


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
