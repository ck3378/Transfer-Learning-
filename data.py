"""Datasets, preprocessing, and validation splits.  Owner: Teammate 2 (Charvi).

Expected layout under --root (same locally and on Colab):
    root/train_data.csv, superclass_mapping.csv, subclass_mapping.csv
    root/train_images/*.jpg     (from train_images.zip; ignore __MACOSX/)
    root/test_images/*.jpg      (from test_images.zip)
"""

NOVEL_SUPER = 3   # superclass_mapping.csv: 0 bird, 1 dog, 2 reptile, 3 novel
NOVEL_SUB = 87    # subclass_mapping.csv: 0..86 seen, 87 novel
N_SUPER = 3       # known superclasses the heads predict
N_SUB = 87        # known subclasses the heads predict


def get_transform(backbone: str, train: bool):
    """64x64 -> 224 resize + that backbone's pretraining mean/std (NOT mean=0,std=1)."""
    raise NotImplementedError


class TrainDataset:  # torch.utils.data.Dataset
    """Returns (image_tensor, y_super, y_sub). y = -1 for proxy-novel images with no label."""


class TestDataset:   # torch.utils.data.Dataset
    """Returns (image_tensor, image_name)."""


def make_splits(root: str, kind: str, seed: int = 0) -> dict:
    """kind in {"random", "novelty"}. Returns {"train": [...], "val": [...], "heldout_subclasses": [...]}.
    Saved to splits/<kind>_seed<seed>.json so every teammate uses the identical split."""
    raise NotImplementedError
