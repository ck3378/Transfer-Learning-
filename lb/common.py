import os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vocab
OUT = os.environ.get("LB_OUT", "../../local_runs")
FE = os.path.join(OUT, "features")
NOVEL_SUPER, NOVEL_SUB = 3, 87


def load(name):
    return torch.load(os.path.join(FE, name), weights_only=False)


def labels():
    d = load("dinov2_train.pt")
    return d["y_super"].long(), d["y_sub"].long(), d["names"], load("dinov2_test.pt")["names"]


def emb(tag, which):
    return F.normalize(load(f"emb_{tag}_{which}.pt")["x"].float(), dim=1)


def sub_to_in1k(root="data"):
    """(87,) ImageNet-1k index of every training subclass (names match ImageNet descriptions exactly)."""
    import pandas as pd
    desc, _ = vocab.in1k()
    d2i = {d: i for i, d in enumerate(desc)}
    m = pd.read_csv(os.path.join(root, "subclass_mapping.csv"))
    return torch.tensor([d2i[c] for c in m["class"] if c != "novel"])
