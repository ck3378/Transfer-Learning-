"""Run a frozen backbone over every image once and cache z to disk.

Linear probing never changes the backbone, so z for each image is fixed. Computing it once (minutes on a GPU)
lets every later LP experiment train in seconds, even on a laptop CPU.

Output: <out>/features/<backbone>_<train|test>.pt = {"z": (N,768) float32, "names", "y_super", "y_sub", ...}
"""
import argparse
import os

import torch
from torch.utils.data import DataLoader

import data
from model import load_backbone


def feature_path(out_dir, backbone, which, limit=None):
    suffix = f"_limit{limit}" if limit else ""   # never let a smoke-test cache masquerade as the full one
    return os.path.join(out_dir, "features", f"{backbone}_{which}{suffix}.pt")


def build_datasets(root, spec, limit=None):
    """{"train": all 6,288 labeled images, "test": all 11,180 test images}, with the backbone's eval transform."""
    tf = data.get_transform(spec)
    df = data.load_train_table(root)
    sets = {
        "train": data.ImageDataset(os.path.join(root, "train_images"), df["image"], tf,
                                   df["superclass_index"], df["subclass_index"]),
        "test": data.ImageDataset(os.path.join(root, "test_images"), data.list_test_images(root), tf),
    }
    if limit:
        for k, ds in sets.items():
            n = min(limit, len(ds))
            sets[k] = data.ImageDataset(ds.img_dir, ds.names[:n], tf, ds.y_super[:n], ds.y_sub[:n])
    return sets


@torch.no_grad()  # no gradients needed: saves memory and time
def compute_z(net, ds, device, batch_size=128, tag="", num_workers=2):
    """Run net over a dataset in order; returns {"z", "y_super", "y_sub", "names"}. Used both for the frozen
    pretrained backbone (LP) and for a fine-tuned backbone (FT / LP-FT / WiSE-FT)."""
    net.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    zs, ys_sup, ys_sub = [], [], []
    for i, (x, y_sup, y_sub) in enumerate(loader):
        # autocast = run matmuls in float16 on GPU: ~2x faster, negligible effect on features
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
            z = net(x.to(device))
        zs.append(z.float().cpu())
        ys_sup.append(y_sup)
        ys_sub.append(y_sub)
        if i % 20 == 0:
            print(f"  {tag}: batch {i + 1}/{len(loader)}")
    out = {"z": torch.cat(zs), "y_super": torch.cat(ys_sup), "y_sub": torch.cat(ys_sub), "names": list(ds.names)}
    assert out["z"].shape == (len(ds), 768), out["z"].shape
    return out


def extract_with(net, spec, name, root, out_dir, device, limit=None):
    """Extract + save train and test features for an already-built network under features/<name>_*.pt."""
    net = net.to(device)
    paths = {}
    for which, ds in build_datasets(root, spec, limit).items():
        out = compute_z(net, ds, device, tag=f"{name}/{which}")
        out.update(backbone=name, spec=spec)
        paths[which] = feature_path(out_dir, name, which, limit)
        os.makedirs(os.path.dirname(paths[which]), exist_ok=True)
        torch.save(out, paths[which])
        print(f"Saved {paths[which]}  z={tuple(out['z'].shape)}")
    return paths


def extract(backbone_name, root, out_dir, device, batch_size=128, limit=None):
    """Frozen pretrained backbone -> features/<backbone>_<train|test>.pt (computed once, reused by every LP run)."""
    net, spec = load_backbone(backbone_name)
    return extract_with(net, spec, backbone_name, root, out_dir, device, limit)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=".")
    ap.add_argument("--limit", type=int, default=None, help="only first N images (smoke test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    extract(a.backbone, a.root, a.out, a.device, limit=a.limit)
