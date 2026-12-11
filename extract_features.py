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


@torch.no_grad()  # no gradients needed: saves memory and time
def extract(backbone_name, root, out_dir, device, batch_size=128, limit=None):
    net, spec = load_backbone(backbone_name)
    net = net.to(device)
    tf = data.get_transform(spec)

    df = data.load_train_table(root)
    test_names = data.list_test_images(root)
    sets = {
        "train": data.ImageDataset(os.path.join(root, "train_images"), df["image"], tf,
                                   df["superclass_index"], df["subclass_index"]),
        "test": data.ImageDataset(os.path.join(root, "test_images"), test_names, tf),
    }
    paths = {}
    for which, ds in sets.items():
        if limit:
            ds = torch.utils.data.Subset(ds, range(min(limit, len(ds))))
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)
        zs, ys_sup, ys_sub = [], [], []
        for i, (x, y_sup, y_sub) in enumerate(loader):
            # autocast = run matmuls in float16 on GPU: ~2x faster, negligible effect on features
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device == "cuda")):
                z = net(x.to(device))
            zs.append(z.float().cpu())
            ys_sup.append(y_sup)
            ys_sub.append(y_sub)
            if i % 20 == 0:
                print(f"  {backbone_name}/{which}: batch {i + 1}/{len(loader)}")
        base = ds.dataset if limit else ds
        n = len(ds)
        out = {"z": torch.cat(zs), "y_super": torch.cat(ys_sup), "y_sub": torch.cat(ys_sub),
               "names": base.names[:n], "backbone": backbone_name, "spec": spec}
        assert out["z"].shape == (n, 768), out["z"].shape
        paths[which] = feature_path(out_dir, backbone_name, which, limit)
        os.makedirs(os.path.dirname(paths[which]), exist_ok=True)
        torch.save(out, paths[which])
        print(f"Saved {paths[which]}  z={tuple(out['z'].shape)}")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--root", default="data")
    ap.add_argument("--out", default=".")
    ap.add_argument("--limit", type=int, default=None, help="only first N images (smoke test)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    extract(a.backbone, a.root, a.out, a.device, limit=a.limit)
