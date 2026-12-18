"""Cache frozen features for the leaderboard pipeline.

    python lb/extract.py clip  ViT-H-14-quickgelu dfn5b  dfnH      # image embeddings -> features/emb_<tag>_<which>.pt
    python lb/extract.py timm  vit_base_patch16_224 in1kB          # ImageNet-1k logits -> features/logits_<tag>_<which>.pt
    python lb/extract.py timmfeat vit_large_patch14_dinov2.lvd142m dinoL   # pooled features
"""
import os, sys, time
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import data

ROOT = "data"
OUT = os.environ.get("LB_OUT", "../../local_runs")
dev = os.environ.get("LB_DEV") or ("mps" if torch.backends.mps.is_available() else "cpu")


def sets(tf):
    df = data.load_train_table(ROOT)
    return {"train": data.ImageDataset(os.path.join(ROOT, "train_images"), df["image"], tf),
            "test": data.ImageDataset(os.path.join(ROOT, "test_images"), data.list_test_images(ROOT), tf)}


@torch.no_grad()
def run(kind, name, pre, tag, bs=48):
    if kind == "clip":
        import open_clip
        model, _, tf = open_clip.create_model_and_transforms(name, pretrained=pre)
        model = model.eval().to(dev)
        fwd = lambda x: F.normalize(model.encode_image(x).float(), dim=1)
        prefix = "emb"
    else:
        import timm
        model = timm.create_model(name, pretrained=True, **({"num_classes": 0} if kind == "timmfeat" else {})).eval().to(dev)
        cfg = timm.data.resolve_model_data_config(model)
        tf = timm.data.create_transform(**cfg, is_training=False)
        if kind == "timmfeat":
            fwd = lambda x: F.normalize(model(x).float(), dim=1)
            prefix = "emb"
        else:
            fwd = lambda x: model(x).float()
            prefix = "logits"
    print(tf, flush=True)
    for which, ds in sets(tf).items():
        path = os.path.join(OUT, "features", f"{prefix}_{tag}_{which}.pt")
        if os.path.exists(path):
            print("exists", path); continue
        outs, t0 = [], time.time()
        for i, batch in enumerate(DataLoader(ds, batch_size=bs, num_workers=4)):
            x = batch[0].to(dev)
            o = fwd(x)
            if os.environ.get("LB_FLIP"):
                o = o + fwd(torch.flip(x, dims=[3]))
                o = F.normalize(o, dim=1) if prefix == "emb" else o / 2
            outs.append(o.cpu())
            if i % 20 == 0:
                print(f"  {tag} {which} {i * bs}/{len(ds)}  {time.time() - t0:.0f}s", flush=True)
        torch.save({"x": torch.cat(outs), "names": list(ds.names) if hasattr(ds, "names") else None}, path)
        print("saved", path, flush=True)


if __name__ == "__main__":
    kind, name = sys.argv[1], sys.argv[2]
    pre, tag = (sys.argv[3], sys.argv[4]) if kind == "clip" else (None, sys.argv[3])
    run(kind, name, pre, tag)
