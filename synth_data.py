"""Synthetic shift set: images of animals generated with the dataset's own prompt template.

The training CSV's `description` column is the text-to-image prompt each image was made from:
    "nature photograph of a {superclass}, specifically a {ImageNet class name}, centered composition, photorealistic,
     8k, the animal is fully visible within frame and not cut off"
We reuse that template with an open text-to-image model (SD-Turbo) to build three labeled groups:

  novel_super : the 177 ImageNet animal classes outside bird / dog / reptile+amphibian (fish, insects, spiders,
                crustaceans, molluscs, mammals, ...). The vocabulary is fixed by the ImageNet taxonomy, chosen
                before and independently of the test set. Correct answer: superclass novel.
  new_breed   : the 134 ImageNet bird / dog / reptile+amphibian classes that are NOT among our 87 training
                subclasses. Correct answer: the known superclass, subclass novel.
  seen        : our 87 training subclasses (style check, and the "seen" side). Correct answer: their labels.

Images are generated at 512x512, downscaled to 64x64 and saved as JPEG quality 75 like the real data.

    python synth_data.py generate [--per_novel 6 --per_breed 6 --per_seen 3]
    python synth_data.py features           # DINOv2, CLIP-L, ImageNet-gate outputs for the synthetic images
"""
import argparse
import os
import time

import pandas as pd
import torch
from PIL import Image

OUT_DIR = "data/synth_images"
TABLE = "data/synth_data.csv"
TEMPLATE = ("nature photograph of a {sup}, specifically a {name}, centered composition, photorealistic, 8k, "
            "the animal is fully visible within frame and not cut off")
SUPER_WORD = {0: "bird", 1: "dog", 2: "reptile"}


def novel_group(i):
    """Coarse taxonomic word for an ImageNet animal class outside our 3 superclasses (fixed by index ranges)."""
    if i <= 6 or 389 <= i <= 397:
        return "fish"
    if 69 <= i <= 79:
        return "arthropod"
    if 107 <= i <= 117 or 327 <= i <= 329:
        return "invertebrate"
    if 118 <= i <= 126:
        return "crustacean"
    if 147 <= i <= 150:
        return "marine mammal"
    if 300 <= i <= 326:
        return "insect"
    return "mammal"


def build_table(root, per_novel, per_breed, per_seen):
    from timm.data import ImageNetInfo

    from imagenet_gate import class_to_super
    info = ImageNetInfo()
    c2s = class_to_super()
    tr = pd.read_csv(os.path.join(root, "train_data.csv"))
    # ImageNet index of each training subclass, matched through the prompt text
    name_to_in = {info.index_to_description(i): i for i in range(1000)}
    sub_name = tr.description.str.extract(r"specifically a (.*), centered composition")[0]
    sub_in = {int(s): name_to_in[n] for s, n in zip(tr.subclass_index, sub_name)}
    sub_sup = tr.groupby("subclass_index").superclass_index.first().to_dict()
    train_in = set(sub_in.values())
    rows = []
    for i in range(398):
        name = info.index_to_description(i)
        if c2s[i] < 0:
            rows += [("novel_super", i, name, 3, 87, TEMPLATE.format(sup=novel_group(i), name=name), r) for r in range(per_novel)]
        elif i not in train_in:
            s = int(c2s[i])
            rows += [("new_breed", i, name, s, 87, TEMPLATE.format(sup=SUPER_WORD[s], name=name), r) for r in range(per_breed)]
    for sub, i in sorted(sub_in.items()):
        s = sub_sup[sub]
        name = info.index_to_description(i)
        rows += [("seen", i, name, s, sub, TEMPLATE.format(sup=SUPER_WORD[s], name=name), r) for r in range(per_seen)]
    df = pd.DataFrame(rows, columns=["group", "in_index", "name", "superclass_index", "subclass_index", "prompt", "rep"])
    df.insert(0, "image", [f"{k}.jpg" for k in range(len(df))])
    return df


def generate(a):
    from diffusers import AutoPipelineForText2Image
    df = build_table(a.root, a.per_novel, a.per_breed, a.per_seen)
    if a.limit:
        df = df.groupby("group").head(a.limit).reset_index(drop=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(TABLE, index=False)
    print(df.group.value_counts().to_dict())
    pipe = AutoPipelineForText2Image.from_pretrained(a.model, torch_dtype=torch.float16, variant="fp16").to(a.device)
    pipe.set_progress_bar_config(disable=True)
    t0 = time.time()
    todo = [r for r in df.itertuples() if not os.path.exists(os.path.join(OUT_DIR, r.image))]
    for b in range(0, len(todo), a.batch):
        chunk = todo[b:b + a.batch]
        gens = [torch.Generator("cpu").manual_seed(10_000 * r.in_index + r.rep) for r in chunk]
        ims = pipe(prompt=[r.prompt for r in chunk], num_inference_steps=1, guidance_scale=0.0, generator=gens).images
        for r, im in zip(chunk, ims):
            im.convert("RGB").resize((64, 64), Image.BICUBIC).save(os.path.join(OUT_DIR, r.image), quality=75)
        done = b + len(chunk)
        if done % (a.batch * 10) == 0 or done == len(todo):
            el = time.time() - t0
            print(f"{done}/{len(todo)}  {el / done:.2f}s/img  eta {el / done * (len(todo) - done) / 60:.1f} min", flush=True)


def features(a):
    """Everything the superclass rules need, for the synthetic images, saved as features/synth_*.pt."""
    import timm

    import clip_gate
    import data
    from imagenet_gate import MODELS
    from model import load_backbone
    df = pd.read_csv(TABLE)
    paths = [os.path.join(OUT_DIR, f) for f in df.image]
    dev = a.device

    def run(net, spec, flip=False, bs=64):
        tf = data.get_transform(spec)
        outs = []
        with torch.no_grad():
            for i in range(0, len(paths), bs):
                x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + bs]]).to(dev)
                if flip:
                    p_ = (net(x).float().softmax(1) + net(torch.flip(x, dims=[3])).float().softmax(1)) / 2
                    outs.append(p_.clamp_min(1e-12).log().cpu())
                else:
                    outs.append(net(x).float().cpu())
        return torch.cat(outs)

    out = {}
    for bb in ["dinov2", "supervised"]:            # frozen backbone features, as in extract_features.py
        net, spec = load_backbone(bb)
        out[bb] = run(net.to(dev).eval(), spec)
    for tag in ["supervised", "beitv2_l", "convnext_l"]:
        net = timm.create_model(MODELS[tag], pretrained=True).eval().to(dev)
        cfg = timm.data.resolve_model_data_config(net)
        spec = {"size": cfg["input_size"][-1], "mean": tuple(cfg["mean"]), "std": tuple(cfg["std"])}
        out[f"gate_{tag}"] = run(net, spec, flip=(tag != "supervised"))
        print("done", tag, flush=True)
    out["clipL14"] = clip_gate.embed_paths(paths, dev)
    out["table"] = df
    torch.save(out, "features/synth_all.pt")
    print("saved features/synth_all.pt", {k: tuple(v.shape) for k, v in out.items() if torch.is_tensor(v)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "features", "table"])
    ap.add_argument("--root", default="data")
    ap.add_argument("--model", default="stabilityai/sd-turbo")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--per_novel", type=int, default=6)
    ap.add_argument("--per_breed", type=int, default=6)
    ap.add_argument("--per_seen", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N rows per group")
    a = ap.parse_args()
    if a.cmd == "generate":
        generate(a)
    elif a.cmd == "features":
        features(a)
    else:
        print(build_table(a.root, a.per_novel, a.per_breed, a.per_seen).group.value_counts())
