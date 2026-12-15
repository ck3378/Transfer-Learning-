"""Training: linear probing (LP) on cached features, and fine-tuning (FT / LP-FT) of the whole network on images.

Loss (both): L = CE(super_logits, y_super) + lambda * CE(sub_logits, y_sub)

FT vs LP-FT (Kumar et al. 2022): both update every weight. The only difference is where the heads START.
  FT    heads start random. Early gradients through random heads are large and point in arbitrary directions, so
        they distort the pretrained features before the heads have learned anything ("feature distortion").
  LP-FT heads start at the LP solution, so the first FT steps only make small corrections and the pretrained
        features (which carry the out-of-distribution / novel-class knowledge) are better preserved.
"""
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model import Heads, set_backbone_trainable


def train_linear_probe(z, y_super, y_sub, cfg):
    """Train only the two linear heads on fixed features z (N, 768). Returns (heads, history)."""
    torch.manual_seed(cfg["seed"])
    heads = Heads(z.shape[1])
    heads.set_standardization(z)
    opt = torch.optim.AdamW(heads.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    n = len(z)
    history = []
    for epoch in range(cfg["epochs"]):
        perm = torch.randperm(n)                    # reshuffle each epoch
        total = 0.0
        for start in range(0, n, cfg["batch_size"]):
            idx = perm[start:start + cfg["batch_size"]]
            sup_logits, sub_logits = heads(z[idx])
            loss = F.cross_entropy(sup_logits, y_super[idx]) + cfg["lam"] * F.cross_entropy(sub_logits, y_sub[idx])
            opt.zero_grad()   # clear gradients left over from the previous step
            loss.backward()   # compute d(loss)/d(weights)
            opt.step()        # update weights
            total += loss.item() * len(idx)
        history.append(total / n)                   # mean loss per example (the starter divided by the wrong count)
    return heads, history


def _cosine_with_warmup(opt, total_steps, warmup_steps):
    """lr multiplier: linear 0 -> 1 over warmup, then cosine 1 -> 0. Warmup matters most for plain FT, where
    random heads would otherwise send large gradients into the pretrained backbone on step 1."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def finetune(model, train_ds, cfg, ckpt_path, device):
    """Fine-tune backbone + heads on images. model = DualHeadModel whose heads are already initialized
    (random for FT, LP solution for LP-FT) and whose standardization buffers are set.

    Two learning rates (param groups): the backbone is already good, so it moves slowly (cfg["ft_lr_backbone"],
    ~1e-5); the heads move fast (cfg["ft_lr_heads"], ~1e-3).

    Saves a checkpoint to ckpt_path after every epoch and resumes from it if it exists, because Colab can
    disconnect mid-run. Returns per-epoch mean loss history.
    """
    torch.manual_seed(cfg["seed"])
    model.to(device)
    set_backbone_trainable(model, True)
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": cfg["ft_lr_backbone"]},
        {"params": model.heads.parameters(), "lr": cfg["ft_lr_heads"]},
    ], weight_decay=cfg["ft_weight_decay"])
    loader = DataLoader(train_ds, batch_size=cfg["ft_batch_size"], shuffle=True, drop_last=len(train_ds) > cfg["ft_batch_size"],
                        num_workers=cfg.get("num_workers", 2), pin_memory=(device == "cuda"))
    total_steps = cfg["ft_epochs"] * len(loader)
    sched = _cosine_with_warmup(opt, total_steps, warmup_steps=min(len(loader), total_steps // 10 + 1))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)   # fp16 needs loss scaling to avoid underflow

    start_epoch, history = 0, []
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]), scaler.load_state_dict(ck["scaler"])
        start_epoch, history = ck["epoch"] + 1, ck["history"]
        print(f"Resumed from {ckpt_path} at epoch {start_epoch}")

    for epoch in range(start_epoch, cfg["ft_epochs"]):
        model.train()
        total, n = 0.0, 0
        for i, (x, y_sup, y_sub) in enumerate(loader):
            x, y_sup, y_sub = x.to(device), y_sup.to(device), y_sub.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                sup_logits, sub_logits, _ = model(x)
                loss = F.cross_entropy(sup_logits.float(), y_sup) + cfg["lam"] * F.cross_entropy(sub_logits.float(), y_sub)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # guards the backbone against rare huge steps
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(x)
            n += len(x)
            if i % 20 == 0:
                print(f"  epoch {epoch + 1}/{cfg['ft_epochs']} step {i + 1}/{len(loader)} loss {loss.item():.4f}")
        history.append(total / max(n, 1))
        print(f"epoch {epoch + 1}: mean loss {history[-1]:.4f}")
        if ckpt_path:
            os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
            tmp = ckpt_path + ".tmp"   # write then rename, so a disconnect mid-save can't corrupt the checkpoint
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch, "history": history}, tmp)
            os.replace(tmp, ckpt_path)
    model.eval()
    return history
