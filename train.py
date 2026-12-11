"""Training. Minimal version: linear probing (LP) on cached features. FT / LP-FT get added here next.

Loss: L = CE(super_logits, y_super) + lambda * CE(sub_logits, y_sub)
"""
import torch
import torch.nn.functional as F

from model import Heads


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
