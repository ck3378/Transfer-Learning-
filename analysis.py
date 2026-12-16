"""Two evaluations from the proposal ("Evaluation & Analysis") that the heads-based metrics in evaluate.py don't cover.

1. Nearest-centroid prototype classification of the held-out (novel) subclasses
   ---------------------------------------------------------------------------
   The heads can only say "novel" for a held-out subclass; they can't tell two novel subclasses apart. To measure
   whether the *embedding* still separates fine-grained classes it was never trained on, we do few-shot
   nearest-centroid classification inside the held-out subclasses only:

       mu_c = normalize( mean_{i in support(c)} zhat_i ),        y_hat(x) = argmax_c  cos(zhat(x), mu_c)

   where zhat = (z - m) / s is z standardized with the mean/std of this model's *training* features, and the support
   set is k randomly drawn images per novel subclass (k in {1, 5}); the rest are queries. Averaged over episodes.
   No head is involved, so LP vs FT vs WiSE-FT differences here are differences in the backbone's features alone
   (that is what "isolating feature distortion from fine-grained separability" means in the proposal):
   FT can raise seen accuracy while making the features *worse* for classes it didn't train on.
   The same rule with centroids from the full training set is also reported for the seen val images
   (`seen_ncm_acc`), as a head-free counterpart of seen subclass accuracy.

2. Shifted class priors (label shift)
   ----------------------------------
   Train and test class proportions differ. Under pure label shift p(x | y) is unchanged, so we simulate it by
   resampling the seen val images with subclass proportions pi ~ Dirichlet(a * 1) (a = 0.5: strongly skewed) and
   report subclass accuracy of
     - argmax of the trained head (implicitly assumes the training priors), and
     - EM prior adaptation (Saerens et al. 2002): re-estimate the test priors pi_hat from the unlabeled shifted set,
           p_new(c | x)  proportional to  p(c | x) * pi_hat_c / pi_train_c,     pi_hat_c = mean_x p_new(c | x)
       iterated to convergence, using temperature-scaled probabilities (EM needs calibrated p(c | x)).
   Reported as mean and worst case over the draws, plus the uniform-prior (balanced) accuracy.
"""
import numpy as np
import torch
import torch.nn.functional as F

import data
from evaluate import fit_temperature


@torch.no_grad()
def prototype_accuracy(z_tr, z_q, y_q, shots=(1, 5), episodes=50, seed=0):
    """Few-shot nearest-centroid accuracy among the classes present in y_q (the held-out subclasses).
    z_tr only supplies the standardization statistics. Returns {f"{k}shot": acc in %, ...}."""
    m, s = z_tr.mean(0), z_tr.std(0) + 1e-6
    zq = F.normalize((z_q - m) / s, dim=1)
    classes = torch.unique(y_q)
    rng = np.random.default_rng(seed)
    out = {"n_classes": int(len(classes)), "n_images": int(len(y_q))}
    if len(classes) < 2:
        return out
    for k in shots:
        accs = []
        for _ in range(episodes):
            support, query = [], []
            for c in classes.tolist():
                idx = np.flatnonzero((y_q == c).numpy())
                if len(idx) <= k:
                    continue
                rng.shuffle(idx)
                support.append((c, idx[:k]))
                query.extend(idx[k:].tolist())
            if len(support) < 2:
                break
            cls = torch.tensor([c for c, _ in support])
            mu = F.normalize(torch.stack([zq[torch.as_tensor(i)].mean(0) for _, i in support]), dim=1)
            q = torch.as_tensor(query)
            q = q[torch.isin(y_q[q], cls)]
            pred = cls[(zq[q] @ mu.T).argmax(1)]
            accs.append(float((pred == y_q[q]).float().mean()))
        out[f"{k}shot"] = round(100 * float(np.mean(accs)), 2) if accs else None
    return out


@torch.no_grad()
def seen_ncm_accuracy(z_tr, y_tr, z_q, y_q):
    """Nearest-class-mean accuracy for seen classes, centroids from all training images of each class."""
    m, s = z_tr.mean(0), z_tr.std(0) + 1e-6
    ztr, zq = F.normalize((z_tr - m) / s, dim=1), F.normalize((z_q - m) / s, dim=1)
    classes = torch.unique(y_tr)
    mu = F.normalize(torch.stack([ztr[y_tr == c].mean(0) for c in classes]), dim=1)
    pred = classes[(zq @ mu.T).argmax(1)]
    return round(100 * float((pred == y_q).float().mean()), 2)


def em_prior_adaptation(probs, train_prior, iters=100, tol=1e-6):
    """Saerens, Latinne & Decaestecker (2002). probs: (N, C) calibrated p_train(c | x). Returns adapted probs."""
    prior = train_prior.clone()
    for _ in range(iters):
        w = probs * (prior / train_prior)
        w = w / w.sum(1, keepdim=True)
        new = w.mean(0)
        if (new - prior).abs().max() < tol:
            prior = new
            break
        prior = new
    w = probs * (prior / train_prior)
    return w / w.sum(1, keepdim=True)


@torch.no_grad()
def prior_shift_eval(sub_logits_val, y_val, y_train, n_classes=data.N_SUB, draws=50, dirichlet_a=0.5, n=1000, seed=0):
    """Subclass accuracy on seen val images resampled under random label shift; argmax vs EM-adapted."""
    if len(y_val) == 0:
        return {}
    # Restrict to classes the head was trained on: a held-out class has (near-)zero training prior, so the EM
    # ratio pi_hat / pi_train for it would explode on any stray probability mass.
    counts = torch.bincount(y_train, minlength=n_classes).float()
    trained = counts > 0
    logits = sub_logits_val.masked_fill(~trained, float("-inf"))
    T = fit_temperature(logits[:, trained], torch.cumsum(trained.long(), 0)[y_val] - 1)
    probs = F.softmax(logits / T, dim=1)[:, trained]
    train_prior = counts[trained] / counts.sum()
    remap = torch.cumsum(trained.long(), 0) - 1          # original class id -> column among trained classes
    present = torch.unique(y_val)
    correct = (sub_logits_val.argmax(1) == y_val).float()
    per_class = torch.stack([correct[y_val == c].mean() for c in present])
    rng = np.random.default_rng(seed)
    base, adapted = [], []
    for _ in range(draws):
        pi = rng.dirichlet(np.full(len(present), dirichlet_a))
        cls = rng.choice(len(present), size=n, p=pi)
        idx = np.array([rng.choice(np.flatnonzero((y_val == present[c]).numpy())) for c in cls])
        idx = torch.as_tensor(idx)
        base.append(float(correct[idx].mean()))
        p_new = em_prior_adaptation(probs[idx], train_prior)
        adapted.append(float((p_new.argmax(1) == remap[y_val[idx]]).float().mean()))
    pct = lambda v: round(100 * float(v), 2)
    return {"T": round(T, 3), "dirichlet_a": dirichlet_a, "draws": draws,
            "balanced_acc": pct(per_class.mean()), "worst_class_acc": pct(per_class.min()),
            "shifted_acc_mean": pct(np.mean(base)), "shifted_acc_worst": pct(np.min(base)),
            "em_acc_mean": pct(np.mean(adapted)), "em_acc_worst": pct(np.min(adapted))}


@torch.no_grad()
def extra_metrics(heads, feats, split, seed=0):
    """Everything above for one model. feats = feature file of that model (its own backbone); split = data split.
    Uses the original subclass labels of held-out classes (feats['y_sub']) for the prototype evaluation."""
    names = feats["names"]
    val_names = set(split["val"])
    is_val = torch.tensor([n in val_names for n in names])
    _, yb = data.apply_split_labels(names, feats["y_super"], feats["y_sub"], split)
    z, y_orig = feats["z"], feats["y_sub"]
    tr = ~is_val
    novel_val = is_val & (yb == data.NOVEL_SUB)
    seen_val = is_val & (yb != data.NOVEL_SUB)
    heads.eval()
    _, sub_l = heads(z[seen_val])
    return {
        "prototype_novel_sub": prototype_accuracy(z[tr], z[novel_val], y_orig[novel_val], seed=seed),
        "seen_ncm_acc": seen_ncm_accuracy(z[tr], yb[tr], z[seen_val], yb[seen_val]) if seen_val.any() else None,
        "prior_shift": prior_shift_eval(sub_l, yb[seen_val], yb[tr], seed=seed),
    }
