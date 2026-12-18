"""Iteration 2: a LEARNED superclass gate (outlier exposure, Hendrycks et al. 2019).

Instead of a fixed rule on one signal (v4: ImageNet mass < 0.5; v5: BEiT mass < 0.5 with a kNN tiebreaker), train a
small logistic regression "known superclass vs novel" on 4 signals per image:

    x = [logit m_beit, logit m_convnext, logit m_vitb, s_knn]
      m_*   = probability an ImageNet-1k classifier puts on bird/dog/reptile classes (imagenet_gate.py)
      s_knn = DINOv2 cosine similarity to the 10th-nearest training image

Training data (no test labels, no knowledge of what the test's novel classes are):
    known  = our 6,288 training images + CIFAR-100 reptile classes (5)
    novel  = CIFAR-100's other 95 classes (generic outside images, see imagenet_gate.CIFAR_REPTILES)
For training images, s_knn is computed against training images of OTHER subclasses only, so every known example looks
like a new breed (most known test images are new breeds). Test / CIFAR images use the whole training set as the bank.

Evaluation: 5-fold cross-validation where each fold holds out whole CIFAR classes (and one CIFAR reptile class), so
"novel caught" measures generalization to kinds of outside images the gate never saw.

    python learned_gate.py --out .        # writes features/learned_gate.pt (out-of-fold train mask + test mask)
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from imagenet_gate import cifar_path, class_to_super, gate_path

GATES = ["beitv2_l", "convnext_l", "supervised"]


def knn_sim(q, bank, k=10, exclude=None):
    """Cosine similarity to the k-th nearest bank row. exclude: (Nq, Nbank) bool mask of rows that may not be used."""
    q, bank = F.normalize(q, dim=1), F.normalize(bank, dim=1)
    out = []
    for i in range(0, len(q), 1024):
        s = q[i:i + 1024] @ bank.T
        if exclude is not None:
            s = s.masked_fill(exclude[i:i + 1024], -2.0)
        out.append(s.topk(k, dim=1).values[:, -1])
    return torch.cat(out)


def logit(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return torch.log(p / (1 - p))


def build_features(out, k=10):
    kn = class_to_super() >= 0
    mass = lambda lg: lg.float().softmax(1)[:, kn].sum(1)
    X = {"train": [], "test": [], "cifar": []}
    for t in GATES:
        X["train"].append(logit(mass(torch.load(gate_path(out, "train", t), weights_only=False)["logits"])))
        X["test"].append(logit(mass(torch.load(gate_path(out, "test", t), weights_only=False)["logits"])))
        X["cifar"].append(logit(mass(torch.load(cifar_path(out, t), weights_only=False)["logits"])))
    ftr = torch.load(os.path.join(out, "features", "dinov2_train.pt"), weights_only=False)
    fte = torch.load(os.path.join(out, "features", "dinov2_test.pt"), weights_only=False)
    cf = torch.load(cifar_path(out, "dinov2_feat"), weights_only=False)
    same_sub = ftr["y_sub"].unsqueeze(1) == ftr["y_sub"].unsqueeze(0)          # (N, N): exclude own subclass (and self)
    X["train"].append(knn_sim(ftr["z"], ftr["z"], k, exclude=same_sub))
    X["test"].append(knn_sim(fte["z"], ftr["z"], k))
    X["cifar"].append(knn_sim(cf["z"], ftr["z"], k))
    X = {s: torch.stack(v, 1).numpy() for s, v in X.items()}
    return X, cf["y"].numpy(), cf["known_super"].numpy(), cf["classes"]


def fit(Xk, Xn):
    X = np.concatenate([Xk, Xn])
    y = np.concatenate([np.zeros(len(Xk)), np.ones(len(Xn))])            # 1 = novel
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000).fit(sc.transform(X), y)
    return lambda Z: clf.predict_proba(sc.transform(Z))[:, 1], sc, clf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.5, help="novel iff P(novel) > threshold")
    a = ap.parse_args()

    X, cy, cknown, classes = build_features(a.out)
    rng = np.random.default_rng(a.seed)
    novel_classes = np.array([c for c in range(100) if not cknown[cy == c].any()])
    rept_classes = np.array([c for c in range(100) if cknown[cy == c].any()])
    cls_fold = {}
    for i, c in enumerate(rng.permutation(novel_classes)):
        cls_fold[c] = i % a.folds
    for i, c in enumerate(rng.permutation(rept_classes)):
        cls_fold[c] = i % a.folds
    cfold = np.array([cls_fold[c] for c in cy])
    tfold = rng.permutation(len(X["train"])) % a.folds

    # out-of-fold P(novel) for training images and CIFAR images
    p_tr, p_cf = np.zeros(len(X["train"])), np.zeros(len(cy))
    for f in range(a.folds):
        known = np.concatenate([X["train"][tfold != f], X["cifar"][(cfold != f) & cknown]])
        novel = X["cifar"][(cfold != f) & ~cknown]
        predict, _, _ = fit(known, novel)
        p_tr[tfold == f] = predict(X["train"][tfold == f])
        p_cf[cfold == f] = predict(X["cifar"][cfold == f])
    thr = a.threshold
    print(f"Cross-validated (held-out CIFAR classes), novel iff P(novel) > {thr}:")
    print(f"  training images wrongly rejected: {100 * (p_tr > thr).mean():.2f}%")
    print(f"  CIFAR novel caught:               {100 * (p_cf[~cknown] > thr).mean():.1f}%")
    print(f"  CIFAR reptiles kept:              {100 * (p_cf[cknown] <= thr).mean():.1f}%")

    # final gate on everything, applied to test
    predict, sc, clf = fit(np.concatenate([X["train"], X["cifar"][cknown]]), X["cifar"][~cknown])
    p_te = predict(X["test"])
    names = ["logit m_beit", "logit m_convnext", "logit m_vitb", "kNN sim"]
    print("  weights (standardized; negative = evidence for KNOWN):",
          ", ".join(f"{n} {w:+.2f}" for n, w in zip(names, clf.coef_[0])))
    print(f"  test labeled novel: {100 * (p_te > thr).mean():.2f}%")
    path = os.path.join(a.out, "features", "learned_gate.pt")
    torch.save({"p_novel_train_oof": torch.tensor(p_tr), "p_novel_test": torch.tensor(p_te), "threshold": thr,
                "p_novel_cifar_oof": torch.tensor(p_cf), "weights": dict(zip(names, clf.coef_[0].tolist()))}, path)
    print("saved", path)


if __name__ == "__main__":
    main()
