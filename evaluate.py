"""Metrics. Minimal version: argmax predictions + leaderboard-style accuracy + cross-entropy.

Novelty scores, rejection thresholds, and temperature scaling get added here next.

Leaderboard definitions (reference/simple_cnn_demo.ipynb, last cell):
  super seen   = images whose true superclass is known (INCLUDES novel subclasses of known superclasses)
  super unseen = images whose true superclass is novel
  sub seen     = known superclass AND known subclass
  sub unseen   = true subclass is novel (includes all novel-superclass images)
"""
import torch
import torch.nn.functional as F

from data import NOVEL_SUB, NOVEL_SUPER, SUPER_NAMES


def _acc(pred, y, mask):
    n = int(mask.sum())
    return None if n == 0 else round(100.0 * (pred[mask] == y[mask]).float().mean().item(), 2)


def leaderboard_metrics(super_pred, sub_pred, y_super, y_sub):
    """Accuracies (%) exactly as the leaderboard computes them. None = no images in that group."""
    everyone = torch.ones_like(y_super, dtype=torch.bool)
    seen_super = y_super != NOVEL_SUPER
    return {
        "super_overall": _acc(super_pred, y_super, everyone),
        "super_seen": _acc(super_pred, y_super, seen_super),
        "super_unseen": _acc(super_pred, y_super, ~seen_super),
        "sub_overall": _acc(sub_pred, y_sub, everyone),
        "sub_seen": _acc(sub_pred, y_sub, seen_super & (y_sub != NOVEL_SUB)),
        "sub_unseen": _acc(sub_pred, y_sub, y_sub == NOVEL_SUB),
    }


def per_superclass(super_pred, sub_pred, y_super, y_sub):
    """Super and sub accuracy broken down by true superclass (bird / dog / reptile)."""
    return {name: {"n": int((y_super == k).sum()),
                   "super_acc": _acc(super_pred, y_super, y_super == k),
                   "sub_acc": _acc(sub_pred, y_sub, y_super == k)}
            for k, name in enumerate(SUPER_NAMES)}


def known_class_ce(super_logits, sub_logits, y_super, y_sub):
    """Mean cross-entropy over images with known labels. Not the leaderboard CE (which uses hard labels and
    includes novel); this measures how well-calibrated the probabilities are on seen classes."""
    m = (y_super != NOVEL_SUPER) & (y_sub != NOVEL_SUB)
    return {"ce_super": round(F.cross_entropy(super_logits[m], y_super[m]).item(), 4),
            "ce_sub": round(F.cross_entropy(sub_logits[m], y_sub[m]).item(), 4)}


@torch.no_grad()
def evaluate_heads(heads, z, y_super, y_sub):
    """Argmax baseline: can never output 'novel' (that's what rejection will fix)."""
    super_logits, sub_logits = heads(z)
    super_pred, sub_pred = super_logits.argmax(1), sub_logits.argmax(1)
    return {**leaderboard_metrics(super_pred, sub_pred, y_super, y_sub),
            **known_class_ce(super_logits, sub_logits, y_super, y_sub),
            "per_superclass": per_superclass(super_pred, sub_pred, y_super, y_sub)}
