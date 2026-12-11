"""Novelty scores, temperature scaling, thresholds, metrics.  Owner: Teammate 2 (Charvi).

Metrics must mirror the leaderboard's definitions (see reference/simple_cnn_demo.ipynb, last cell):
  - "seen" superclass accuracy INCLUDES images of a novel subclass within a known superclass.
  - "unseen" subclass accuracy includes both novel-sub-in-known-super and novel-super images.
"""


def novelty_scores(super_logits, sub_logits, z, centroids) -> dict:
    """Return {"msp": ..., "energy": ..., "centroid": ...} per image, at both levels."""
    raise NotImplementedError


def predict_with_rejection(super_logits, sub_logits, scores, tau_super, tau_sub):
    """Two-level rule: super novel -> sub novel too; else check sub threshold. Returns (super_pred, sub_pred)."""
    raise NotImplementedError


def metrics(super_pred, sub_pred, y_super, y_sub) -> dict:
    """Overall/seen/unseen accuracy for super and sub, matching the leaderboard."""
    raise NotImplementedError
