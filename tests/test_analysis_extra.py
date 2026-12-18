"""Unit tests for the feature-distortion analysis and for the pure helper functions of the superclass-gate scripts
(no images, no model downloads)."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import distortion
import imagenet_gate
import knn_super


def test_cos_drift_zero_for_same_direction():
    z = torch.randn(50, 16)
    assert distortion.cos_drift(z, 3.0 * z) < 1e-6          # scaling is not drift
    assert abs(distortion.cos_drift(z, -z) - 2.0) < 1e-6


def test_linear_cka_ignores_rotation_but_not_noise():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(200, 12, generator=g)
    Q, _ = torch.linalg.qr(torch.randn(12, 12, generator=g))
    assert abs(distortion.linear_cka(X, 2.5 * X @ Q) - 1.0) < 1e-6
    assert distortion.linear_cka(X, torch.randn(200, 12, generator=g)) < 0.3


def test_fisher_ratio_grows_with_separation():
    g = torch.Generator().manual_seed(0)
    y = torch.arange(4).repeat_interleave(30)
    noise = torch.randn(120, 8, generator=g)
    means = torch.randn(4, 8, generator=g)
    close = distortion.fisher_ratio(noise + 0.5 * means[y], y)
    far = distortion.fisher_ratio(noise + 5.0 * means[y], y)
    assert far > 10 * close


def test_geometry_separates_seen_from_novel():
    """Seen val images sit on a trained centroid, novel ones don't -> positive gap, centroid AUROC near 1."""
    g = torch.Generator().manual_seed(0)
    C, d, n = 5, 32, 40
    means = 4 * torch.randn(C + 1, d, generator=g)
    y_true = torch.arange(C + 1).repeat_interleave(n)
    z = means[y_true] + torch.randn(len(y_true), d, generator=g)
    yb = y_true.clone()
    yb[y_true == C] = distortion.NOVEL_SUB                    # last class is held out
    is_val = (torch.arange(len(yb)) % 4 == 0) | (yb == distortion.NOVEL_SUB)
    r = distortion.geometry(z, is_val, yb)
    assert r["gap"] > 0 and r["margin_seen"] > 0
    assert r["auroc_centroid"] > 0.95


def test_imagenet_ranges_cover_expected_classes():
    c2s = imagenet_gate.class_to_super()
    assert c2s.shape == (1000,)
    assert int((c2s == 1).sum()) == 118                       # ImageNet dog breeds 151-268
    assert c2s[0] == -1 and c2s[999] == -1                    # tench (fish), toilet tissue
    assert c2s[151] == 1 and c2s[7] == 0 and c2s[33] == 2


def test_gate_scores_mass_is_a_probability():
    logits = torch.full((2, 1000), -20.0)
    logits[0, 200] = 20.0                                     # a dog class
    logits[1, 500] = 20.0                                     # not an animal of ours
    mass, per, top1 = imagenet_gate.gate_scores(logits)
    assert mass[0] > 0.99 and mass[1] < 0.01
    assert per.shape == (2, 3) and per[0].argmax() == 1
    assert top1.tolist() == [200, 500]
    assert torch.allclose(per.sum(1), mass)


def test_knn_score_is_one_for_bank_members_and_drops_with_k():
    g = torch.Generator().manual_seed(0)
    bank = torch.randn(30, 8, generator=g)
    s1 = knn_super.knn_score(bank[:5], bank, k=1)
    s5 = knn_super.knn_score(bank[:5], bank, k=5)
    assert torch.allclose(s1, torch.ones(5), atol=1e-5)
    assert (s5 < s1).all()


def test_cluster_consensus_majority():
    pytest.importorskip("sklearn")
    import cluster_vote
    a = (torch.tensor([0, 1, 3]), torch.tensor([5, 40, 87]))
    b = (torch.tensor([0, 1, 3]), torch.tensor([5, 41, 87]))
    c = (torch.tensor([0, 2, 3]), torch.tensor([6, 70, 87]))
    sp, bp = cluster_vote.consensus([a, b, c])
    assert sp.tolist() == [0, 1, 3]
    assert bp[0] == 5 and bp[2] == 87
    assert bp[1] in (40, 41)                                  # the superclass-2 vote must not win
