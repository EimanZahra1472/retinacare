import numpy as np
import torch
from torch import nn

from retinacare.losses import FocalLoss, compute_pos_weight


def test_focal_gamma0_equals_bce():
    torch.manual_seed(0)
    logits = torch.randn(16, 45) * 3
    targets = (torch.rand(16, 45) > 0.8).float()
    bce = nn.BCEWithLogitsLoss()(logits, targets)
    focal = FocalLoss(gamma=0.0, alpha=None)(logits, targets)
    assert torch.allclose(bce, focal, atol=1e-6)


def test_focal_is_stable_for_extreme_logits():
    logits = torch.tensor([[1000.0, -1000.0, 50.0, -50.0]])
    targets = torch.tensor([[0.0, 1.0, 1.0, 0.0]])
    loss = FocalLoss(gamma=2.0)(logits, targets)
    assert torch.isfinite(loss)


def test_focal_downweights_easy_examples():
    easy = FocalLoss(gamma=2.0)(torch.tensor([[5.0]]), torch.tensor([[1.0]]))
    bce_easy = nn.BCEWithLogitsLoss()(torch.tensor([[5.0]]), torch.tensor([[1.0]]))
    assert easy < bce_easy


def test_pos_weight_zero_positives_cap_and_sqrt():
    y = np.zeros((100, 3))
    y[:50, 0] = 1    # ratio 1 -> sqrt 1
    y[:1, 1] = 1     # ratio 99 -> sqrt 9.95
    # label 2: zero positives -> 1.0
    w = compute_pos_weight(y, mode="sqrt", cap=10.0)
    assert torch.allclose(w, torch.tensor([1.0, 99 ** 0.5, 1.0]), atol=1e-5)
    w_capped = compute_pos_weight(y, mode="raw", cap=10.0)
    assert w_capped[1] == 10.0 and w_capped[2] == 1.0
