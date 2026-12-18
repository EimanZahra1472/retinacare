"""Losses for multi-label classification. All take raw logits.

- BCE:           nn.BCEWithLogitsLoss (sigmoid + BCE fused, numerically stable).
- Weighted BCE:  same, with `pos_weight` per label computed from TRAIN labels only.
- Focal:         sigmoid focal loss (Lin et al., 2017), multi-label version.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def compute_pos_weight(train_labels: np.ndarray, mode: str = "sqrt", cap: float = 10.0) -> torch.Tensor:
    """Per-label positive weight from the training label matrix [N, K].

    Raw neg/pos ratios are huge for rare labels (e.g. 1 positive in 1,920
    images gives 1919), which would make the loss dominated by a few images
    and produce unstable gradients. We therefore take the square root of the
    ratio and cap it (`mode="sqrt"`, cap 10). Labels with zero training
    positives get weight 1.0: there is nothing to up-weight, and a division
    by zero would give inf.
    """
    y = np.asarray(train_labels, dtype=np.float64)
    pos = y.sum(axis=0)
    neg = y.shape[0] - pos
    ratio = np.ones_like(pos)
    has_pos = pos > 0
    ratio[has_pos] = neg[has_pos] / pos[has_pos]
    if mode == "sqrt":
        w = np.sqrt(ratio)
    elif mode == "raw":
        w = ratio
    else:
        raise ValueError(f"Unknown pos_weight mode: {mode}")
    w = np.minimum(w, cap)
    w[~has_pos] = 1.0
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-label sigmoid focal loss.

    loss = alpha_t * (1 - p_t)^gamma * BCE(logit, target)
    BCE is computed with `binary_cross_entropy_with_logits` (log-sum-exp form,
    stable for large |logits|), and p_t = exp(-BCE) is the model's probability
    of the true class. With gamma=0 and alpha=None this is exactly BCE
    (tested in tests/test_losses.py).
    alpha defaults to None: the detection default of 0.25 down-weights
    positives, which is the opposite of what rare labels need.
    """

    def __init__(self, gamma: float = 2.0, alpha: float | None = None) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.to(logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p_t = torch.exp(-bce)
        loss = (1.0 - p_t) ** self.gamma * bce
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
            loss = alpha_t * loss
        return loss.mean()


def build_loss(cfg: dict, train_labels: np.ndarray) -> nn.Module:
    name = cfg["name"]
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "weighted_bce":
        pw = compute_pos_weight(train_labels, mode=cfg.get("pos_weight_mode", "sqrt"),
                                cap=float(cfg.get("pos_weight_cap", 10.0)))
        return nn.BCEWithLogitsLoss(pos_weight=pw)
    if name == "focal":
        return FocalLoss(gamma=float(cfg.get("gamma", 2.0)), alpha=cfg.get("alpha"))
    raise ValueError(f"Unknown loss: {name}")
