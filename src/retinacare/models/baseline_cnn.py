"""Baseline CNN: the CS320 "Common Suggested Baseline Model" (course project
document, p.2), as also agreed in the proposal (section 4).

3 x [Conv2D 3x3, padding 1 -> ReLU -> MaxPool 2x2] with 32, 64, 128 filters,
global average pooling, one linear layer with K logits.
No BatchNorm, no dropout, random initialisation (PyTorch defaults).
padding=1 is taken from the course document (the proposal's table omits it);
it keeps the spatial size before each pool (224 -> 112 -> 56 -> 28).
"""
from __future__ import annotations

import torch
from torch import nn


class BaselineCNN(nn.Module):
    def __init__(self, num_labels: int, in_channels: int = 3) -> None:
        super().__init__()
        self.block1 = self._block(in_channels, 32)
        self.block2 = self._block(32, 64)
        self.block3 = self._block(64, 128)
        self.pool = nn.AdaptiveAvgPool2d(1)  # global average pooling
        self.classifier = nn.Linear(128, num_labels)

    @staticmethod
    def _block(c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block3(self.block2(self.block1(x)))
        x = torch.flatten(self.pool(x), 1)
        return self.classifier(x)  # raw logits: sigmoid only at evaluation/inference

    def gradcam_layer(self) -> nn.Module:
        """Last ReLU before the final pooling: the last conv feature map."""
        return self.block3[1]
