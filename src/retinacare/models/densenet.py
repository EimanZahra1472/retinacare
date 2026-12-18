"""DenseNet121 for multi-label classification.

Why a wrapper instead of torchvision's DenseNet.forward: torchvision applies
`F.relu(features, inplace=True)` after `features`. An in-place op on a tensor
captured by a Grad-CAM hook can overwrite the stored activations or raise an
autograd error. Here we run `features`, then a separate, non-in-place
`nn.ReLU` module (`final_relu`, the Grad-CAM target), then pooling and the
classifier. tests/test_models.py checks the logits equal torchvision's own
forward pass.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import DenseNet121_Weights, densenet121


class DenseNet121MultiLabel(nn.Module):
    def __init__(self, num_labels: int, pretrained: bool = True) -> None:
        super().__init__()
        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = densenet121(weights=weights)
        self.features = backbone.features  # ends with norm5 (BatchNorm)
        self.final_relu = nn.ReLU(inplace=False)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(backbone.classifier.in_features, num_labels)  # 1024 -> K

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.final_relu(self.features(x))
        return self.classifier(torch.flatten(self.pool(f), 1))

    def gradcam_layer(self) -> nn.Module:
        return self.final_relu

    def backbone_parameters(self):
        return self.features.parameters()

    def head_parameters(self):
        return self.classifier.parameters()
