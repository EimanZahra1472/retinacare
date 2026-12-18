"""Model factory: every run builds its model from the config through here."""
from __future__ import annotations

from torch import nn

from .baseline_cnn import BaselineCNN
from .densenet import DenseNet121MultiLabel


def build_model(name: str, num_labels: int, pretrained: bool = False) -> nn.Module:
    if name == "baseline_cnn":
        return BaselineCNN(num_labels)
    if name == "densenet121":
        return DenseNet121MultiLabel(num_labels, pretrained=pretrained)
    raise ValueError(f"Unknown model name: {name}")


__all__ = ["BaselineCNN", "DenseNet121MultiLabel", "build_model"]
