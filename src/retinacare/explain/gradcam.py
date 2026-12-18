"""Grad-CAM (Selvaraju et al., 2017), written with plain PyTorch hooks.

For a chosen label c:
  1. Forward pass. A forward hook on the target layer stores its output A
     (the final conv feature map, [C, h, w]; 7x7 for DenseNet121) and
     registers a tensor hook to catch dL/dA on the backward pass.
  2. Backward from the LOGIT of label c (not the sigmoid score: the sigmoid
     saturates and would shrink gradients for confident predictions).
  3. Channel weights alpha_k = mean over (h, w) of dy_c/dA_k.
  4. cam = ReLU(sum_k alpha_k * A_k), upsampled to 224x224, scaled to [0, 1].
     If the map is all zero (no region increases the score), we return zeros
     instead of dividing by zero.

Interpretation: regions that influenced the model's score for that label.
NOT lesion locations and NOT evidence of disease.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else model.gradcam_layer()
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None

    def _forward_hook(self, module, inputs, output):
        self._activations = output
        output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self._gradients = grad

    def __call__(self, x: torch.Tensor, label_index: int) -> tuple[np.ndarray, float]:
        """x: [1,3,H,W] preprocessed image. Returns (cam [H,W] in [0,1], logit)."""
        if x.dim() != 4 or x.size(0) != 1:
            raise ValueError("Grad-CAM expects a single image batch [1,3,H,W]")
        self.model.eval()
        handle = self.target_layer.register_forward_hook(self._forward_hook)
        try:
            x = x.clone().requires_grad_(True)  # ensures a graph even if weights are frozen
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            score = logits[0, label_index]
            score.backward()
        finally:
            handle.remove()
        A = self._activations.detach()[0]      # [C,h,w]
        dA = self._gradients.detach()[0]       # [C,h,w]
        weights = dA.mean(dim=(1, 2))          # [C]
        cam = F.relu((weights[:, None, None] * A).sum(dim=0))
        cam = F.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam_max = cam.max()
        if cam_max <= 0 or not torch.isfinite(cam_max):
            cam = torch.zeros_like(cam)
        else:
            cam = cam / cam_max
        return cam.cpu().numpy().astype(np.float32), float(score.detach())


def overlay(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [H,W] map in [0,1] onto an RGB uint8 image with a jet-like colormap."""
    import matplotlib

    cmap = matplotlib.colormaps["jet"]
    heat = (cmap(cam)[..., :3] * 255).astype(np.float32)
    out = (1 - alpha) * image_rgb.astype(np.float32) + alpha * heat
    return out.clip(0, 255).astype(np.uint8)


def heatmap_rgb(cam: np.ndarray) -> np.ndarray:
    import matplotlib

    return (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
