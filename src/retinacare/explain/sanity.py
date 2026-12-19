"""Model-parameter randomisation test for Grad-CAM (Adebayo et al., 2018, "Sanity Checks for
Saliency Maps", NeurIPS).

Idea: an explanation that depends on what the model learned must change when the learned weights
are destroyed. We re-initialise the trained network cumulatively from the output layer towards the
input ("cascading randomisation") and compare each Grad-CAM map with the map of the trained model
for the same image and label. High similarity after randomisation means the map mostly reflects the
image (edges, the bright optic disc) rather than the learned weights: a failed check.

Similarity: Spearman rank correlation of the two maps (flattened). A map that is all zero has no
ranking; such pairs are counted and left out of the mean.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn

from .gradcam import GradCAM


def cascade_groups(model: nn.Module) -> list[tuple[str, list[nn.Module]]]:
    """Layer groups from the output towards the input. Each step randomises one more group."""
    if hasattr(model, "features") and hasattr(model.features, "denseblock4"):   # DenseNet121 wrapper
        f = model.features
        return [("classifier", [model.classifier]),
                ("+ dense block 4", [f.denseblock4, f.norm5]),
                ("+ dense block 3", [f.denseblock3, f.transition3]),
                ("+ dense block 2", [f.denseblock2, f.transition2]),
                ("+ block 1 and stem = all", [f.denseblock1, f.transition1, f.conv0, f.norm0])]
    if hasattr(model, "block3"):                                                # baseline CNN
        return [("classifier", [model.classifier]), ("+ block 3", [model.block3]),
                ("+ block 2", [model.block2]), ("+ block 1 = all", [model.block1])]
    raise ValueError("unknown architecture for cascading randomisation")


def _reinit(modules: list[nn.Module]) -> None:
    for top in modules:
        for m in top.modules():          # includes `top` itself
            if hasattr(m, "reset_parameters"):
                m.reset_parameters()     # conv/linear: default init; batch norm: weight 1, bias 0, running stats reset


def rank_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.ravel(a), np.ravel(b)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan
    return float(spearmanr(a, b).statistic)


def cascading_randomisation(model: nn.Module, images: list[torch.Tensor], label_indices: list[int],
                            seed: int = 0) -> dict:
    """Returns the maps per step and the similarity to the trained model's maps.

    images: preprocessed [1,3,H,W] tensors; label_indices: the label explained for each image
    (fixed from the trained model, so the same label is explained at every step).
    """
    trained = [GradCAM(model)(x, j)[0] for x, j in zip(images, label_indices)]
    work = copy.deepcopy(model).eval()
    torch.manual_seed(seed)
    steps = []
    for name, modules in cascade_groups(work):   # cumulative: earlier groups stay randomised
        _reinit(modules)
        maps = [GradCAM(work)(x, j)[0] for x, j in zip(images, label_indices)]
        sims = [rank_similarity(t, m) for t, m in zip(trained, maps)]
        valid = [s for s in sims if not math.isnan(s)]
        steps.append({"step": name, "maps": maps, "similarity": sims,
                      "mean_similarity": float(np.mean(valid)) if valid else math.nan,
                      "n_valid": len(valid), "n_all_zero": len(sims) - len(valid)})
    return {"trained_maps": trained, "steps": steps}
