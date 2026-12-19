"""Weight-randomisation check for Grad-CAM, on a small random baseline CNN (no real data)."""
import math

import numpy as np
import torch

from retinacare.explain.sanity import cascade_groups, cascading_randomisation, rank_similarity
from retinacare.models import build_model


def test_rank_similarity_basic_cases():
    a = np.arange(16, dtype=float).reshape(4, 4)
    assert rank_similarity(a, a) == 1.0
    assert rank_similarity(a, -a) == -1.0
    assert math.isnan(rank_similarity(a, np.zeros_like(a)))      # empty map has no ranking


def test_cascade_is_cumulative_and_leaves_the_trained_model_untouched():
    torch.manual_seed(0)
    model = build_model("baseline_cnn", 3).eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    xs = [torch.randn(1, 3, 64, 64) for _ in range(3)]
    res = cascading_randomisation(model, xs, [0, 1, 2], seed=0)
    assert [s["step"] for s in res["steps"]] == [n for n, _ in cascade_groups(model)]
    for s in res["steps"]:
        assert len(s["maps"]) == 3 and s["n_valid"] + s["n_all_zero"] == 3
        for m in s["maps"]:
            assert m.shape == (64, 64) and m.min() >= 0 and m.max() <= 1
    after = model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)    # original weights unchanged


def test_identical_weights_give_similarity_one():
    torch.manual_seed(1)
    model = build_model("baseline_cnn", 2).eval()
    xs = [torch.randn(1, 3, 64, 64)]
    from retinacare.explain.gradcam import GradCAM
    a, _ = GradCAM(model)(xs[0], 0)
    b, _ = GradCAM(model)(xs[0], 0)
    if np.ptp(a) > 0:
        assert rank_similarity(a, b) > 0.999
