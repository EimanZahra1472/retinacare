"""Bootstrap 95% confidence intervals over test images.

Each resample draws N test images with replacement and recomputes the metric.
For a comparison between two models, both are scored on the SAME resamples,
so the interval of the difference accounts for the paired design. Labels that
have no positives in a resample are dropped from that resample's macro mean
(NaN-aware), as in the main metrics. Metric names can be any key of
metrics.summarize or multilabel.example_based.
"""
from __future__ import annotations

import numpy as np

from .metrics import summarize
from .multilabel import example_based


def bootstrap_ci(y: np.ndarray, scores: dict[str, np.ndarray], thresholds: dict[str, np.ndarray],
                 metrics: list[str], n_boot: int = 1000, seed: int = 0,
                 diff_pairs: list[tuple[str, str]] = (), min_support: int = 1) -> dict:
    """Percentile CIs for each model and metric, plus paired differences (b - a)."""
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    samples: dict[str, dict[str, list[float]]] = {m: {k: [] for k in metrics} for m in scores}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        for name, s in scores.items():
            sb = s[idx]
            summ = summarize(yb, sb, thresholds[name], min_support=min_support)
            # image-level (P10) metrics on the same resample: sample_f1, hamming_loss, exact_match, ...
            summ.update(example_based(yb, (sb >= thresholds[name]).astype(np.int64)))
            for k in metrics:
                samples[name][k].append(summ[k])

    def ci(vals):
        a = np.asarray(vals, dtype=np.float64)
        a = a[~np.isnan(a)]
        if len(a) == 0:
            return {"low": None, "high": None, "n_valid": 0}
        return {"low": float(np.percentile(a, 2.5)), "high": float(np.percentile(a, 97.5)), "n_valid": int(len(a))}

    out = {"n_boot": n_boot, "seed": seed, "models": {}, "differences": {}}
    for name in scores:
        out["models"][name] = {k: ci(samples[name][k]) for k in metrics}
    for a, b in diff_pairs:
        out["differences"][f"{b} - {a}"] = {
            k: ci(np.asarray(samples[b][k]) - np.asarray(samples[a][k])) for k in metrics}
    return out
