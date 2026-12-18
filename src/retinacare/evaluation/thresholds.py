"""Decision thresholds, tuned on the VALIDATION split only.

- Labels with >= `min_val_positives` val positives get their own threshold,
  chosen to maximise that label's F1 on val.
- Labels with fewer val positives would get a threshold fitted to 1-4 images,
  which is noise. They share ONE threshold, chosen to maximise the pooled
  (micro) F1 over all of those labels together on val.
Ties are broken towards the lower threshold (first maximum on the grid).
"""
from __future__ import annotations

import numpy as np

GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


def _f1(tp: int, fp: int, fn: int) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else 0.0


def best_threshold_single(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    best_t, best_f = 0.5, -1.0
    for t in GRID:
        p = s >= t
        f = _f1(int((p & (y == 1)).sum()), int((p & (y == 0)).sum()), int((~p & (y == 1)).sum()))
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t, best_f


def best_threshold_shared(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    """Single threshold for a block of labels [N, k], maximising pooled F1."""
    return best_threshold_single(y.reshape(-1), s.reshape(-1))


def tune_thresholds(y_val: np.ndarray, s_val: np.ndarray, label_names: list[str],
                    min_val_positives: int = 5) -> dict:
    y = np.asarray(y_val).astype(np.int64)
    s = np.asarray(s_val, dtype=np.float64)
    k = y.shape[1]
    support = y.sum(axis=0)
    own = support >= min_val_positives
    thresholds = np.full(k, np.nan)
    per_label = []
    for j in np.where(own)[0]:
        t, f = best_threshold_single(y[:, j], s[:, j])
        thresholds[j] = t
        per_label.append((j, t, f))
    shared_idx = np.where(~own)[0]
    if len(shared_idx):
        shared_t, shared_f = best_threshold_shared(y[:, shared_idx], s[:, shared_idx])
    else:
        shared_t, shared_f = 0.5, float("nan")
    thresholds[shared_idx] = shared_t
    return {
        "source": "validation split only",
        "min_val_positives": int(min_val_positives),
        "grid": [float(GRID[0]), float(GRID[-1]), 0.01],
        "shared_threshold": float(shared_t),
        "shared_threshold_val_micro_f1": float(shared_f),
        "labels": [
            {"index": int(j), "label": label_names[j], "val_support": int(support[j]),
             "threshold": float(thresholds[j]),
             "kind": "per_label" if own[j] else "shared"}
            for j in range(k)
        ],
    }


def thresholds_array(th: dict) -> np.ndarray:
    return np.array([row["threshold"] for row in sorted(th["labels"], key=lambda r: r["index"])])
