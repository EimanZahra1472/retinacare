"""Multi-label metrics with explicit handling of undefined cases.

Rules (see CLAUDE.md):
- ROC-AUC is undefined if a label has no positives OR no negatives in the
  split; PR-AUC (average precision) is undefined with no positives. Both are
  stored as NaN and left out of macro means. Every macro value is reported
  together with the number of labels it averages (`n_labels`).
- Per-label F1/precision/recall are NaN for labels with no positives in the
  split (recall is 0/0). For a label WITH positives but no positive
  predictions, precision is 0 (sklearn's zero_division=0) and so is F1.
- Micro F1 pools all labels (it is defined as long as there is at least one
  positive or predicted positive in the split).
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _binarize(scores: np.ndarray, thresholds: float | np.ndarray) -> np.ndarray:
    return (scores >= np.asarray(thresholds, dtype=np.float64)).astype(np.int64)


def per_label_metrics(y_true: np.ndarray, scores: np.ndarray, thresholds: float | np.ndarray,
                      label_names: Sequence[str] | None = None) -> pd.DataFrame:
    """One row per label: support, precision, recall, F1, ROC-AUC, PR-AUC.

    y_true: [N, K] in {0,1}; scores: [N, K] sigmoid scores; thresholds: scalar or [K].
    """
    y = np.asarray(y_true).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pred = _binarize(s, thresholds)
    n, k = y.shape
    thr = np.broadcast_to(np.asarray(thresholds, dtype=np.float64), (k,))
    rows = []
    for j in range(k):
        pos = int(y[:, j].sum())
        tp = int(((pred[:, j] == 1) & (y[:, j] == 1)).sum())
        fp = int(((pred[:, j] == 1) & (y[:, j] == 0)).sum())
        fn = int(((pred[:, j] == 0) & (y[:, j] == 1)).sum())
        if pos == 0:
            precision = recall = f1 = math.nan
        else:
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / pos
            f1 = 2 * tp / (2 * tp + fp + fn)
        roc = roc_auc_score(y[:, j], s[:, j]) if 0 < pos < n else math.nan
        ap = average_precision_score(y[:, j], s[:, j]) if pos > 0 else math.nan
        rows.append({
            "index": j,
            "label": label_names[j] if label_names is not None else str(j),
            "support": pos, "prevalence": pos / n,
            "threshold": float(thr[j]),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "roc_auc": roc, "pr_auc": ap,
        })
    return pd.DataFrame(rows)


def _nanmean(values: pd.Series) -> tuple[float, int]:
    v = values.dropna()
    return (float(v.mean()) if len(v) else math.nan), int(len(v))


def micro_f1(y_true: np.ndarray, scores: np.ndarray, thresholds: float | np.ndarray) -> float:
    y = np.asarray(y_true).astype(np.int64)
    pred = _binarize(np.asarray(scores, dtype=np.float64), thresholds)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom > 0 else math.nan


def summarize(y_true: np.ndarray, scores: np.ndarray, thresholds: float | np.ndarray,
              label_names: Sequence[str] | None = None, min_support: int = 1) -> dict:
    """Headline metrics.

    Macro values in two versions: over all labels with >=1 positive in this
    split (`*_all`), and over labels with >= `min_support` positives
    (`*_supported`). `min_support` must be fixed before test results are seen.
    """
    df = per_label_metrics(y_true, scores, thresholds, label_names)
    out: dict = {"n_images": int(np.asarray(y_true).shape[0]),
                 "n_labels_total": int(df.shape[0]),
                 "n_labels_with_positive": int((df["support"] > 0).sum()),
                 "min_support": int(min_support)}
    sup = df[df["support"] >= min_support]
    out["n_labels_supported"] = int(sup.shape[0])
    for metric in ("f1", "precision", "recall", "roc_auc", "pr_auc"):
        m_all, n_all = _nanmean(df[metric])
        m_sup, n_sup = _nanmean(sup[metric])
        out[f"macro_{metric}_all"] = m_all
        out[f"macro_{metric}_all_n"] = n_all
        out[f"macro_{metric}_supported"] = m_sup
        out[f"macro_{metric}_supported_n"] = n_sup
    out["micro_f1"] = micro_f1(y_true, scores, thresholds)
    return out


def selection_metric(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, int]:
    """Validation macro PR-AUC over labels with >=1 positive (model selection)."""
    y = np.asarray(y_true).astype(np.int64)
    aps = [average_precision_score(y[:, j], scores[:, j]) for j in range(y.shape[1]) if y[:, j].sum() > 0]
    return (float(np.mean(aps)) if aps else math.nan), len(aps)


def prevalence_reference_scores(train_labels: np.ndarray, n_images: int) -> np.ndarray:
    """Trivial reference: every image gets each label's TRAIN prevalence as score.

    It ranks all images equally, so its ROC-AUC is 0.5 and its PR-AUC equals
    the split's positive rate: the floor a real model must beat.
    """
    prev = np.asarray(train_labels, dtype=np.float64).mean(axis=0)
    return np.tile(prev, (n_images, 1))
