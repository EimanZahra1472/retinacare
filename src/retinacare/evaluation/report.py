"""Write one model's evaluation on one split to files (shared by val and test scripts).

Outputs in `out_dir`, all prefixed with `<run_id>_`:
  per_label.csv            support, P/R/F1, ROC-AUC, PR-AUC, threshold per label
  summary.json             headline label-wise metrics + P10 image-level metrics
  by_true_count.csv        groups of images with 0 / 1 / 2+ true labels
  count_confusion.csv      true vs predicted number of labels per image
  cooccurrence_pairs.csv   true vs predicted label pairs
Nothing is computed here that is not also in the returned dict.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from ..utils import nan_to_none, write_json
from .metrics import per_label_metrics, summarize
from .multilabel import by_true_count, cooccurrence_pairs, count_confusion, multilabel_report


def evaluate_and_write(out_dir: str | Path, run_id: str, split: str, y: np.ndarray, scores: np.ndarray,
                       thresholds: np.ndarray, label_codes: Sequence[str], min_support: int,
                       note: str = "") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    thr = np.asarray(thresholds, dtype=np.float64)
    pred = (scores >= thr).astype(np.int64)
    per_label_metrics(y, scores, thr, label_codes).to_csv(out / f"{run_id}_per_label.csv", index=False)
    by_true_count(y, pred).to_csv(out / f"{run_id}_by_true_count.csv", index=False)
    count_confusion(y, pred).to_csv(out / f"{run_id}_count_confusion.csv")
    cooccurrence_pairs(y, pred, label_codes).to_csv(out / f"{run_id}_cooccurrence_pairs.csv", index=False)
    result = nan_to_none({
        "run_id": run_id, "split": split, "note": note,
        "label_wise": summarize(y, scores, thr, label_codes, min_support=min_support),
        "multilabel": multilabel_report(y, pred, label_codes),
    })
    write_json(result, out / f"{run_id}_summary.json")
    return result
