"""Image-level (example-based) multi-label analysis for P10.

The label-wise metrics in metrics.py say how well each disease label is
recognised. They do not say whether the model gets the *set* of labels of one
image right. P10 asks for evidence that the system handles the multi-label
nature of the task, so this module looks at each image's label set:

1. Sample-averaged F1, Hamming loss, exact-match ratio (subset accuracy).
2. Everything grouped by the number of true labels per image: 0, 1, 2+.
3. True vs. predicted number of labels per image (a count confusion table).
4. Images with 2+ true labels: were all, some or none of them found?
5. Label co-occurrence: true pairs vs. predicted pairs.

All functions take binary arrays [N, K]: `y` (true labels) and `p` (predicted
labels after thresholding). Thresholds are chosen on val only (thresholds.py).

Conventions (fixed here, before any test result exists):
- Sample F1 of one image = 2|Y∩P| / (|Y| + |P|). If the image has no true and
  no predicted labels, its F1 is 1 (the model agreed: nothing there). If only
  one of the two sets is empty, its F1 is 0. Because 134 of 640 val images
  have no label, this convention matters, so `sample_f1_labelled` (images with
  >= 1 true label only) is reported too.
- Hamming loss = fraction of the N*K image-label decisions that are wrong.
  With ~1.08 positives per image out of K=45 labels, about 97.6% of all
  decisions are "absent", so predicting "absent" for everything already gives
  a Hamming loss of only ~0.024. `hamming_loss_all_negative` reports exactly
  that trivial reference on the same images, so the model's value can be read
  against it instead of against 0.
- Exact match = predicted label set identical to the true set (all K labels
  right). Very strict with 45 labels; reported because it is the only metric
  that rewards getting a whole combination right.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

GROUPS = ("0", "1", "2+")


def _check(y: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y, p = np.asarray(y), np.asarray(p)
    if y.shape != p.shape or y.ndim != 2:
        raise ValueError(f"y and p must both be [N, K]; got {y.shape} and {p.shape}")
    # check BEFORE casting: a score such as 0.7 must be rejected, not truncated to 0
    if not (np.isin(y, (0, 1)).all() and np.isin(p, (0, 1)).all()):
        raise ValueError("y and p must be binary (0/1); threshold the scores first")
    return y.astype(np.int64), p.astype(np.int64)


def per_image_f1(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    y, p = _check(y, p)
    inter = (y & p).sum(axis=1)
    denom = y.sum(axis=1) + p.sum(axis=1)
    out = np.ones(y.shape[0], dtype=np.float64)          # both empty -> 1
    nz = denom > 0
    out[nz] = 2 * inter[nz] / denom[nz]
    return out


def example_based(y: np.ndarray, p: np.ndarray) -> dict:
    """Sample F1, Hamming loss (+ all-negative reference), exact match, label counts."""
    y, p = _check(y, p)
    n, k = y.shape
    f1 = per_image_f1(y, p)
    labelled = y.sum(axis=1) > 0
    return {
        "n_images": int(n),
        "n_labels": int(k),
        "sample_f1": float(f1.mean()) if n else float("nan"),
        "sample_f1_labelled": float(f1[labelled].mean()) if labelled.any() else float("nan"),
        "n_images_labelled": int(labelled.sum()),
        "hamming_loss": float((y != p).mean()) if n else float("nan"),
        "hamming_loss_all_negative": float(y.mean()) if n else float("nan"),
        "exact_match": float((y == p).all(axis=1).mean()) if n else float("nan"),
        "mean_true_labels": float(y.sum(axis=1).mean()) if n else float("nan"),
        "mean_pred_labels": float(p.sum(axis=1).mean()) if n else float("nan"),
    }


def group_of(counts: np.ndarray) -> np.ndarray:
    return np.where(counts == 0, "0", np.where(counts == 1, "1", "2+"))


def by_true_count(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """One row per group of images with 0, 1, 2+ true labels."""
    y, p = _check(y, p)
    groups = group_of(y.sum(axis=1))
    f1 = per_image_f1(y, p)
    rows = []
    for g in GROUPS:
        m = groups == g
        n = int(m.sum())
        if n == 0:
            rows.append({"true_labels": g, "n_images": 0})
            continue
        yg, pg = y[m], p[m]
        tp = int((yg & pg).sum())
        pos = int(yg.sum())
        npred = pg.sum(axis=1)
        rows.append({
            "true_labels": g,
            "n_images": n,
            "exact_match": float((yg == pg).all(axis=1).mean()),
            "sample_f1": float(f1[m].mean()),
            "hamming_loss": float((yg != pg).mean()),
            "mean_true_labels": float(yg.sum(axis=1).mean()),
            "mean_pred_labels": float(npred.mean()),
            # share of the true labels in this group that were predicted (pooled)
            "label_recall": (tp / pos) if pos else float("nan"),
            "false_positive_labels_per_image": float((pg & (1 - yg)).sum(axis=1).mean()),
            "share_no_prediction": float((npred == 0).mean()),
        })
    return pd.DataFrame(rows)


def count_confusion(y: np.ndarray, p: np.ndarray, max_count: int = 3) -> pd.DataFrame:
    """Rows: true number of labels; columns: predicted number. Last bin is 'max_count+'."""
    y, p = _check(y, p)

    def binned(c):
        return np.minimum(c, max_count)

    names = [str(i) for i in range(max_count)] + [f"{max_count}+"]
    t, q = binned(y.sum(axis=1)), binned(p.sum(axis=1))
    table = np.zeros((max_count + 1, max_count + 1), dtype=np.int64)
    np.add.at(table, (t, q), 1)
    return pd.DataFrame(table, index=pd.Index(names, name="true_count"),
                        columns=pd.Index(names, name="pred_count"))


def multi_label_recovery(y: np.ndarray, p: np.ndarray) -> dict:
    """Images with >= 2 true labels: how many of their true labels were predicted.

    all  = every true label predicted (extra false-positive labels allowed);
    some = at least one but not all;
    none = no true label predicted.
    `all_and_no_extra` counts the images whose prediction is exactly right.
    """
    y, p = _check(y, p)
    m = y.sum(axis=1) >= 2
    n = int(m.sum())
    if n == 0:
        return {"n_images": 0}
    found = (y[m] & p[m]).sum(axis=1)
    true = y[m].sum(axis=1)
    extra = (p[m] & (1 - y[m])).sum(axis=1)
    all_ = found == true
    none = found == 0
    some = ~all_ & ~none
    return {
        "n_images": n,
        "all": int(all_.sum()), "some": int(some.sum()), "none": int(none.sum()),
        "all_share": float(all_.mean()), "some_share": float(some.mean()), "none_share": float(none.mean()),
        "all_and_no_extra": int((all_ & (extra == 0)).sum()),
        "mean_found_fraction": float((found / true).mean()),
    }


def cooccurrence(a: np.ndarray) -> np.ndarray:
    """[K, K] counts: entry (i, j) = number of images with both labels i and j (diag = label count)."""
    a = np.asarray(a).astype(np.int64)
    return a.T @ a


def cooccurrence_pairs(y: np.ndarray, p: np.ndarray, label_names: Sequence[str]) -> pd.DataFrame:
    """One row per label pair (i < j) that occurs in the truth OR in the predictions.

    true_count:  images that have both labels;
    pred_count:  images predicted to have both;
    both_found:  images that have both AND were predicted to have both (pair recall numerator);
    pair_recall = both_found / true_count; pair_precision = both_found / pred_count.
    """
    y, p = _check(y, p)
    ct, cp, cb = cooccurrence(y), cooccurrence(p), (y & p).T @ (y & p)
    k = y.shape[1]
    rows = []
    for i in range(k):
        for j in range(i + 1, k):
            if ct[i, j] == 0 and cp[i, j] == 0:
                continue
            rows.append({
                "label_a": label_names[i], "label_b": label_names[j],
                "true_count": int(ct[i, j]), "pred_count": int(cp[i, j]), "both_found": int(cb[i, j]),
                "pair_recall": cb[i, j] / ct[i, j] if ct[i, j] else float("nan"),
                "pair_precision": cb[i, j] / cp[i, j] if cp[i, j] else float("nan"),
            })
    df = pd.DataFrame(rows, columns=["label_a", "label_b", "true_count", "pred_count", "both_found",
                                     "pair_recall", "pair_precision"])
    return df.sort_values(["true_count", "pred_count"], ascending=False).reset_index(drop=True)


def cooccurrence_summary(y: np.ndarray, p: np.ndarray) -> dict:
    """How closely the predicted pair counts follow the true pair counts (off-diagonal, i < j)."""
    y, p = _check(y, p)
    ct, cp = cooccurrence(y), cooccurrence(p)
    iu = np.triu_indices(y.shape[1], k=1)
    t, q = ct[iu].astype(np.float64), cp[iu].astype(np.float64)
    both = (y & p)
    cb = (both.T @ both)[iu]
    corr = float(np.corrcoef(t, q)[0, 1]) if t.std() > 0 and q.std() > 0 else float("nan")
    return {
        "n_true_pairs": int((t > 0).sum()),             # distinct label pairs seen together in truth
        "n_pred_pairs": int((q > 0).sum()),
        "true_pair_instances": int(t.sum()),            # sum over pairs of images with both labels
        "pred_pair_instances": int(q.sum()),
        "pair_instances_both_found": int(cb.sum()),
        "pooled_pair_recall": float(cb.sum() / t.sum()) if t.sum() else float("nan"),
        "pooled_pair_precision": float(cb.sum() / q.sum()) if q.sum() else float("nan"),
        "pred_pairs_never_true": int(((q > 0) & (t == 0)).sum()),
        "pearson_true_vs_pred_pair_counts": corr,
    }


def multilabel_report(y: np.ndarray, p: np.ndarray, label_names: Sequence[str]) -> dict:
    """Everything above in one JSON-friendly dict (tables as lists of records)."""
    y, p = _check(y, p)
    cc = count_confusion(y, p)
    return {
        "example_based": example_based(y, p),
        "by_true_count": by_true_count(y, p).to_dict(orient="records"),
        "count_confusion": {"rows_true_cols_pred": cc.index.tolist(), "matrix": cc.values.tolist()},
        "multi_label_recovery": multi_label_recovery(y, p),
        "cooccurrence": cooccurrence_summary(y, p),
    }
