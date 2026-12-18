import math

import numpy as np

from retinacare.evaluation.metrics import (per_label_metrics, prevalence_reference_scores,
                                           selection_metric, summarize)
from retinacare.evaluation.thresholds import thresholds_array, tune_thresholds


def _toy():
    y = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 0]])
    s = np.array([[0.9, 0.2, 0.1], [0.8, 0.3, 0.2], [0.1, 0.7, 0.3], [0.2, 0.6, 0.4]])
    return y, s


def test_zero_positive_label_is_nan_and_excluded():
    y, s = _toy()
    df = per_label_metrics(y, s, 0.5)
    assert df.loc[2, "support"] == 0
    for m in ("precision", "recall", "f1", "roc_auc", "pr_auc"):
        assert math.isnan(df.loc[2, m])
    summ = summarize(y, s, 0.5)
    assert summ["macro_pr_auc_all_n"] == 2       # label 2 not averaged
    assert summ["n_labels_with_positive"] == 2
    assert summ["macro_pr_auc_all"] == 1.0       # both remaining labels ranked perfectly


def test_f1_values_and_micro():
    y, s = _toy()
    df = per_label_metrics(y, s, 0.5)
    assert df.loc[0, "f1"] == 1.0                # 2 TP, 0 FP
    assert math.isclose(df.loc[1, "f1"], 2 / 3)  # 1 TP, 1 FP
    # micro: TP=3, FP=1 (label1) + 0, FN=0 -> 6/7
    assert math.isclose(summarize(y, s, 0.5)["micro_f1"], 6 / 7)


def test_label_with_positives_but_no_predictions_gives_zero_not_nan():
    y = np.array([[1], [0]])
    s = np.array([[0.1], [0.2]])
    df = per_label_metrics(y, s, 0.5)
    assert df.loc[0, "precision"] == 0.0 and df.loc[0, "f1"] == 0.0


def test_supported_macro_uses_min_support():
    y, s = _toy()
    summ = summarize(y, s, 0.5, min_support=2)
    assert summ["n_labels_supported"] == 1
    assert summ["macro_f1_supported"] == 1.0


def test_selection_metric_counts_labels():
    y, s = _toy()
    val, n = selection_metric(y, s)
    assert n == 2 and val == 1.0


def test_prevalence_reference_pr_auc_equals_positive_rate():
    rng = np.random.default_rng(0)
    y_train = (rng.random((200, 4)) < [0.5, 0.2, 0.05, 0.01]).astype(int)
    y_eval = (rng.random((300, 4)) < [0.5, 0.2, 0.05, 0.01]).astype(int)
    s = prevalence_reference_scores(y_train, 300)
    df = per_label_metrics(y_eval, s, 0.5)
    for j in range(4):
        if y_eval[:, j].sum() > 0:
            assert math.isclose(df.loc[j, "pr_auc"], y_eval[:, j].mean())
            if y_eval[:, j].sum() < 300:
                assert df.loc[j, "roc_auc"] == 0.5


def test_threshold_tuning_per_label_and_shared():
    rng = np.random.default_rng(1)
    y = np.zeros((100, 3), dtype=int)
    y[:20, 0] = 1          # 20 positives -> own threshold
    y[:2, 1] = 1           # 2 positives  -> shared threshold
    s = rng.random((100, 3)) * 0.3
    s[:20, 0] += 0.6
    th = tune_thresholds(y, s, ["a", "b", "c"], min_val_positives=5)
    kinds = [r["kind"] for r in th["labels"]]
    assert kinds == ["per_label", "shared", "shared"]
    arr = thresholds_array(th)
    assert 0.3 <= arr[0] <= 0.61
    assert arr[1] == arr[2] == th["shared_threshold"]
    assert th["source"] == "validation split only"
