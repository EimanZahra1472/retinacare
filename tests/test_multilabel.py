"""Image-level multi-label analysis (P10). Expected values are worked out by hand."""
import math

import numpy as np
import pytest
from sklearn.metrics import f1_score, hamming_loss

from retinacare.evaluation.multilabel import (by_true_count, cooccurrence_pairs, cooccurrence_summary,
                                              count_confusion, example_based, multi_label_recovery,
                                              multilabel_report, per_image_f1)

NAMES = ["A", "B", "C", "D"]


def toy():
    # rows: images; cols: labels A B C D
    y = np.array([
        [0, 0, 0, 0],   # 0 true, 0 pred           -> exact, F1 = 1 (convention)
        [0, 0, 0, 0],   # 0 true, 1 pred (FP on A) -> F1 = 0
        [1, 0, 0, 0],   # 1 true, found            -> exact, F1 = 1
        [0, 1, 0, 0],   # 1 true, predicted C      -> F1 = 0
        [1, 1, 0, 0],   # 2 true, both found       -> exact, F1 = 1
        [1, 0, 1, 0],   # 2 true, only A found     -> F1 = 2*1/(2+1) = 2/3
        [0, 1, 1, 1],   # 3 true, none found       -> F1 = 0
    ])
    p = np.array([
        [0, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [1, 1, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ])
    return y, p


def test_per_image_f1_conventions():
    y, p = toy()
    np.testing.assert_allclose(per_image_f1(y, p), [1, 0, 1, 0, 1, 2 / 3, 0])


def test_example_based_values():
    y, p = toy()
    eb = example_based(y, p)
    assert math.isclose(eb["sample_f1"], (1 + 0 + 1 + 0 + 1 + 2 / 3 + 0) / 7)
    assert math.isclose(eb["sample_f1_labelled"], (1 + 0 + 1 + 2 / 3 + 0) / 5)
    # wrong decisions: img1 1, img3 2, img5 1, img6 4 -> 8 of 28
    assert math.isclose(eb["hamming_loss"], 8 / 28)
    # all-negative reference = share of positive cells = 9 / 28
    assert math.isclose(eb["hamming_loss_all_negative"], y.sum() / y.size)
    assert math.isclose(eb["exact_match"], 3 / 7)
    assert math.isclose(eb["mean_true_labels"], 9 / 7)
    assert math.isclose(eb["mean_pred_labels"], 7 / 7)


def test_agrees_with_sklearn_where_defined():
    y, p = toy()
    assert math.isclose(example_based(y, p)["hamming_loss"], hamming_loss(y, p))
    # sklearn with zero_division=1 uses the same "both empty -> 1" convention
    assert math.isclose(example_based(y, p)["sample_f1"],
                        f1_score(y, p, average="samples", zero_division=1))


def test_all_negative_predictor_hamming_equals_label_density():
    """Why Hamming loss looks good on sparse labels: predicting nothing scores 1 - density."""
    rng = np.random.default_rng(0)
    y = (rng.random((500, 45)) < 0.024).astype(int)
    p = np.zeros_like(y)
    eb = example_based(y, p)
    assert math.isclose(eb["hamming_loss"], y.mean())
    assert eb["hamming_loss"] < 0.03                  # "97% correct" while finding nothing
    assert eb["sample_f1_labelled"] == 0.0            # ...but no label of any labelled image found


def test_by_true_count_groups():
    y, p = toy()
    df = by_true_count(y, p).set_index("true_labels")
    assert df.loc["0", "n_images"] == 2 and df.loc["1", "n_images"] == 2 and df.loc["2+", "n_images"] == 3
    assert math.isclose(df.loc["0", "exact_match"], 0.5)
    assert math.isclose(df.loc["0", "share_no_prediction"], 0.5)
    assert math.isnan(df.loc["0", "label_recall"])
    assert math.isclose(df.loc["1", "label_recall"], 0.5)
    # 2+: true labels 2+2+3 = 7, found 2+1+0 = 3
    assert math.isclose(df.loc["2+", "label_recall"], 3 / 7)
    assert math.isclose(df.loc["2+", "mean_pred_labels"], 4 / 3)
    assert math.isclose(df.loc["2+", "false_positive_labels_per_image"], 1 / 3)   # img6 predicts A


def test_by_true_count_empty_group():
    y = np.array([[1, 0], [0, 1]])
    df = by_true_count(y, y).set_index("true_labels")
    assert df.loc["0", "n_images"] == 0 and df.loc["2+", "n_images"] == 0
    assert df.loc["1", "exact_match"] == 1.0


def test_count_confusion():
    y, p = toy()
    cc = count_confusion(y, p)
    # true counts 0,0,1,1,2,2,3 ; pred counts 0,1,1,1,2,1,1
    assert cc.loc["0", "0"] == 1 and cc.loc["0", "1"] == 1
    assert cc.loc["1", "1"] == 2
    assert cc.loc["2", "2"] == 1 and cc.loc["2", "1"] == 1
    assert cc.loc["3+", "1"] == 1
    assert cc.values.sum() == 7


def test_multi_label_recovery():
    y, p = toy()
    r = multi_label_recovery(y, p)
    assert r["n_images"] == 3
    assert (r["all"], r["some"], r["none"]) == (1, 1, 1)
    assert r["all_and_no_extra"] == 1
    assert math.isclose(r["mean_found_fraction"], (1 + 0.5 + 0) / 3)


def test_all_counts_extra_false_positives_as_all_but_not_exact():
    y = np.array([[1, 1, 0]])
    p = np.array([[1, 1, 1]])
    r = multi_label_recovery(y, p)
    assert r["all"] == 1 and r["all_and_no_extra"] == 0


def test_cooccurrence_pairs_and_summary():
    y, p = toy()
    df = cooccurrence_pairs(y, p, NAMES).set_index(["label_a", "label_b"])
    # true pairs: AB (img4), AC (img5), BC BD CD (img6)
    assert df.loc[("A", "B"), "true_count"] == 1 and df.loc[("A", "B"), "both_found"] == 1
    assert df.loc[("A", "C"), "true_count"] == 1 and df.loc[("A", "C"), "pred_count"] == 0
    assert df.loc[("B", "D"), "pair_recall"] == 0
    s = cooccurrence_summary(y, p)
    assert s["n_true_pairs"] == 5 and s["n_pred_pairs"] == 1
    assert s["true_pair_instances"] == 5 and s["pair_instances_both_found"] == 1
    assert math.isclose(s["pooled_pair_recall"], 1 / 5)
    assert s["pred_pairs_never_true"] == 0


def test_report_is_json_friendly():
    import json
    y, p = toy()
    json.dumps(multilabel_report(y, p, NAMES))


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        example_based(np.zeros((2, 3)), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        example_based(np.zeros((2, 3)), np.full((2, 3), 0.7))
