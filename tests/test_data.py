import numpy as np
import pytest
import yaml

from retinacare.data.dataset import (FundusDataset, load_split_labels, read_all_labels,
                                     read_label_info, read_split_paths, split_indices)


def test_split_sizes_match_info_yaml(data_root):
    info = yaml.safe_load((data_root / "info.yaml").read_text(encoding="utf-8"))
    for split, n in info["splits_num_samples"].items():
        assert len(read_split_paths(data_root, split)) == n
    assert sum(info["splits_num_samples"].values()) == info["total_num_samples"]


def test_splits_do_not_overlap(data_root):
    sets = {s: set(read_split_paths(data_root, s)) for s in ("train", "val", "test")}
    assert not sets["train"] & sets["val"]
    assert not sets["train"] & sets["test"]
    assert not sets["val"] & sets["test"]


def test_label_order_and_k_come_from_files(data_root):
    info = read_label_info(data_root)
    y = read_all_labels(data_root)
    assert y.shape[1] == info.num_labels
    assert set(np.unique(y)) <= {0, 1}
    raw = yaml.safe_load((data_root / "info.yaml").read_text(encoding="utf-8"))
    task = next(t for t in raw["tasks"] if t["task_name"] == "disease labels")
    assert info.codes == [task["labels"][i] for i in range(len(task["labels"]))]
    assert all("unverified" not in n for n in info.names), "a code lacks a sourced full name"


def test_labels_match_annotations_csv(data_root):
    import json

    import pandas as pd
    ann = pd.read_csv(data_root / "annotations.csv")
    y_csv = np.array([json.loads(s) for s in ann["tasks/disease labels"]])
    assert (y_csv == read_all_labels(data_root)).all()
    idx = split_indices(data_root, "val")
    assert (ann.loc[idx, "split"] == "val").all()


def test_test_split_is_guarded(data_root):
    with pytest.raises(PermissionError):
        FundusDataset(data_root, "test")
    with pytest.raises(PermissionError):
        load_split_labels(data_root, "test")
    assert load_split_labels(data_root, "test", allow_test=True).shape[0] == 640


def test_dataset_item_shapes(data_root):
    ds = FundusDataset(data_root, "train", max_samples=2)
    x, y, row = ds[0]
    assert tuple(x.shape) == (3, 224, 224)
    assert y.shape[0] == read_label_info(data_root).num_labels
