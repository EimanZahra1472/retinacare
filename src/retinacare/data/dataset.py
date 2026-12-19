"""PyTorch Dataset for MedIMeta `fundus`, read directly from its files.

Layout (verified against the downloaded files):
  info.yaml                        task list; label order for "disease labels"
  annotations.csv                  one row per image, row i <-> images/{i:06d}.tiff
  task_labels/disease labels.npy   [3200, 45] int, rows in annotations.csv order
  splits/{train,val,test}.txt      image file paths per split

Test-split guard: loading "test" requires setting the `allow_test` flag.
Only scripts/evaluate_test.py sets it (tests/test_no_leakage.py checks this), so
training and tuning code cannot read test labels by accident.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset

from .labels import full_name
from .preprocessing import build_augmentation, normalize_tensor, to_model_pil

TASK_NAME = "disease labels"
SPLITS = ("train", "val", "test")


@dataclass
class LabelInfo:
    codes: list[str]        # abbreviations in model output order
    names: list[str]        # full names (RFMiD paper)

    @property
    def num_labels(self) -> int:
        return len(self.codes)


def read_label_info(root: str | Path, task_name: str = TASK_NAME) -> LabelInfo:
    """Label order comes from info.yaml; K is never hard-coded."""
    info = yaml.safe_load((Path(root) / "info.yaml").read_text(encoding="utf-8"))
    task = next(t for t in info["tasks"] if t["task_name"] == task_name)
    labels = task["labels"]
    codes = [str(labels[i]) for i in sorted(labels)]
    return LabelInfo(codes=codes, names=[full_name(c) for c in codes])


def read_split_paths(root: str | Path, split: str) -> list[str]:
    lines = (Path(root) / "splits" / f"{split}.txt").read_text().splitlines()
    return [l.strip() for l in lines if l.strip()]


def read_all_labels(root: str | Path, task_name: str = TASK_NAME) -> np.ndarray:
    return np.load(Path(root) / "task_labels" / f"{task_name}.npy").astype(np.int64)


def split_indices(root: str | Path, split: str) -> np.ndarray:
    """Row indices (into annotations.csv / labels.npy) for one split."""
    ann = pd.read_csv(Path(root) / "annotations.csv", usecols=["filepath"])
    row_of = {p: i for i, p in enumerate(ann["filepath"])}
    return np.array([row_of[p] for p in read_split_paths(root, split)], dtype=np.int64)


def load_split_labels(root: str | Path, split: str, allow_test: bool = False) -> np.ndarray:
    if split == "test" and not allow_test:
        raise PermissionError("Test labels may only be loaded by scripts/evaluate_test.py.")
    return read_all_labels(root)[split_indices(root, split)]


class FundusDataset(Dataset):
    """Returns (image_tensor [3,224,224], label_vector [K] float, row_index)."""

    def __init__(self, root: str | Path, split: str, augment: bool = False,
                 allow_test: bool = False, max_samples: int | None = None,
                 require_files: bool = True) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if split == "test" and not allow_test:
            raise PermissionError("Test split may only be loaded by scripts/evaluate_test.py.")
        self.root = Path(root)
        self.split = split
        self.paths = read_split_paths(root, split)
        self.rows = split_indices(root, split)
        self.labels = read_all_labels(root)[self.rows]
        if require_files:
            # smoke tests on a partial download: keep only images that exist
            keep = [i for i, p in enumerate(self.paths) if (self.root / p).exists()]
            if len(keep) < len(self.paths):
                self.paths = [self.paths[i] for i in keep]
                self.rows = self.rows[keep]
                self.labels = self.labels[keep]
        if max_samples is not None:
            self.paths = self.paths[:max_samples]
            self.rows = self.rows[:max_samples]
            self.labels = self.labels[:max_samples]
        self.augment = build_augmentation() if augment else None

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = to_model_pil(self.root / self.paths[i])  # same path as serving; no-op at 224x224
        if self.augment is not None:
            img = self.augment(img)
        x = normalize_tensor(img)
        y = torch.from_numpy(self.labels[i].astype(np.float32))
        return x, y, int(self.rows[i])
