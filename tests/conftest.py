"""Shared fixtures. Data-dependent tests use the full dataset if present,
otherwise the partial download (label files + a few images), else skip."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = [os.environ.get("RETINACARE_DATA"), ROOT / "data" / "fundus", ROOT / "data" / "partial" / "fundus"]


@pytest.fixture(scope="session")
def data_root() -> Path:
    for c in CANDIDATES:
        if c and (Path(c) / "info.yaml").exists():
            return Path(c)
    pytest.skip("dataset not found: set RETINACARE_DATA or run scripts/fetch_partial_dataset.py")


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return ROOT


# ---------------------------------------------------------------- synthetic dataset (no real data)
K = 4  # labels in the synthetic dataset; tests/test_evaluate_test_pipeline.py uses the same value


def _make_fake_dataset(root: Path, n_per_split=(12, 8, 10)) -> None:
    rng = np.random.default_rng(0)
    (root / "images").mkdir(parents=True)
    (root / "splits").mkdir()
    (root / "task_labels").mkdir()
    yaml.safe_dump({"tasks": [{"task_name": "disease labels",
                               "labels": {i: c for i, c in enumerate(["DR", "MH", "ODC", "TSLN"])}}]},
                   open(root / "info.yaml", "w"))
    paths, i = [], 0
    for split, n in zip(("train", "val", "test"), n_per_split):
        sp = []
        for _ in range(n):
            p = f"images/{i:06d}.tiff"
            Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)).save(root / p)
            sp.append(p)
            paths.append(p)
            i += 1
        (root / "splits" / f"{split}.txt").write_text("\n".join(sp))
    (root / "annotations.csv").write_text("filepath\n" + "\n".join(paths))
    y = (rng.random((len(paths), K)) < 0.35).astype(np.int64)
    np.save(root / "task_labels" / "disease labels.npy", y)


@pytest.fixture
def make_fake_dataset():
    """Builds a tiny MedIMeta-style folder of RANDOM images and labels (4 labels; train/val/test)."""
    return _make_fake_dataset
