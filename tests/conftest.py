"""Shared fixtures. Data-dependent tests use the full dataset if present,
otherwise the partial download (label files + a few images), else skip."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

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
