"""Where the backend looks for things. All paths can be overridden with environment variables.

Which model is served (first match wins):
  1. RETINACARE_RUN=<run_id>       e.g. E1_densenet_bce, for a demo before the final choice;
  2. configs/frozen.yaml final_run_id (the frozen final model);
  3. nothing -> every model page says "not available yet".
A run is only served if runs/<id>/checkpoints/best.pt exists AND results/thresholds/<id>.json
(written by scripts/evaluate_val.py from VALIDATION predictions) matches that checkpoint.
Smoke-test runs are refused unless RETINACARE_ALLOW_SMOKE=1, and then every response carries
a "smoke" flag that the frontend shows as a red banner (pipeline check, scores meaningless).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DISCLAIMER = "Academic and educational use only. Not a diagnosis."


@dataclass(frozen=True)
class Settings:
    repo: Path
    runs_root: Path
    results_root: Path
    storage: Path
    data_root: Path
    run_override: str | None
    allow_smoke: bool
    frozen_path: Path
    samples_path: Path = REPO / "configs" / "demo_samples.json"

    @property
    def db_path(self) -> Path:
        return self.storage / "history.db"

    @property
    def uploads(self) -> Path:
        return self.storage / "uploads"


def load_settings() -> Settings:
    env = os.environ.get
    return Settings(
        repo=REPO,
        runs_root=Path(env("RETINACARE_RUNS_ROOT", REPO / "runs")),
        results_root=Path(env("RETINACARE_RESULTS_ROOT", REPO / "results")),
        storage=Path(env("RETINACARE_STORAGE", REPO / "backend" / "storage")),
        data_root=Path(env("RETINACARE_DATA", REPO / "data" / "fundus")),
        run_override=env("RETINACARE_RUN") or None,
        allow_smoke=env("RETINACARE_ALLOW_SMOKE") == "1",
        frozen_path=Path(env("RETINACARE_FROZEN", REPO / "configs" / "frozen.yaml")),
        samples_path=Path(env("RETINACARE_SAMPLES", REPO / "configs" / "demo_samples.json")),
    )
