"""Read-only access to saved result files for the Dashboard and Model Performance Laboratory.

Nothing is computed or filled in here: every value is read from a file written by a script.
A missing file is returned as null, and the frontend shows "not run yet".
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from retinacare.data.labels import full_name

# Figures the frontend may request, relative to results/. Only these folders are served.
FIGURE_DIRS = ("eda", "val", "test", "gradcam")


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _csv(path: Path):
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _figures(results: Path, sub: str) -> list[str]:
    d = results / sub
    return sorted(f"{sub}/{p.name}" for p in d.glob("*.png")) if d.exists() else []


def dataset_overview(results: Path) -> dict | None:
    s = _json(results / "eda" / "split_summary.json")
    if s is None:
        return None
    return {"source": s["source"], "n_images": s["n_images"], "num_labels": s["num_labels"],
            "zero_label_images": s["zero_label_images"], "multi_label_images": s["multi_label_images(>=2)"],
            "mean_labels_per_image": s["mean_labels_per_image"], "label_names_source": s["label_names_source"],
            "figures": _figures(results, "eda")}


def label_table(results: Path) -> list[dict] | None:
    return _csv(results / "eda" / "label_table.csv")


def performance(results: Path) -> dict:
    val = _json(results / "val" / "val_comparison.json")
    test = _json(results / "test" / "test_metrics.json")
    test_view = None
    if test is not None:
        test_view = {
            "evaluated": test["finished"], "n_images": test["n_images"], "min_support": test["min_support"],
            "frozen": test["frozen"],
            "models": {rid: {"label_wise": m["label_wise"], "multilabel": m["multilabel"],
                             "at_threshold_0.5": m.get("at_threshold_0.5")}
                       for rid, m in test["models"].items()},
            "prevalence_reference": test["prevalence_reference"],
            "bootstrap": test["bootstrap"],
            "per_label": {rid: _csv(results / "test" / f"{rid}_per_label.csv") for rid in test["models"]},
        }
    val_models = {}
    if val is not None:
        for r in val["runs"]:
            rid = r["run_id"]
            summ = _json(results / "val" / f"{rid}_summary.json")
            val_models[rid] = {"multilabel": summ["multilabel"] if summ else None,
                               "per_label": _csv(results / "val" / f"{rid}_per_label.csv")}
    return {"validation": val, "validation_models": val_models or None, "test": test_view,
            "figures": {"val": _figures(results, "val"), "test": _figures(results, "test"),
                        "gradcam": _figures(results, "gradcam")}}


def label_names(codes: list[str]) -> list[dict]:
    return [{"code": c, "name": full_name(c)} for c in codes]
