"""Choose the "Try a sample" images for the app, from VALIDATION images only, by a fixed rule.

Reads the final model's saved validation predictions (runs/<final>/val_predictions.npz, best epoch)
and its committed thresholds; writes configs/demo_samples.json. No model is run, the test split is
never read. The rule (one image per case, first in validation order unless named):
  1. all_found   : 002088 (used in the demo since 2026-12-19; 3 true labels, all predicted)
  2. missed      : 001920 (used in the demo since 2026-12-19; true labels missed, others predicted)
  3. clean       : first image with no true label and no predicted label
  4. single      : first image with exactly one true label, predicted exactly
  5. partial     : first image with 2+ true labels where some but not all were predicted
  6. false_alarm : first image with no true label but at least one predicted label

    python scripts/pick_demo_samples.py --data-root data/fundus
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from retinacare.data.dataset import read_label_info, read_split_paths, split_indices

ROOT = Path(__file__).resolve().parents[1]
NAMED = {"all_found": "images/002088.tiff", "missed": "images/001920.tiff"}
CAPTIONS = {
    "all_found": "Three labels, all found",
    "missed": "A wrong prediction",
    "clean": "No label, none predicted",
    "single": "One label, found",
    "partial": "Several labels, some found",
    "false_alarm": "No label, but one predicted",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/fundus")
    args = ap.parse_args()
    fz = yaml.safe_load((ROOT / "configs" / "frozen.yaml").read_text(encoding="utf-8"))
    run = fz["final_run_id"]
    th = json.loads((ROOT / "results" / "thresholds" / f"{run}.json").read_text(encoding="utf-8"))
    d = np.load(ROOT / "runs" / run / "val_predictions.npz")
    assert int(d["epoch"]) == int(th["best_epoch"]), "val predictions are not from the selected epoch"
    codes = read_label_info(args.data_root).codes
    t = np.array([l["threshold"] for l in th["labels"]])
    assert [l["label"] for l in th["labels"]] == list(codes)
    paths = read_split_paths(args.data_root, "val")
    rows = split_indices(args.data_root, "val")
    assert np.array_equal(rows, d["rows"]), "row order differs from the validation split"
    y = d["labels"].astype(bool)
    p = 1 / (1 + np.exp(-d["logits"])) >= t
    hit = (y & p).sum(1)
    n_true, n_pred = y.sum(1), p.sum(1)

    def first(mask: np.ndarray) -> int:
        return int(np.flatnonzero(mask)[0])

    pick = {k: paths.index(v) for k, v in NAMED.items()}
    pick["clean"] = first((n_true == 0) & (n_pred == 0))
    pick["single"] = first((n_true == 1) & (y == p).all(1))
    pick["partial"] = first((n_true >= 2) & (hit > 0) & (hit < n_true))
    pick["false_alarm"] = first((n_true == 0) & (n_pred > 0))
    out = []
    for kind in CAPTIONS:
        i = pick[kind]
        out.append({"kind": kind, "caption": CAPTIONS[kind], "path": paths[i], "filename": Path(paths[i]).name,
                    "true_labels": [codes[j] for j in np.flatnonzero(y[i])],
                    "predicted_val": [codes[j] for j in np.flatnonzero(p[i])]})
    res = {"split": "val", "source": f"runs/{run}/val_predictions.npz (epoch {int(d['epoch'])}) and "
                                     f"results/thresholds/{run}.json", "rule": __doc__.split("\n\n")[1].strip(),
           "samples": out}
    (ROOT / "configs" / "demo_samples.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for s in out:
        print(f"{s['kind']:12s} {s['filename']}  true={s['true_labels']}  predicted={s['predicted_val']}")


if __name__ == "__main__":
    main()
