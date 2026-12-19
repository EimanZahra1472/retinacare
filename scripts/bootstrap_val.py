"""Paired bootstrap on the VALIDATION split for two runs (e.g. the E1 vs E2 augmentation decision).

Reads each run's saved val_predictions.npz and its val-tuned thresholds; does not load the test split.
Both runs are scored on the same resampled images, so the CI of the difference is paired.
Validation was also used to pick the best epoch and the thresholds, so these intervals are optimistic.

    python scripts/bootstrap_val.py E1_densenet_bce E2_densenet_aug_bce
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retinacare.evaluation.bootstrap import bootstrap_ci  # noqa: E402
from retinacare.evaluation.metrics import sigmoid  # noqa: E402
from retinacare.evaluation.thresholds import thresholds_array  # noqa: E402

METRICS = ["macro_pr_auc_all", "macro_pr_auc_supported", "macro_f1_supported", "micro_f1", "sample_f1", "exact_match"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--thresholds-root", default=str(ROOT / "results" / "thresholds"))
    ap.add_argument("--out", default=str(ROOT / "results" / "val"))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    y, scores, th = None, {}, {}
    for rid in (args.run_a, args.run_b):
        d = np.load(Path(args.runs_root) / rid / "val_predictions.npz")
        if y is None:
            y, rows = d["labels"], d["rows"]
        elif not (np.array_equal(rows, d["rows"]) and np.array_equal(y, d["labels"])):
            raise SystemExit("the two runs were not scored on the same validation images in the same order")
        scores[rid] = sigmoid(d["logits"])
        th[rid] = thresholds_array(json.loads((Path(args.thresholds_root) / f"{rid}.json").read_text(encoding="utf-8")))

    res = bootstrap_ci(y, scores, th, METRICS, n_boot=args.n_boot, seed=args.seed,
                       diff_pairs=[(args.run_a, args.run_b)], min_support=5)
    res.update(split="val", note="Validation split; also used for epoch and threshold choice, so optimistic.")
    out = Path(args.out) / f"bootstrap_{args.run_b}_vs_{args.run_a}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for k, v in res["differences"][f"{args.run_b} - {args.run_a}"].items():
        print(f"{args.run_b} - {args.run_a}  {k:24s} 95% CI [{v['low']:+.4f}, {v['high']:+.4f}]")
    print("wrote", out)


if __name__ == "__main__":
    main()
