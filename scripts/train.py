"""Train one experiment from a YAML config (train + val splits only).

  python scripts/train.py --config configs/e1_densenet.yaml --data-root data/fundus --runs-root runs

Re-running the same command resumes from runs/<run_id>/checkpoints/last.pt,
or skips the run if it already finished.
"""
from __future__ import annotations

import argparse
import sys

from retinacare.training.trainer import load_config, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--device", default=None)
    # smoke-test helpers (only with configs that have smoke: true)
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--max-val-samples", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if cfg["data"].get("augment") is None:
        sys.exit(f"{args.config}: data.augment is not set. Choose it from the E1 vs E2 "
                 "validation comparison and record the decision in docs/decisions.md first.")
    subset = args.max_train_samples is not None or args.max_val_samples is not None
    if subset and not cfg.get("smoke", False):
        sys.exit("Subset options are only allowed with smoke-test configs (smoke: true).")
    train(cfg, args.data_root, args.runs_root, device_name=args.device,
          max_train_samples=args.max_train_samples, max_val_samples=args.max_val_samples,
          num_workers=args.num_workers)


if __name__ == "__main__":
    main()
