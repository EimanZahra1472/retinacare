"""Development evaluation on the VALIDATION split (no test data anywhere here).

For every finished run in runs/ (smoke runs are skipped):
  1. tune decision thresholds on its saved val predictions (best epoch)
     -> results/thresholds/<run_id>.json (with the checkpoint's sha256, so the
        test script can check it evaluates exactly this checkpoint);
  2. label-wise metrics + P10 image-level multi-label analysis on val
     -> results/val/<run_id>_*.{csv,json};
  3. one comparison table and figures for all runs -> results/val/.

These numbers drive development decisions (augmentation for E3/E4, final model).
They are optimistic in two ways, both stated in the outputs: the best epoch
was picked on val, and the thresholds are tuned on the same val images. The
threshold-free metrics (PR-AUC, ROC-AUC) are only affected by the first.

  python scripts/evaluate_val.py --data-root data/fundus --runs-root runs
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from retinacare.data.dataset import read_label_info
from retinacare.evaluation import plots
from retinacare.evaluation.metrics import sigmoid
from retinacare.evaluation.report import evaluate_and_write
from retinacare.evaluation.thresholds import thresholds_array, tune_thresholds
from retinacare.utils import write_json

ROOT = Path(__file__).resolve().parents[1]
MIN_SUPPORT = 5            # docs/decisions.md: "supported" = >= 5 positives in the evaluated split
MIN_VAL_POS_OWN_THRESHOLD = 5
NOTE = ("VALIDATION split. Optimistic: best epoch chosen on val; thresholds tuned on these same val "
        "images. For development decisions only, not a final result.")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--out", default=str(ROOT / "results" / "val"))
    ap.add_argument("--thresholds-out", default=str(ROOT / "results" / "thresholds"))
    ap.add_argument("--include-smoke", action="store_true", help="pipeline check only")
    args = ap.parse_args()

    if args.include_smoke and (Path(args.out) == ROOT / "results" / "val"
                               or Path(args.thresholds_out) == ROOT / "results" / "thresholds"):
        raise SystemExit("--include-smoke needs --out and --thresholds-out outside results/ "
                         "(smoke numbers must never sit next to results).")
    labels = read_label_info(args.data_root)
    out, thr_out = Path(args.out), Path(args.thresholds_out)
    rows, histories, by_group, matrices = [], {}, [], {}
    for status in sorted(Path(args.runs_root).glob("*/status.json")):
        run_dir = status.parent
        run_id = run_dir.name
        st = json.loads(status.read_text())
        if st.get("smoke_test") and not args.include_smoke:
            continue
        if not st.get("finished"):
            print(f"{run_id}: not finished, skipped")
            continue
        vp = np.load(run_dir / "val_predictions.npz")
        y, scores = vp["labels"], sigmoid(vp["logits"])
        th = tune_thresholds(y, scores, labels.codes, min_val_positives=MIN_VAL_POS_OWN_THRESHOLD)
        ckpt = run_dir / "checkpoints" / "best.pt"
        th.update({"run_id": run_id, "best_epoch": int(vp["epoch"]),
                   "checkpoint_sha256": sha256(ckpt) if ckpt.exists() else None})
        write_json(th, thr_out / f"{run_id}.json")
        res = evaluate_and_write(out, run_id, "val", y, scores, thresholds_array(th), labels.codes,
                                 MIN_SUPPORT, note=NOTE)
        lw, eb = res["label_wise"], res["multilabel"]["example_based"]
        rows.append({
            "run_id": run_id, "best_epoch": st["best_epoch"], "epochs_run": st["epochs_run"],
            "val_macro_pr_auc_all": lw["macro_pr_auc_all"], "n_labels_all": lw["macro_pr_auc_all_n"],
            "val_macro_pr_auc_supported": lw["macro_pr_auc_supported"],
            "n_labels_supported": lw["macro_pr_auc_supported_n"],
            "val_macro_roc_auc_supported": lw["macro_roc_auc_supported"],
            "val_macro_f1_supported": lw["macro_f1_supported"], "val_micro_f1": lw["micro_f1"],
            "val_sample_f1": eb["sample_f1"], "val_sample_f1_labelled": eb["sample_f1_labelled"],
            "val_hamming_loss": eb["hamming_loss"],
            "val_hamming_all_negative_reference": eb["hamming_loss_all_negative"],
            "val_exact_match": eb["exact_match"],
        })
        histories[run_id] = json.loads((run_dir / "history.json").read_text())
        g = pd.read_csv(out / f"{run_id}_by_true_count.csv")
        g["model"] = run_id
        by_group.append(g)
        matrices[run_id] = pd.read_csv(out / f"{run_id}_count_confusion.csv", index_col=0)
        print(f"{run_id}: val macro PR-AUC {lw['macro_pr_auc_all']:.4f} ({lw['macro_pr_auc_all_n']} labels), "
              f"sample F1 {eb['sample_f1']:.4f}")

    if not rows:
        print("No finished runs found. Not run yet.")
        return
    pd.DataFrame(rows).to_csv(out / "val_comparison.csv", index=False)
    write_json({"note": NOTE, "min_support": MIN_SUPPORT, "runs": rows}, out / "val_comparison.json")
    plots.training_curves(histories, out / "fig_training_curves.png")
    g = pd.concat(by_group)
    g = g[g["n_images"] > 0]
    plots.grouped_bars(g, "true_labels", "sample_f1", "model",
                       "Val sample F1 by number of true labels per image", out / "fig_by_true_count_sample_f1.png")
    plots.grouped_bars(g, "true_labels", "exact_match", "model",
                       "Val exact-match ratio by number of true labels per image",
                       out / "fig_by_true_count_exact_match.png")
    for run_id, m in matrices.items():
        plots.count_matrix(m, f"{run_id} (val): number of labels", out / f"fig_{run_id}_count_confusion.png")
    print(f"wrote {out / 'val_comparison.csv'} and figures; thresholds in {thr_out}")


if __name__ == "__main__":
    main()
