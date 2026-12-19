"""Error analysis from SAVED predictions (no model run, no dataset loading).

  # development, on val:
  python scripts/error_analysis.py --run E0_baseline_cnn --split val
  # after the one test evaluation (reads results/test/<run>_test_predictions.npz):
  python scripts/error_analysis.py --run <final_run_id> --split test

Thresholds: results/thresholds/<run>.json (tuned on val). Outputs in
results/error_analysis/<split>/<run>_*:
  label_errors.csv      per label: support, TP, FP, FN, F1, and whether it was ever predicted
  missed_vs_predicted.csv  "true label X missed while label Y was predicted instead" counts
  worst_cases.csv       most confident false positives and false negatives (row index, label,
                        score, threshold), input for Grad-CAM figures (val) and the report
  normals_flagged.csv   images with NO true label that got >= 1 predicted label
  summary.json          short numbers used in the report text
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from retinacare.evaluation.metrics import per_label_metrics, sigmoid
from retinacare.evaluation.thresholds import thresholds_array
from retinacare.utils import nan_to_none, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    args = ap.parse_args()
    RES = Path(args.results_root)

    if args.split == "val":
        f = Path(args.runs_root) / args.run / "val_predictions.npz"
    else:
        f = RES / "test" / f"{args.run}_test_predictions.npz"
        if not (RES / "test" / "test_metrics.json").exists():
            raise SystemExit("Test predictions exist only after scripts/evaluate_test.py. Not run yet.")
    th = json.loads((RES / "thresholds" / f"{args.run}.json").read_text())
    thr = thresholds_array(th)
    codes = [r["label"] for r in sorted(th["labels"], key=lambda r: r["index"])]
    d = np.load(f)
    y, s, rows = d["labels"], sigmoid(d["logits"]), d["rows"]
    p = (s >= thr).astype(np.int64)
    out = RES / "error_analysis" / args.split
    out.mkdir(parents=True, exist_ok=True)

    pl = per_label_metrics(y, s, thr, codes)
    pl["ever_predicted"] = p.sum(axis=0) > 0
    pl.to_csv(out / f"{args.run}_label_errors.csv", index=False)

    subst = Counter()
    for i in range(len(y)):
        missed = np.where((y[i] == 1) & (p[i] == 0))[0]
        spurious = np.where((y[i] == 0) & (p[i] == 1))[0]
        for a in missed:
            for b in spurious:
                subst[(codes[a], codes[b])] += 1
    pd.DataFrame([{"true_label_missed": a, "predicted_instead": b, "images": n}
                  for (a, b), n in subst.most_common()]).to_csv(out / f"{args.run}_missed_vs_predicted.csv",
                                                                 index=False)

    fp_i, fp_j = np.where((y == 0) & (p == 1))
    fn_i, fn_j = np.where((y == 1) & (p == 0))
    cases = [{"kind": "false_positive", "row": int(rows[i]), "label": codes[j], "score": float(s[i, j]),
              "threshold": float(thr[j]), "true_labels": "+".join(codes[k] for k in np.where(y[i])[0]) or "none"}
             for i, j in zip(fp_i, fp_j)]
    cases += [{"kind": "false_negative", "row": int(rows[i]), "label": codes[j], "score": float(s[i, j]),
               "threshold": float(thr[j]), "true_labels": "+".join(codes[k] for k in np.where(y[i])[0])}
              for i, j in zip(fn_i, fn_j)]
    cdf = pd.DataFrame(cases, columns=["kind", "row", "label", "score", "threshold", "true_labels"])
    worst = pd.concat([cdf[cdf.kind == "false_positive"].nlargest(args.top, "score"),
                       cdf[cdf.kind == "false_negative"].nsmallest(args.top, "score")])
    worst.to_csv(out / f"{args.run}_worst_cases.csv", index=False)

    normal = y.sum(axis=1) == 0
    flagged = normal & (p.sum(axis=1) > 0)
    pd.DataFrame([{"row": int(rows[i]), "predicted": "+".join(codes[k] for k in np.where(p[i])[0])}
                  for i in np.where(flagged)[0]]).to_csv(out / f"{args.run}_normals_flagged.csv", index=False)

    sup = pl[pl["support"] >= 5]
    write_json(nan_to_none({
        "run_id": args.run, "split": args.split,
        "note": "val: thresholds tuned on the same images (optimistic)" if args.split == "val"
        else "test: frozen val-tuned thresholds",
        "n_images": int(len(y)), "false_positives": int(len(fp_i)), "false_negatives": int(len(fn_i)),
        "labels_with_positives_never_predicted": pl[(pl.support > 0) & ~pl.ever_predicted]["label"].tolist(),
        "supported_labels_lowest_f1": sup.nsmallest(5, "f1")[["label", "support", "f1"]].to_dict("records"),
        "normal_images": int(normal.sum()), "normal_images_flagged": int(flagged.sum()),
        "top_missed_vs_predicted": [{"missed": a, "predicted": b, "images": n}
                                    for (a, b), n in subst.most_common(10)],
    }), out / f"{args.run}_summary.json")
    print(f"wrote {out}/{args.run}_*")


if __name__ == "__main__":
    main()
