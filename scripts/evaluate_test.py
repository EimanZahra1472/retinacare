"""THE one final evaluation on the TEST split. The only file allowed to load test data.

  python scripts/evaluate_test.py --data-root data/fundus --runs-root runs

Preconditions (checked; the script stops if any fails):
  - configs/frozen.yaml has frozen: true and a final_run_id;
  - configs/frozen.yaml and results/thresholds/<run_id>.json of every evaluated run are
    tracked by git and unmodified, and src/, scripts/, configs/ have no uncommitted changes
    (so the commit hash recorded below fully describes what was evaluated);
  - each checkpoint's sha256 equals the one written next to its val-tuned thresholds;
  - results/test/test_metrics.json does not exist yet (one evaluation only).

Outputs (results/test/): per model the label-wise and P10 image-level analysis
(same files as results/val/, plus per-label metrics at the fixed 0.5 threshold), a comparison
table of all runs (test_comparison.csv), bootstrap 95% CIs per run and paired differences
(configs/frozen.yaml paired_differences, default: each run vs E0), figures, and test_metrics.json (written last, as the "done" marker).
Test predictions are saved as .npz (gitignored) for the error analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from retinacare.data.dataset import FundusDataset, load_split_labels, read_label_info
from retinacare.evaluation import plots
from retinacare.evaluation.bootstrap import bootstrap_ci
from retinacare.evaluation.metrics import prevalence_reference_scores, sigmoid, summarize
from retinacare.evaluation.report import evaluate_and_write
from retinacare.evaluation.thresholds import thresholds_array
from retinacare.models import build_model
from retinacare.training.trainer import predict_logits
from retinacare.utils import env_info, git_info, nan_to_none, write_json

ROOT = Path(__file__).resolve().parents[1]
BOOT_METRICS = ["macro_pr_auc_all", "macro_pr_auc_supported", "macro_roc_auc_supported", "macro_f1_all",
                "macro_f1_supported", "micro_f1", "sample_f1", "sample_f1_labelled", "hamming_loss", "exact_match"]
TABLE = [("label_wise", "macro_pr_auc_all"), ("label_wise", "macro_pr_auc_all_n"),
         ("label_wise", "macro_pr_auc_supported"), ("label_wise", "macro_pr_auc_supported_n"),
         ("label_wise", "macro_roc_auc_supported"), ("label_wise", "macro_roc_auc_supported_n"),
         ("label_wise", "macro_f1_all"), ("label_wise", "macro_f1_all_n"),
         ("label_wise", "macro_f1_supported"), ("label_wise", "macro_f1_supported_n"),
         ("label_wise", "macro_precision_supported"), ("label_wise", "macro_recall_supported"),
         ("label_wise", "micro_f1"), ("example_based", "sample_f1"), ("example_based", "sample_f1_labelled"),
         ("example_based", "hamming_loss"), ("example_based", "hamming_loss_all_negative"),
         ("example_based", "exact_match")]


def comparison_table(results: dict, run_ids: list[str]) -> pd.DataFrame:
    """One row per model: tuned-threshold metrics, plus macro/micro F1 at the fixed 0.5 threshold."""
    rows = []
    for rid in run_ids:
        r = results[rid]
        row = {"run_id": rid}
        for part, key in TABLE:
            src = r["label_wise"] if part == "label_wise" else r["multilabel"]["example_based"]
            row[key] = src.get(key)
        at05 = r["at_threshold_0.5"]
        row["macro_f1_supported@0.5"] = at05["label_wise"]["macro_f1_supported"]
        row["micro_f1@0.5"] = at05["label_wise"]["micro_f1"]
        row["sample_f1@0.5"] = at05["multilabel"]["example_based"]["sample_f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def require_committed(rel: str) -> None:
    try:
        git("ls-files", "--error-unmatch", rel)
    except subprocess.CalledProcessError:
        raise SystemExit(f"{rel} is not committed. Commit frozen choices and thresholds first.")
    if git("status", "--porcelain", "--", rel):
        raise SystemExit(f"{rel} has uncommitted changes. Commit it first.")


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
    ap.add_argument("--out", default=str(ROOT / "results" / "test"))
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    if (out / "test_metrics.json").exists():
        raise SystemExit(f"{out / 'test_metrics.json'} exists: the test set has already been evaluated. "
                         "It is evaluated once. Do not re-run to change the outcome.")
    frozen_rel = "configs/frozen.yaml"
    fz = yaml.safe_load((ROOT / frozen_rel).read_text(encoding="utf-8"))
    if not fz.get("frozen") or not fz.get("final_run_id"):
        raise SystemExit("configs/frozen.yaml: set final_run_id (chosen on val) and frozen: true, then commit.")
    require_committed(frozen_rel)
    if git("status", "--porcelain", "--untracked-files=no", "--", "src", "scripts", "configs"):
        raise SystemExit("Uncommitted changes in src/, scripts/ or configs/. Commit first.")
    baseline, final = fz["baseline_run_id"], fz["final_run_id"]
    run_ids = list(dict.fromkeys([baseline, final, *fz.get("other_run_ids", [])]))
    # paired differences "b - a", fixed in frozen.yaml before the test run; default: every run vs the baseline
    pairs = [tuple(p) for p in fz.get("paired_differences") or [(baseline, r) for r in run_ids if r != baseline]]
    for a, b in pairs:
        if a not in run_ids or b not in run_ids:
            raise SystemExit(f"paired_differences: {a} or {b} is not an evaluated run.")
    min_support = int(fz["min_support"])

    thresholds, ckpts = {}, {}
    for rid in run_ids:
        rel = f"results/thresholds/{rid}.json"
        require_committed(rel)
        th = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        ckpt = Path(args.runs_root) / rid / "checkpoints" / "best.pt"
        if not ckpt.exists():
            raise SystemExit(f"missing {ckpt}")
        if th.get("checkpoint_sha256") != sha256(ckpt):
            raise SystemExit(f"{ckpt} is not the checkpoint the thresholds of {rid} were tuned for.")
        thresholds[rid], ckpts[rid] = thresholds_array(th), ckpt

    # ---- the test split is loaded here, and only here
    labels = read_label_info(args.data_root)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    test_ds = FundusDataset(args.data_root, "test", augment=False, allow_test=True)
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    y_test = load_split_labels(args.data_root, "test", allow_test=True)
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    out.mkdir(parents=True, exist_ok=True)

    scores, results, frames = {}, {}, {}
    for rid in run_ids:
        ck = torch.load(ckpts[rid], map_location=device, weights_only=False)
        model = build_model(ck["config"]["model"]["name"], labels.num_labels, pretrained=False)
        model.load_state_dict(ck["model"])
        model.to(device)
        logits, y, rows = predict_logits(model, loader, device, amp=False)
        assert np.array_equal(y, y_test), "label order mismatch"
        np.savez(out / f"{rid}_test_predictions.npz", logits=logits, labels=y, rows=rows)
        scores[rid] = sigmoid(logits)
        results[rid] = evaluate_and_write(out, rid, "test", y, scores[rid], thresholds[rid], labels.codes,
                                          min_support, note="TEST split, frozen val-tuned thresholds.", at_05=True)
        frames[rid] = pd.read_csv(out / f"{rid}_per_label.csv")
        print(f"{rid}: done")

    # trivial reference: every image gets each label's TRAIN prevalence (ROC-AUC 0.5, PR-AUC = positive rate)
    train_y = load_split_labels(args.data_root, "train")
    ref = summarize(y_test, prevalence_reference_scores(train_y, len(y_test)), 0.5, labels.codes, min_support)

    boot = bootstrap_ci(y_test, scores, thresholds, BOOT_METRICS, n_boot=int(fz["bootstrap"]["n_boot"]),
                        seed=int(fz["bootstrap"]["seed"]),
                        diff_pairs=pairs, min_support=min_support)
    comparison_table(results, run_ids).to_csv(out / "test_comparison.csv", index=False)

    # figures (tables are the CSV/JSON files next to them)
    plots.per_label_f1_comparison({baseline: frames[baseline], final: frames[final]}, min_support,
                                  out / "fig_per_label_f1_E0_vs_final.png")
    g = []
    for rid in (baseline, final):
        d = pd.read_csv(out / f"{rid}_by_true_count.csv")
        d["model"] = rid
        g.append(d[d["n_images"] > 0])
    g = pd.concat(g)
    plots.grouped_bars(g, "true_labels", "sample_f1", "model", "Test sample F1 by number of true labels",
                       out / "fig_by_true_count_sample_f1.png")
    plots.grouped_bars(g, "true_labels", "exact_match", "model", "Test exact-match ratio by number of true labels",
                       out / "fig_by_true_count_exact_match.png")
    for rid in (baseline, final):
        plots.count_matrix(pd.read_csv(out / f"{rid}_count_confusion.csv", index_col=0),
                           f"{rid} (test): number of labels", out / f"fig_{rid}_count_confusion.png")

    write_json(nan_to_none({
        "split": "test", "evaluated_once": True, "started": started,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "git": git_info(ROOT), "env": env_info(),
        "frozen": fz, "n_images": int(len(y_test)), "min_support": min_support,
        "models": {rid: results[rid] for rid in run_ids},
        "prevalence_reference": ref,
        "bootstrap": boot,
    }), out / "test_metrics.json")
    print(f"wrote {out / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
