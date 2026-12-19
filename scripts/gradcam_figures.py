"""Grad-CAM figures for the report, on VALIDATION images.

  python scripts/gradcam_figures.py --run <run_id> --data-root data/fundus [--compare E0_baseline_cnn]

Picks cases from results/error_analysis/val/<run>_worst_cases.csv (confident
false positives / false negatives) plus true positives of the most frequent
labels, and draws: image | Grad-CAM overlay for the label in question, with
the model score, the val-tuned threshold and the true labels. With --compare,
a second overlay row shows the other model on the same image and label.

Grad-CAM shows which regions most increased the model's score for one label.
It is not a lesion map and not evidence of disease.
Academic and educational use only. Not a diagnosis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from retinacare.data.dataset import FundusDataset, read_label_info
from retinacare.data.preprocessing import denormalize
from retinacare.evaluation.thresholds import thresholds_array
from retinacare.explain.gradcam import GradCAM, overlay
from retinacare.models import build_model

ROOT = Path(__file__).resolve().parents[1]
DISCLAIMER = "Academic and educational use only. Not a diagnosis. Grad-CAM shows model attention, not lesions."


def load(run_id: str, runs_root: Path, k: int):
    ck = torch.load(runs_root / run_id / "checkpoints" / "best.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["config"]["model"]["name"], k, pretrained=False)
    m.load_state_dict(ck["model"])
    return m.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--compare", default=None)
    ap.add_argument("--n-each", type=int, default=3)
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    args = ap.parse_args()
    RES = Path(args.results_root)

    labels = read_label_info(args.data_root)
    ds = FundusDataset(args.data_root, "val")
    pos_of_row = {int(r): i for i, r in enumerate(ds.rows)}
    runs_root = Path(args.runs_root)
    models = {args.run: load(args.run, runs_root, labels.num_labels)}
    if args.compare:
        models[args.compare] = load(args.compare, runs_root, labels.num_labels)
    thr = {r: thresholds_array(json.loads((RES / "thresholds" / f"{r}.json").read_text()))
           for r in models}

    worst = pd.read_csv(RES / "error_analysis" / "val" / f"{args.run}_worst_cases.csv")
    picks = []
    for kind in ("false_positive", "false_negative"):
        picks += [(kind, int(r.row), r.label) for r in worst[worst.kind == kind].head(args.n_each).itertuples()]
    # true positives of the most frequent val labels
    vp = np.load(runs_root / args.run / "val_predictions.npz")
    s = 1 / (1 + np.exp(-vp["logits"]))
    for j in np.argsort(-vp["labels"].sum(axis=0))[: args.n_each]:
        hits = np.where((vp["labels"][:, j] == 1) & (s[:, j] >= thr[args.run][j]))[0]
        if len(hits):
            i = hits[np.argmax(s[hits, j])]
            picks.append(("true_positive", int(vp["rows"][i]), labels.codes[j]))

    out = RES / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    nrow = len(models) + 1
    fig, axes = plt.subplots(nrow, len(picks), figsize=(2.6 * len(picks), 2.9 * nrow), squeeze=False)
    for c, (kind, row, code) in enumerate(picks):
        x, y, _ = ds[pos_of_row[row]]
        j = labels.codes.index(code)
        img = (denormalize(x).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        true = "+".join(labels.codes[k] for k in np.where(y.numpy() == 1)[0]) or "none"
        axes[0, c].imshow(img)
        axes[0, c].set_title(f"{kind.replace('_', ' ')}\nlabel {code} | true: {true}", fontsize=7)
        for r, (rid, m) in enumerate(models.items(), start=1):
            cam, logit = GradCAM(m)(x[None], j)
            score = 1 / (1 + np.exp(-logit))
            axes[r, c].imshow(overlay(img, cam))
            axes[r, c].set_title(f"{rid}\nscore {score:.2f} (thr {thr[rid][j]:.2f})", fontsize=7)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(DISCLAIMER, fontsize=8, y=0.995)
    fig.tight_layout(h_pad=2.0)
    name = f"gradcam_val_{args.run}" + (f"_vs_{args.compare}" if args.compare else "") + ".png"
    fig.savefig(out / name, dpi=150)
    pd.DataFrame(picks, columns=["kind", "row", "label"]).to_csv(out / name.replace(".png", ".csv"), index=False)
    print(f"wrote {out / name}")


if __name__ == "__main__":
    main()
