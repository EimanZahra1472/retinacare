"""Weight-randomisation sanity check for Grad-CAM (Adebayo et al., 2018), on VALIDATION images.

  python scripts/gradcam_sanity.py --run E3_densenet_weighted_bce --data-root data/fundus

Images: the first --n validation images (split order) that have at least one true label. For each,
the label explained is the trained model's highest-scoring label, fixed before any randomisation.
The trained weights are re-initialised cumulatively from the classifier towards the input, and each
step's Grad-CAM map is compared with the trained model's map (Spearman rank correlation).

Outputs (results/gradcam/): sanity_<run>.csv (one row per image and step), sanity_<run>.json
(summary), fig_sanity_<run>.png (maps for the first few images).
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
from retinacare.explain.gradcam import overlay
from retinacare.explain.sanity import cascading_randomisation
from retinacare.models import build_model
from retinacare.utils import nan_to_none, write_json

ROOT = Path(__file__).resolve().parents[1]
DISCLAIMER = "Academic and educational use only. Not a diagnosis. Grad-CAM shows model attention, not lesions."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs-root", default=str(ROOT / "runs"))
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--show", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    labels = read_label_info(args.data_root)
    ds = FundusDataset(args.data_root, "val")
    ck = torch.load(Path(args.runs_root) / args.run / "checkpoints" / "best.pt", map_location="cpu",
                    weights_only=False)
    model = build_model(ck["config"]["model"]["name"], labels.num_labels, pretrained=False)
    model.load_state_dict(ck["model"])
    model.eval()

    images, label_idx, rows = [], [], []
    for i in range(len(ds)):
        x, y, row = ds[i]
        if y.sum() == 0:
            continue
        with torch.no_grad():
            j = int(model(x[None])[0].argmax())
        images.append(x[None]); label_idx.append(j); rows.append(int(row))
        if len(images) == args.n:
            break

    res = cascading_randomisation(model, images, label_idx, seed=args.seed)
    out = Path(args.results_root) / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([{"row": r, "label": labels.codes[j], "step": s["step"], "spearman": sim}
                          for s in res["steps"] for r, j, sim in zip(rows, label_idx, s["similarity"])])
    table.to_csv(out / f"sanity_{args.run}.csv", index=False)
    summary = {"run_id": args.run, "split": "val", "n_images": len(images), "seed": args.seed,
               "method": "cascading model-parameter randomisation (Adebayo et al., 2018); "
                         "Spearman rank correlation with the trained model's Grad-CAM map",
               "steps": [{k: s[k] for k in ("step", "mean_similarity", "n_valid", "n_all_zero")}
                         for s in res["steps"]]}
    for s in summary["steps"]:
        v = table[table.step == s["step"]]["spearman"].dropna()
        s["median_similarity"] = float(v.median()) if len(v) else None
    write_json(nan_to_none(summary), out / f"sanity_{args.run}.json")

    k = min(args.show, len(images))
    nrow = 2 + len(res["steps"])
    fig, axes = plt.subplots(nrow, k, figsize=(2.4 * k, 2.35 * nrow), squeeze=False)
    for c in range(k):
        img = (denormalize(images[c][0]).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        axes[0, c].imshow(img); axes[0, c].set_title(f"label {labels.codes[label_idx[c]]}", fontsize=8)
        axes[1, c].imshow(overlay(img, res["trained_maps"][c])); axes[1, c].set_title("trained model", fontsize=8)
        for r, s in enumerate(res["steps"], start=2):
            sim = s["similarity"][c]
            axes[r, c].imshow(overlay(img, s["maps"][c]))
            axes[r, c].set_title(f"random: {s['step']}\nrho {sim:.2f}" if sim == sim else
                                 f"random: {s['step']}\n(empty map)", fontsize=7)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"Grad-CAM weight-randomisation check, {args.run}, validation images\n{DISCLAIMER}", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(out / f"fig_sanity_{args.run}.png", dpi=130)
    for s in summary["steps"]:
        print(f"{s['step']:42s} mean rho {s['mean_similarity']:.3f}  median {s['median_similarity']:.3f}  "
              f"empty maps {s['n_all_zero']}/{len(images)}")
    print("wrote", out / f"sanity_{args.run}.json")


if __name__ == "__main__":
    main()
