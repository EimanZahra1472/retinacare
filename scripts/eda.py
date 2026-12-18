"""Exploratory data analysis of MedIMeta fundus (multi-label task).

Outputs (results/eda/):
  label_table.csv          index, code, full name, positives per split, prevalence
  split_summary.json       sizes, label-count stats, zero-label images, rare-label counts,
                           splits/ vs original_splits/, integrity checks
  fig_label_counts.png     training positives per label (log scale)
  fig_labels_per_image.png labels per image, per split (incl. zero labels)
  fig_cooccurrence.png     label co-occurrence counts in train
  fig_sample_grid.png      sample images with their labels      (needs images)

Test-split label COUNTS are reported because the brief asks for positives per
split; they are descriptive only and are not used for any modelling choice.
Image checks (corrupt files, exact duplicates across splits) need the full
image folder; run with --check-images where the images are available.

  python scripts/eda.py --data-root data/fundus --out results/eda --check-images
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from PIL import Image

from retinacare.data.dataset import read_all_labels, read_label_info, read_split_paths, split_indices
from retinacare.data.labels import RFMID_CITATION

SPLITS = ("train", "val", "test")
COLORS = {"train": "#257de0", "val": "#f47230", "test": "#00b894"}  # fixed categorical order
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150})


def label_table(root: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    info = read_label_info(root)
    y_all = read_all_labels(root)
    ys = {s: y_all[split_indices(root, s)] for s in SPLITS}
    rows = []
    for j, (code, name) in enumerate(zip(info.codes, info.names)):
        r = {"index": j, "code": code, "full_name": name}
        for s in SPLITS:
            r[f"{s}_pos"] = int(ys[s][:, j].sum())
        r["total_pos"] = sum(r[f"{s}_pos"] for s in SPLITS)
        for s in SPLITS:
            r[f"{s}_prevalence"] = round(r[f"{s}_pos"] / len(ys[s]), 5)
        rows.append(r)
    return pd.DataFrame(rows), ys


def fig_label_counts(df: pd.DataFrame, out: Path) -> None:
    d = df.sort_values("train_pos")
    fig, ax = plt.subplots(figsize=(7, 9))
    vals = d["train_pos"].clip(lower=0.8)  # 0 cannot sit on a log axis; labelled "0"
    ax.barh(d["code"], vals, color=COLORS["train"], height=0.7)
    for y, v in enumerate(d["train_pos"]):
        ax.text(max(v, 0.8) * 1.08, y, str(v), va="center", fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("Positive images in train (log scale)")
    ax.set_title(f"Training positives per label (n = {int(df['train_pos'].sum())} positive "
                 f"labels over 1,920 images)", loc="left")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_labels_per_image(ys: dict[str, np.ndarray], out: Path) -> pd.DataFrame:
    counts = {s: np.bincount(y.sum(1), minlength=1) for s, y in ys.items()}
    m = max(len(c) for c in counts.values())
    table = pd.DataFrame({s: np.pad(c, (0, m - len(c))) for s, c in counts.items()})
    table.index.name = "labels_per_image"
    frac = table / table.sum()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.26
    x = np.arange(m)
    for i, s in enumerate(SPLITS):
        ax.bar(x + (i - 1) * w, frac[s], width=w - 0.02, color=COLORS[s], label=f"{s} (n={len(ys[s])})")
    ax.set_xticks(x)
    ax.set_xlabel("Number of labels on the image (0 = no label, i.e. normal)")
    ax.set_ylabel("Share of images in split")
    ax.set_title("Labels per image", loc="left")
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return table


def fig_cooccurrence(y: np.ndarray, codes: list[str], out: Path) -> pd.DataFrame:
    keep = np.where(y.sum(0) > 0)[0]
    c = (y[:, keep].T @ y[:, keep]).astype(float)
    labels = [codes[i] for i in keep]
    fig, ax = plt.subplots(figsize=(9.5, 8.5))
    masked = np.where(c > 0, c, np.nan)
    im = ax.imshow(masked, cmap="Blues", norm=LogNorm(vmin=0.4, vmax=np.nanmax(masked)))
    ax.set_facecolor("#ffffff")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(labels)), labels, fontsize=6.5)
    ax.set_title("Label co-occurrence in train (diagonal = label count; blank = never together)",
                 loc="left")
    fig.colorbar(im, ax=ax, shrink=0.7, label="images (log scale)")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(c.astype(int), index=labels, columns=labels)


def fig_sample_grid(root: Path, codes: list[str], out: Path, per_split: int = 6) -> None:
    y_all = read_all_labels(root)
    fig, axes = plt.subplots(3, per_split, figsize=(per_split * 1.9, 3 * 2.2))
    rng = np.random.default_rng(0)
    for r, s in enumerate(SPLITS):
        paths = read_split_paths(root, s)
        idx = split_indices(root, s)
        avail = [i for i, p in enumerate(paths) if (root / p).exists()]
        pick = rng.choice(avail, size=min(per_split, len(avail)), replace=False) if avail else []
        for c in range(per_split):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(pick):
                i = pick[c]
                ax.imshow(Image.open(root / paths[i]).convert("RGB"))
                labs = [codes[j] for j in np.where(y_all[idx[i]] == 1)[0]] or ["no label"]
                ax.set_title(f"{s} | " + ", ".join(labs), fontsize=7)
    fig.suptitle("Sample images (random, seed 0) with their dataset labels", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def image_checks(root: Path) -> dict:
    """Decode every image; hash decoded pixels to find exact duplicates across splits."""
    corrupt, sizes, modes, hashes = [], {}, {}, {}
    for s in SPLITS:
        for p in read_split_paths(root, s):
            f = root / p
            try:
                with Image.open(f) as im:
                    im.load()
                    sizes[str(im.size)] = sizes.get(str(im.size), 0) + 1
                    modes[im.mode] = modes.get(im.mode, 0) + 1
                    h = hashlib.md5(np.asarray(im.convert("RGB")).tobytes()).hexdigest()
                hashes.setdefault(h, []).append((s, p))
            except Exception as e:  # missing or undecodable
                corrupt.append({"split": s, "path": p, "error": repr(e)})
    dup_groups = [v for v in hashes.values() if len(v) > 1]
    cross = [v for v in dup_groups if len({s for s, _ in v}) > 1]
    return {"n_checked": sum(len(v) for v in hashes.values()) + len(corrupt),
            "corrupt_or_missing": corrupt, "image_sizes": sizes, "image_modes": modes,
            "exact_duplicate_groups": len(dup_groups),
            "exact_duplicate_groups_across_splits": len(cross),
            "cross_split_duplicates": cross[:50]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", default="results/eda")
    ap.add_argument("--check-images", action="store_true")
    args = ap.parse_args()
    root, out = Path(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, ys = label_table(root)
    df.to_csv(out / "label_table.csv", index=False)
    codes = df["code"].tolist()
    fig_label_counts(df, out / "fig_label_counts.png")
    lpi = fig_labels_per_image(ys, out / "fig_labels_per_image.png")
    lpi.to_csv(out / "labels_per_image.csv")
    fig_cooccurrence(ys["train"], codes, out / "fig_cooccurrence.png").to_csv(out / "cooccurrence_train.csv")

    ann = pd.read_csv(root / "annotations.csv")
    summary = {
        "source": "computed from dataset files by scripts/eda.py",
        "label_names_source": RFMID_CITATION,
        "n_images": {s: int(len(y)) for s, y in ys.items()},
        "num_labels": len(codes),
        "zero_label_images": {s: int((y.sum(1) == 0).sum()) for s, y in ys.items()},
        "multi_label_images(>=2)": {s: int((y.sum(1) >= 2).sum()) for s, y in ys.items()},
        "mean_labels_per_image": {s: round(float(y.sum(1).mean()), 3) for s, y in ys.items()},
        "max_labels_per_image": {s: int(y.sum(1).max()) for s, y in ys.items()},
        "labels_with_zero_positives": {s: [c for c, n in zip(codes, df[f"{s}_pos"]) if n == 0] for s in SPLITS},
        "labels_with_lt5_train_positives": [c for c, n in zip(codes, df["train_pos"]) if n < 5],
        "labels_with_lt5_val_positives": [c for c, n in zip(codes, df["val_pos"]) if n < 5],
        "labels_with_ge10_train_positives": int((df["train_pos"] >= 10).sum()),
        "missing_label_values": int(np.isnan(read_all_labels(root).astype(float)).sum()),
        "label_values": sorted(int(v) for v in np.unique(read_all_labels(root))),
        "disease_presence_equals_any_label": bool(
            (np.load(root / "task_labels" / "disease presence.npy").reshape(-1)
             == (read_all_labels(root).sum(1) > 0)).all()),
        "original_image_sizes": ann["original_image_size"].value_counts().to_dict(),
    }
    comp = {}
    for s in SPLITS:
        a = read_split_paths(root, s)
        o_file = root / "original_splits" / f"{s}.txt"
        o = [l.strip() for l in o_file.read_text().splitlines() if l.strip()] if o_file.exists() else None
        comp[s] = {"identical_order": a == o, "same_set": o is not None and set(a) == set(o)}
    summary["splits_vs_original_splits"] = comp
    if args.check_images:
        summary["image_checks"] = image_checks(root)
        fig_sample_grid(root, codes, out / "fig_sample_grid.png")
    else:
        summary["image_checks"] = "not run yet (needs full image folder; use --check-images)"
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "image_checks"}, indent=1))
    print(df[["index", "code", "train_pos", "val_pos", "test_pos", "total_pos"]].to_string(index=False))


if __name__ == "__main__":
    main()
