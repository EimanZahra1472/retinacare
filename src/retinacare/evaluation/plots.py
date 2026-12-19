"""Figures for the report and the app. Every figure is drawn from saved numbers
and has a CSV/JSON table next to it (the table view, and the source of truth).

Colours: fixed categorical order (validated with the dataviz palette checker:
CVD and normal-vision separation pass; the orange is below 3:1 contrast on
white, so bars always carry direct value labels). Magnitude tables use one
sequential hue (Blues).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

SERIES = ["#257de0", "#f47230", "#00b894", "#8e44ad", "#c0392b"]   # fixed order, never cycled
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def training_curves(histories: dict[str, list[dict]], out: str | Path) -> None:
    """Val macro PR-AUC and train/val loss per epoch, one line per run (two panels, one axis each)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (run_id, h) in enumerate(histories.items()):
        c = SERIES[i % len(SERIES)] if i < len(SERIES) else INK2
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["val_macro_pr_auc"] for r in h], color=c, lw=2, label=run_id)
        best = [r for r in h if r.get("is_best")]
        if best:
            b = best[-1]
            axes[0].plot(b["epoch"], b["val_macro_pr_auc"], "o", ms=8, color=c, mec="white", mew=2)
        axes[1].plot(ep, [r["train_loss"] for r in h], color=c, lw=2, ls="--")
        axes[1].plot(ep, [r["val_loss"] for r in h], color=c, lw=2, label=run_id)
    axes[0].set_title("Validation macro PR-AUC (dot = selected epoch)", color=INK, loc="left")
    axes[1].set_title("Loss (dashed = train, solid = val); losses differ by run", color=INK, loc="left")
    for ax in axes:
        _style(ax)
        ax.set_xlabel("epoch", color=INK2)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def grouped_bars(table: pd.DataFrame, category_col: str, value_col: str, series_col: str,
                 title: str, out: str | Path, ylim: tuple[float, float] | None = (0, 1)) -> None:
    """Bars per category, one bar per series (e.g. model), with value labels."""
    cats = list(dict.fromkeys(table[category_col]))
    series = list(dict.fromkeys(table[series_col]))
    w = 0.8 / max(len(series), 1)
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(cats) + 2), 3.8))
    for i, s in enumerate(series):
        sub = table[table[series_col] == s].set_index(category_col)
        vals = [sub[value_col].get(c, np.nan) for c in cats]
        x = np.arange(len(cats)) + (i - (len(series) - 1) / 2) * w
        bars = ax.bar(x, vals, width=w - 0.03, color=SERIES[i], label=s)
        for b, v in zip(bars, vals):
            if v == v:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}", ha="center",
                        va="bottom", fontsize=8, color=INK)
    ax.set_xticks(np.arange(len(cats)), cats)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_title(title, color=INK, loc="left", fontsize=10)
    _style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def count_matrix(matrix: pd.DataFrame, title: str, out: str | Path) -> None:
    """True (rows) vs predicted (cols) number of labels per image; counts written in cells."""
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    m = matrix.values
    ax.imshow(m, cmap="Blues", vmin=0)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if m[i, j] > m.max() * 0.6 else INK)
    ax.set_xticks(range(m.shape[1]), matrix.columns)
    ax.set_yticks(range(m.shape[0]), matrix.index)
    ax.set_xlabel("predicted number of labels", color=INK2)
    ax.set_ylabel("true number of labels", color=INK2)
    ax.set_title(title, color=INK, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def per_label_f1_comparison(frames: dict[str, pd.DataFrame], min_support: int, out: str | Path,
                            metric: str = "f1") -> None:
    """Per-label metric for each model, labels with >= min_support positives, sorted by support."""
    first = next(iter(frames.values()))
    keep = first[first["support"] >= min_support].sort_values("support", ascending=False)
    labels = keep["label"].tolist()
    long = []
    for name, df in frames.items():
        d = df.set_index("label")
        long += [{"label": f"{l} ({int(d.loc[l, 'support'])})", "model": name, metric: d.loc[l, metric]}
                 for l in labels]
    grouped_bars(pd.DataFrame(long), "label", metric, "model",
                 f"Per-label {metric.upper()} (labels with >= {min_support} positives; support in brackets)", out)
