"""Report version of results/test/fig_per_label_f1_E0_vs_final.png, split into two rows.

Reads only the saved test per-label files (no data, no model):
  results/test/E0_baseline_cnn_per_label.csv, results/test/<final>_per_label.csv
Same content as the wide figure: per-label F1 at the frozen val-tuned thresholds, labels with
>= min_support test positives (configs/frozen.yaml), sorted by support.

    python scripts/figure_per_label_two_rows.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#257de0", "#f47230"]   # same two series colours as the other figures


def main() -> None:
    fz = yaml.safe_load((ROOT / "configs" / "frozen.yaml").read_text(encoding="utf-8"))
    base, final, k = fz["baseline_run_id"], fz["final_run_id"], int(fz["min_support"])
    test = ROOT / "results" / "test"
    a = pd.read_csv(test / f"{base}_per_label.csv").set_index("label")
    b = pd.read_csv(test / f"{final}_per_label.csv").set_index("label")
    labels = a[a["support"] >= k].sort_values("support", ascending=False).index.tolist()
    half = (len(labels) + 1) // 2
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharey=True)
    w = 0.38
    for ax, part in zip(axes, (labels[:half], labels[half:])):
        x = np.arange(len(part))
        for i, (name, df) in enumerate(((base, a), (final, b))):
            v = df.loc[part, "f1"].to_numpy()
            bars = ax.bar(x + (i - 0.5) * (w + 0.02), v, w, color=COLORS[i], label=name)
            for r, val in zip(bars, v):
                ax.text(r.get_x() + r.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x, [f"{l} ({int(a.loc[l, 'support'])})" for l in part], fontsize=8)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("F1 (test)")
        ax.grid(axis="y", color="#e5e7eb")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.925))
    fig.suptitle(f"Per-label F1 on the test split, labels with >= {k} test cases (cases in brackets)\n"
                 f"Thresholds tuned on validation. Baseline {base} vs final model {final}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = test / "fig_per_label_f1_E0_vs_final_two_rows.png"
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
