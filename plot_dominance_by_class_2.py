"""
plot_dominance_by_class.py

Visualizes Table IV: dominant-sensitivity operator by lesion class, as a
standalone grouped bar chart. Operators that were never dominant for
either class are omitted (they'd only add flat, empty bars -- see
plot_mean_fragility.py for a chart where near-zero-but-nonzero values
for those operators are actually meaningful).

Usage:
    python plot_dominance_by_class.py --csv results/counterfactual_batch_results.csv --out figs/fig_dominance.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OPERATORS = (
    "increase_contrast", "reduce_speckle_noise", "smooth_boundary",
    "change_lesion_size", "remove_shadow", "prompt_shift",
)
OPERATOR_LABELS = ["increase\ncontrast", "reduce\nspeckle noise", "smooth\nboundary",
                    "change\nlesion size", "remove\nshadow", "prompt\nshift"]

COLOR_BENIGN = "#2f7d31"
COLOR_MALIGNANT = "#b71d1c"
BAR_EDGE_COLOR = "black"
BAR_EDGE_WIDTH = 1.1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="figs/fig_dominance.png")
    parser.add_argument("--title_suffix", default="", help='Optional label appended to the plot title, e.g. "-- BUS-BRA External Validation"')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    df = pd.read_csv(args.csv)

    dominant_ops = [op for op in OPERATORS
                     if (df["most_fragile_operator"] == op).any()]
    dominant_labels = [OPERATOR_LABELS[OPERATORS.index(op)] for op in dominant_ops]

    benign = df[df["class"] == "benign"]
    malignant = df[df["class"] == "malignant"]

    benign_pct = [100 * (benign["most_fragile_operator"] == op).mean() for op in dominant_ops]
    malignant_pct = [100 * (malignant["most_fragile_operator"] == op).mean() for op in dominant_ops]

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    # Dashed gridlines behind the bars, to make bar heights easier to read precisely
    ax.grid(True, axis="y", linestyle="--", linewidth=0.7, color="gray", alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    x = np.arange(len(dominant_ops))
    width = 0.35
    ax.bar(x - width / 2, benign_pct, width, label=f"Benign (n={len(benign)})",
           color=COLOR_BENIGN, edgecolor=BAR_EDGE_COLOR, linewidth=BAR_EDGE_WIDTH, zorder=3)
    ax.bar(x + width / 2, malignant_pct, width, label=f"Malignant (n={len(malignant)})",
           color=COLOR_MALIGNANT, edgecolor=BAR_EDGE_COLOR, linewidth=BAR_EDGE_WIDTH, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(dominant_labels, fontsize=9)
    ax.set_ylabel("% of cases dominant")
    ax.set_title(f"Dominant-sensitivity operator by class{args.title_suffix}\n(operators never dominant for either class omitted)")
    ax.legend()

    # Full border on all four sides (previously top/right were hidden)
    for spine in ["top", "right", "bottom", "left"]:
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_linewidth(1.1)
        ax.spines[spine].set_color("black")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
