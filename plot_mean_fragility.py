"""
plot_mean_fragility.py

Visualizes mean fragility per operator (overall, all six operators),
as a standalone bar chart. Unlike plot_dominance_by_class.py, all six
operators are shown here even if their mean fragility is near zero --
that near-zero value is itself the point (confirms genuine robustness
to that operator, not just "never won" a dominance comparison).

Usage:
    python plot_mean_fragility.py \
        --csv results/counterfactual_batch_results.csv \
        --out figs/fig_mean_fragility.png
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OPERATORS = (
    "increase_contrast",
    "reduce_speckle_noise",
    "smooth_boundary",
    "change_lesion_size",
    "remove_shadow",
    "prompt_shift",
)

OPERATOR_LABELS = [
    "increase\ncontrast",
    "reduce\nspeckle noise",
    "smooth\nboundary",
    "change\nlesion size",
    "remove\nshadow",
    "prompt\nshift",
]

COLOR_SINGLE_SERIES = "#ffa726"

BAR_EDGE_COLOR = "black"
BAR_EDGE_WIDTH = 1.1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="figs/fig_mean_fragility.png")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    df = pd.read_csv(args.csv)

    mean_fragility = [
        df[f"{op}_fragility"].mean()
        for op in OPERATORS
    ]

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    ax.bar(
        OPERATOR_LABELS,
        mean_fragility,
        color=COLOR_SINGLE_SERIES,
        edgecolor=BAR_EDGE_COLOR,
        linewidth=BAR_EDGE_WIDTH,
    )

    ax.set_ylabel("Mean fragility (0 = robust, 1 = fragile)")
    ax.set_title(f"Mean fragility per operator (overall, n={len(df)})")

    ax.tick_params(axis="x", labelsize=9)

    # Horizontal dashed gridlines
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)

    # Show all borders
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
        spine.set_color("black")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)

    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
