"""
plot_responsiveness_distribution.py

Visualizes Table V (lesion-size responsiveness by class) as a box plot
with individual case points overlaid, since n is modest (35 benign, 27
malignant) and showing the raw distribution—not just mean ± SD—makes the
benign/malignant asymmetry visually obvious.

Usage:
    python plot_responsiveness_distribution.py \
        --csv results/lesion_size_responsiveness.csv \
        --out figs/fig_responsiveness.png
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


COLOR_BENIGN = "#2f7d31"
COLOR_MALIGNANT = "#b71d1c"
COLOR_REFERENCE_LINE = "#ef5350"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="figs/fig_responsiveness.png")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    df = pd.read_csv(args.csv)

    benign = df[df["class"] == "benign"]["responsiveness"].to_numpy()
    malignant = df[df["class"] == "malignant"]["responsiveness"].to_numpy()

    fig, ax = plt.subplots(figsize=(6, 6))

    box = ax.boxplot(
        [benign, malignant],
        labels=[
            f"Benign\n(n={len(benign)})",
            f"Malignant\n(n={len(malignant)})",
        ],
        patch_artist=True,
        widths=0.5,
        showmeans=True,
        medianprops=dict(color="black", linewidth=1.5),
        meanprops=dict(
            marker="D",
            markerfacecolor="white",
            markeredgecolor="black",
            markersize=6,
        ),
        whiskerprops=dict(color="black", linewidth=1.2),
        capprops=dict(color="black", linewidth=1.2),
        boxprops=dict(edgecolor="black", linewidth=1.2),
    )

    colors = [COLOR_BENIGN, COLOR_MALIGNANT]

    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(1.0)

    # Overlay individual case points with deterministic jitter
    rng = np.random.default_rng(seed=42)

    for i, (vals, color) in enumerate(zip([benign, malignant], colors), start=1):
        jitter = rng.uniform(-0.08, 0.08, size=len(vals))

        ax.scatter(
            np.full(len(vals), i) + jitter,
            vals,
            s=22,
            facecolors="white",
            edgecolors=color,
            linewidth=1.3,
            alpha=1.0,
            zorder=3,
        )

    ax.axhline(
        0.85,
        color=COLOR_REFERENCE_LINE,
        linestyle="--",
        linewidth=1.5,
        alpha=0.9,
        label="High-responsiveness reference (0.85)",
    )

    ax.set_ylabel(
        "Responsiveness\n(Dice: actual prediction vs. expected geometric transform)"
    )

    ax.set_title("Lesion-size responsiveness by class")

    ax.set_ylim(0, 1.05)

    ax.legend(loc="lower right", fontsize=9)

    # Dashed horizontal gridlines
    ax.grid(axis="y", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.set_axisbelow(True)

    # Full border on all four sides
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)
        spine.set_color("black")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)

    print(f"Saved: {args.out}")
    print(f"Benign:    mean={benign.mean():.3f}, median={np.median(benign):.3f}")
    print(f"Malignant: mean={malignant.mean():.3f}, median={np.median(malignant):.3f}")


if __name__ == "__main__":
    main()
