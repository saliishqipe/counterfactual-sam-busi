"""
generate_summary_figures.py

Generates four supplementary figures from the paper's already-established
aggregate results (Tables III, IV, VI, VII, VIII). These use verified
summary statistics already reported in the manuscript, not raw per-case
data -- for the fragility-vs-responsiveness scatter plot (which DOES need
raw per-case data), use plot_fragility_vs_responsiveness.py instead.

Figures produced:
  1. fig_sankey_dominance.png       -- class -> dominant-operator flow,
                                        Curated BUSI and BUS-BRA side by side
  2. fig_busi_busbra_comparison.png -- grouped bar chart, segmentation
                                        metrics across both datasets
  3. fig_operator_success_rate.png  -- reached-validity rate per operator
                                        (Curated BUSI)
  4. fig_forest_plot.png            -- forest plot of paired differences
                                        with 95% CI, all metrics, both datasets

All values are hardcoded from the paper's verified Tables III/IV/VI/VII/VIII
-- if those tables are ever revised, update the constants at the top of
this script accordingly rather than re-deriving from raw data, since the
whole point is that these numbers must match what's printed in the paper.

Usage:
    python generate_summary_figures.py --out_dir figs/
    python generate_summary_figures.py --out_dir figs/ --figures sankey forest
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path
import numpy as np

# ---- Shared color scheme, matching the rest of the paper's figures ----
COLOR_BENIGN = "#2f7d31"
COLOR_MALIGNANT = "#b71d1c"
COLOR_LESION = "#546e7a"
COLOR_PROMPT = "#8d6e63"
COLOR_BOUNDARY = "#9e9e9e"
COLOR_CURATED = "#1f77b4"
COLOR_BUSBRA = "#ff7f0e"

# ---- Verified constants from Tables III, IV, VI, VII, VIII ----
TABLE_IV_BENIGN = {"lesion": 19, "prompt": 27, "boundary": 2}   # n=48
TABLE_IV_MALIGNANT = {"lesion": 26, "prompt": 2, "boundary": 2}  # n=30
TABLE_VIII_BENIGN = {"lesion": 431, "prompt": 807, "boundary": 24}    # n=1268
TABLE_VIII_MALIGNANT = {"lesion": 439, "prompt": 156, "boundary": 8}  # n=607

TABLE_III_VI_METRICS = {
    # metric: (curated_lsam, busbra_lsam, curated_diff, curated_ci, busbra_diff, busbra_ci)
    "DSC":  (0.909, 0.896, 0.048, (0.033, 0.064), 0.010, (0.007, 0.014)),
    "IoU":  (0.838, 0.815, 0.074, (0.052, 0.096), 0.013, (0.008, 0.018)),
    "HD":   (24.08, 19.35, -9.97, (-14.16, -6.18), -7.36, (-8.04, -6.70)),
    "HD95": (17.84, 14.75, -8.56, (-12.78, -4.95), -4.33, (-4.91, -3.77)),
    "ASD":  (5.76, 4.73, -2.37, (-3.39, -1.38), -0.55, (-0.72, -0.38)),
}

TABLE_II_REACHED_RATES = {
    "contrast\nenhancement": 2.6,
    "speckle\nreduction": 2.6,
    "boundary\nsmoothing": 25.6,
    "lesion-region\nshrinkage": 91.0,
    "posterior-region\ninpainting": 5.1,
    "prompt\ndisplacement": 89.7,
}


def draw_flow_diagram(ax, benign_n, malignant_n, benign_flows, malignant_flows, title):
    operators = ["lesion-region\nshrinkage", "prompt\ndisplacement", "boundary\nsmoothing"]
    op_keys = ["lesion", "prompt", "boundary"]
    op_colors = [COLOR_LESION, COLOR_PROMPT, COLOR_BOUNDARY]

    left_x, right_x = 0.08, 0.75
    node_w = 0.10
    total = benign_n + malignant_n
    left_heights = {"benign": benign_n / total, "malignant": malignant_n / total}
    left_gap = 0.03
    y = 1.0
    left_y = {}
    for cls, h in left_heights.items():
        left_y[cls] = (y - h, y)
        y -= h + left_gap

    right_totals = {k: benign_flows.get(k, 0) + malignant_flows.get(k, 0) for k in op_keys}
    right_total_sum = sum(right_totals.values())
    right_gap = 0.03
    y = 1.0
    right_y = {}
    for k in op_keys:
        h = right_totals[k] / right_total_sum * (1 - right_gap * (len(op_keys) - 1)) if right_total_sum > 0 else 0
        right_y[k] = (y - h, y)
        y -= h + right_gap

    for cls, (y0, y1) in left_y.items():
        color = COLOR_BENIGN if cls == "benign" else COLOR_MALIGNANT
        ax.add_patch(mpatches.Rectangle((left_x, y0), node_w, y1 - y0, color=color, ec="black", lw=1))
        n = benign_n if cls == "benign" else malignant_n
        ax.text(left_x - 0.02, (y0 + y1) / 2, f"{cls.capitalize()}\n(n={n})", ha="right", va="center", fontsize=10)

    for k, (y0, y1) in right_y.items():
        idx = op_keys.index(k)
        ax.add_patch(mpatches.Rectangle((right_x, y0), node_w, y1 - y0, color=op_colors[idx], ec="black", lw=1))
        ax.text(right_x + node_w + 0.02, (y0 + y1) / 2, operators[idx], ha="left", va="center", fontsize=9)

    def draw_ribbon(y0_left, y1_left, y0_right, y1_right, color, alpha=0.55):
        x0, x1 = left_x + node_w, right_x
        xm = (x0 + x1) / 2
        verts = [(x0, y0_left), (xm, y0_left), (xm, y0_right), (x1, y0_right),
                 (x1, y1_right), (xm, y1_right), (xm, y1_left), (x0, y1_left), (x0, y0_left)]
        codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
                 Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
        ax.add_patch(mpatches.PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", alpha=alpha))

    right_cursor = {k: right_y[k][0] for k in op_keys}
    for cls, flows, color in [("benign", benign_flows, COLOR_BENIGN), ("malignant", malignant_flows, COLOR_MALIGNANT)]:
        y0, y1 = left_y[cls]
        cursor = y0
        n_cls = benign_n if cls == "benign" else malignant_n
        for k in op_keys:
            count = flows.get(k, 0)
            if count == 0:
                continue
            frac = count / n_cls
            band_h_left = frac * (y1 - y0)
            band_h_right = count / right_total_sum * (1 - right_gap * (len(op_keys) - 1)) if right_total_sum > 0 else 0
            draw_ribbon(cursor, cursor + band_h_left, right_cursor[k], right_cursor[k] + band_h_right, color)
            cursor += band_h_left
            right_cursor[k] += band_h_right

    ax.set_xlim(-0.15, 1.05)
    ax.set_ylim(0, 1.02)
    ax.axis("off")
    ax.set_title(title, fontsize=11)


def make_sankey(out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    draw_flow_diagram(axes[0], 48, 30, TABLE_IV_BENIGN, TABLE_IV_MALIGNANT, "Curated BUSI (n=78)")
    draw_flow_diagram(axes[1], 1268, 607, TABLE_VIII_BENIGN, TABLE_VIII_MALIGNANT, "BUS-BRA External Validation (n=1875)")
    fig.suptitle("Lesion Class \u2192 Dominant-Sensitivity Operator Flow", fontsize=13, y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig_sankey_dominance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def make_comparison(out_dir):
    metrics = ["DSC", "IoU", "HD\n(scaled /30)", "HD95\n(scaled /30)", "ASD\n(scaled /10)"]
    scales = [1, 1, 30, 30, 10]
    curated_vals = [TABLE_III_VI_METRICS[m.split("\n")[0]][0] / s for m, s in zip(metrics, scales)]
    busbra_vals = [TABLE_III_VI_METRICS[m.split("\n")[0]][1] / s for m, s in zip(metrics, scales)]

    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = np.arange(len(metrics))
    width = 0.35
    ax.bar(x - width/2, curated_vals, width, label="Curated BUSI (n=78)", color=COLOR_CURATED, edgecolor="black", linewidth=1.1)
    ax.bar(x + width/2, busbra_vals, width, label="BUS-BRA (n=1875)", color=COLOR_BUSBRA, edgecolor="black", linewidth=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylabel("Value (LSAM v2; distance metrics rescaled for shared axis)")
    ax.set_title("Segmentation Performance: Curated BUSI vs. BUS-BRA External Validation")
    ax.legend()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig_busi_busbra_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def make_success_rate(out_dir):
    operators = list(TABLE_II_REACHED_RATES.keys())
    reached_pct = list(TABLE_II_REACHED_RATES.values())

    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.bar(operators, reached_pct, color="#5c6bc0", edgecolor="black", linewidth=1.1)
    ax.set_ylabel("% of cases where operator found a valid counterfactual")
    ax.set_title("Operator Reached-Validity Rate (Curated BUSI, n=78)")
    ax.tick_params(axis="x", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, reached_pct):
        ax.text(bar.get_x() + bar.get_width()/2, val + 1.5, f"{val:.1f}%", ha="center", fontsize=8.5)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig_operator_success_rate.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def make_forest_plot(out_dir):
    forest_data = []
    for metric, (c_val, b_val, c_diff, c_ci, b_diff, b_ci) in TABLE_III_VI_METRICS.items():
        forest_data.append((f"{metric} (Curated BUSI)", c_diff, c_ci[0], c_ci[1]))
        forest_data.append((f"{metric} (BUS-BRA)", b_diff, b_ci[0], b_ci[1]))

    labels = [d[0] for d in forest_data]
    means = [d[1] for d in forest_data]
    lo = [d[1] - d[2] for d in forest_data]
    hi = [d[3] - d[1] for d in forest_data]

    fig, ax = plt.subplots(figsize=(8, 6.5))
    y_pos = np.arange(len(labels))[::-1]
    colors_fp = [COLOR_CURATED if "Curated" in l else COLOR_BUSBRA for l in labels]
    ax.errorbar(means, y_pos, xerr=[lo, hi], fmt="o", color="black", ecolor="gray",
                elinewidth=1.5, capsize=4, markersize=0)
    for m, y, c in zip(means, y_pos, colors_fp):
        ax.plot(m, y, "o", color=c, markersize=8, zorder=3)
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Paired difference (LSAM v2 \u2212 SAM), with 95% CI")
    ax.set_title("Forest Plot: LSAM v2 vs. SAM Paired Differences, All Metrics")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path = os.path.join(out_dir, "fig_forest_plot.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


FIGURE_FUNCTIONS = {
    "sankey": make_sankey,
    "comparison": make_comparison,
    "success_rate": make_success_rate,
    "forest": make_forest_plot,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="figs")
    parser.add_argument("--figures", nargs="+", choices=list(FIGURE_FUNCTIONS.keys()),
                         default=list(FIGURE_FUNCTIONS.keys()),
                         help="Which figures to generate (default: all four)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for fig_name in args.figures:
        FIGURE_FUNCTIONS[fig_name](args.out_dir)

    print(f"\nDone. {len(args.figures)} figure(s) generated in {args.out_dir}/")


if __name__ == "__main__":
    main()
