"""
analyze_disagreement_regions.py

Reads disagreement_region_metrics.csv (from compute_disagreement_maps.py)
and answers the actual question: is uncertainty higher in segmentation-
error regions than in correctly-segmented regions?

  - Paired Wilcoxon signed-rank tests (same images contribute both sides
    of each pair, hence paired): U_FP vs. U_TP, U_FN vs. U_TP, and
    U_error (pooled FP+FN) vs. U_correct (pooled TP+TN).
  - Reports error_overlap@5%, @10%, @20% -- the fraction of the most
    uncertain pixels that are actually error pixels.

Produces Figure 11:
  (a) Boxplots of mean disagreement within TP / FP / FN / TN regions.
  (b) Error-overlap rate at k=5/10/20%.
  (c) One representative poor case (GT, prediction, FP/FN map,
      disagreement map), loaded from the .npz saved by
      compute_disagreement_maps.py.

Usage:
    python analyze_disagreement_regions.py
"""
import os
import glob
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})



PALETTE = {
    "green": "#2f7d31", "dark_red": "#b71d1c",
    "coral": "#ea4540", "tan": "#ffbf68",
}

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
OUT_DIR = f"{PROJECT_DIR}/results"


def paired_wilcoxon(df, col_a, col_b, label):
    sub = df[[col_a, col_b]].dropna()
    if len(sub) < 3:
        print(f"  {label}: not enough paired cases (n={len(sub)})")
        return
    stat, p = wilcoxon(sub[col_a], sub[col_b])
    a_mean, b_mean = sub[col_a].mean(), sub[col_b].mean()
    direction = ">" if a_mean > b_mean else "<"
    print(f"  {label}: {col_a}={a_mean:.5f}  {col_b}={b_mean:.5f}  "
          f"({col_a} {direction} {col_b})   n={len(sub)}, W={stat:.1f}, p={p:.6f}")


def main():
    csv_path = os.path.join(OUT_DIR, "disagreement_region_metrics.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found. Run compute_disagreement_maps.py first.")
    df = pd.read_csv(csv_path)

    print(f"=== Paired Wilcoxon signed-rank tests (n={len(df)} cases) ===")
    paired_wilcoxon(df, "mean_U_FP", "mean_U_TP", "U_FP vs. U_TP")
    paired_wilcoxon(df, "mean_U_FN", "mean_U_TP", "U_FN vs. U_TP")
    paired_wilcoxon(df, "mean_U_error", "mean_U_correct", "U_error vs. U_correct")

    print("\n=== Error-overlap@k ===")
    results_csv = os.path.join(OUT_DIR, "lsam_v2_test_all_results.csv")
    if os.path.exists(results_csv):
        px = pd.read_csv(results_csv)[["file", "TP", "FP", "FN", "TN"]]
        px["total_pixels"] = px["TP"] + px["FP"] + px["FN"] + px["TN"]
        px["base_error_rate"] = (px["FP"] + px["FN"]) / px["total_pixels"]
        df = df.merge(px[["file", "base_error_rate"]], on="file", how="left")

        print("(chance level = each case's OWN error-pixel base rate, i.e. what overlap@k")
        print(" would be if the top-k% pixels were chosen at random -- NOT k% itself, since")
        print(" error pixels are a small minority of all pixels in a typical image)")
        print(f"  Mean base error rate across cases: {df['base_error_rate'].mean():.4f} "
              f"+/- {df['base_error_rate'].std():.4f}")
        for k in (5, 10, 20):
            col = f"error_overlap_at_{k}pct"
            vals = df[col].dropna()
            base = df.loc[vals.index, "base_error_rate"]
            enrichment = (vals / base.replace(0, np.nan)).dropna()
            print(f"  top-{k}%: observed={vals.mean():.4f} +/- {vals.std():.4f}  |  "
                  f"mean per-case base rate={base.mean():.4f}  |  "
                  f"enrichment over chance = {enrichment.mean():.2f}x (median {enrichment.median():.2f}x)")
    else:
        print(f"WARNING: {results_csv} not found -- cannot compute the correct per-case "
              f"base error rate, falling back to the flawed flat-k% comparison:")
        for k in (5, 10, 20):
            col = f"error_overlap_at_{k}pct"
            vals = df[col].dropna()
            print(f"  top-{k}%: {vals.mean():.4f} +/- {vals.std():.4f} (INVALID chance comparison, see warning above)")

    # ---- Figure 11(a): boxplots ----
    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])

    ax_a = fig.add_subplot(gs[0, 0])
    region_cols = ["mean_U_TP", "mean_U_FP", "mean_U_FN", "mean_U_TN"]
    region_labels = ["TP", "FP", "FN", "TN"]
    data = [df[c].dropna().to_numpy() for c in region_cols]
    bp = ax_a.boxplot(data, tick_labels=region_labels, patch_artist=True, showmeans=True)
    # Semantic grouping: TP/TN are "correct" (green tones), FP/FN are "error"
    # (red tones) -- FN gets the darkest red since it showed the largest
    # disagreement gap of any region. Higher alpha (0.92) for saturated,
    # non-washed-out fill colors.
    colors = [PALETTE["green"], PALETTE["coral"], PALETTE["dark_red"], PALETTE["tan"]]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.92)
    ax_a.set_ylabel("Mean disagreement (uncertainty)")
    ax_a.set_title("(a) Disagreement by confusion-matrix region", pad=14)
    ax_a.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.35)

    # ---- Figure 11(b): error-overlap bar chart ----
    ax_b = fig.add_subplot(gs[0, 1])
    ks = [5, 10, 20]
    means = [df[f"error_overlap_at_{k}pct"].mean() for k in ks]
    sds = [df[f"error_overlap_at_{k}pct"].std() for k in ks]
    mean_base_rate = df["base_error_rate"].mean() if "base_error_rate" in df.columns else None
    x = np.arange(len(ks))
    ax_b.bar(x, means, yerr=sds, color=PALETTE["dark_red"], alpha=0.92, capsize=4, label="Observed overlap")
    if mean_base_rate is not None:
        ax_b.axhline(mean_base_rate, color="black", linestyle="--",
                      label=f"Chance (mean base error rate = {mean_base_rate:.3f})")
    ax_b.set_xticks(x); ax_b.set_xticklabels([f"top {k}%" for k in ks])
    ax_b.set_ylabel("Fraction overlapping error pixels")
    ax_b.set_title("(b) Error-overlap@k", pad=14)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, frameon=True)
    ax_b.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.35)

    # ---- Figure 11(c): representative poor case ----
    npz_files = glob.glob(os.path.join(OUT_DIR, "representative_poor_case_*.npz"))
    if npz_files:
        data = np.load(npz_files[0])
        image, gt, pred, U, dsc = data["image"], data["gt"], data["pred"], data["U"], float(data["dsc"])

        ax_c1 = fig.add_subplot(gs[1, 0])
        ax_c1.imshow(image)
        ax_c1.contour(gt, colors=PALETTE["green"], linewidths=1.8)
        ax_c1.contour(pred, colors=PALETTE["dark_red"], linewidths=1.8, linestyles="dashed")
        ax_c1.set_title(f"(c) Representative poor case\n(DSC={dsc:.3f}); GT=green, pred=red", pad=12)
        ax_c1.axis("off")

        ax_c2 = fig.add_subplot(gs[1, 1])
        error_rgb = np.zeros((*gt.shape, 3), dtype=np.uint8)
        fp = (pred > 0) & (gt == 0)
        fn = (pred == 0) & (gt > 0)
        error_rgb[fp] = [183, 29, 28]    # #b71d1c (dark red)
        error_rgb[fn] = [255, 191, 104]  # #ffbf68 (tan)
        ax_c2.imshow(image, alpha=0.5)
        ax_c2.imshow(error_rgb, alpha=0.8)
        ax_c2.set_title("FP (red) / FN (tan)", pad=12)
        ax_c2.axis("off")

        ax_c3 = fig.add_subplot(gs[1, 2])
        im = ax_c3.imshow(U, cmap="inferno")
        ax_c3.set_title("Disagreement map U(x,y)", pad=12)
        ax_c3.axis("off")
        plt.colorbar(im, ax=ax_c3, fraction=0.046, pad=0.04)
    else:
        print("WARNING: no representative_poor_case_*.npz found -- panel (c) will be blank. "
              "Make sure compute_disagreement_maps.py ran to completion.")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig11_disagreement_spatial.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
