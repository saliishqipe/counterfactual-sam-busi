"""
plot_explanation_validation.py  (v2)

Generates Figure 10: Quantitative validation of explanation-based fragility.
  (a) Mean counterfactual fragility vs. Dice Similarity Coefficient
  (b) Mean counterfactual fragility vs. false-negative ratio

Design, per review:
  - Color/shape encodes ONLY benign (green circle) / malignant (red
    triangle) -- the good/poor split is already reported in Table X/XI as
    statistics; the scatter should emphasize the continuous relationship,
    not re-litigate the threshold.
  - No regression line (Spearman, not Pearson, was used precisely because
    the relationship isn't assumed linear -- a fitted line would misstate
    that).
  - Spearman rho and p annotated directly in each panel.
  - A faint DSC good/poor overlap indicator (panel a only) -- see caveat below.

IMPORTANT caveat on the DSC boundary line: the good/poor split used
throughout this analysis was defined on the joint SENSITIVITY/SPECIFICITY
distributions (Section III-H / validate_explanation_framework.py), not on
DSC directly. There is therefore no single DSC value that exactly
separates the two groups -- their DSC ranges may overlap near the
boundary. This script computes the actual boundary honestly from your
real data:
  - If the groups DON'T overlap on DSC, it draws a single dashed line at
    the midpoint between max(poor DSC) and min(good DSC).
  - If the groups DO overlap on DSC, it draws a shaded band spanning the
    overlap region instead of a single misleading line, and prints a
    warning explaining why.

Usage:
    python plot_explanation_validation.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# IEEE-legible sizing: figures are typically scaled down to column width in
# print, so base sizes need to be larger than matplotlib defaults to remain
# readable after that reduction.
plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 12,
})



PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
OUT_DIR = f"{PROJECT_DIR}/results"

df = pd.read_csv(os.path.join(OUT_DIR, "explanation_framework_validation.csv"))

CLASS_STYLE = {
    "benign":    dict(c="#2f7d31", marker="o", label="Benign"),
    "malignant": dict(c="#b71d1c", marker="^", label="Malignant"),
}

fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))

# ---- Scatter: class-only encoding ----
FRAGILITY_COL = "mean_fragility"  # matches the already-reported rho=-0.723 (DSC) / +0.418 (FN ratio)

for cls, style in CLASS_STYLE.items():
    sub = df[df["class"] == cls]
    if len(sub) == 0:
        continue
    axes[0].scatter(sub["DSC"], sub[FRAGILITY_COL], c=style["c"], marker=style["marker"],
                     label=style["label"], alpha=0.8, s=55, edgecolors="black", linewidths=0.4)
    axes[1].scatter(sub["FN_ratio"], sub[FRAGILITY_COL], c=style["c"], marker=style["marker"],
                     label=style["label"], alpha=0.8, s=55, edgecolors="black", linewidths=0.4)

# ---- Spearman annotations: computed live from the SAME column being
# plotted, so the annotation can never silently mismatch the y-axis again ----
from scipy.stats import spearmanr
rho_dsc, p_dsc = spearmanr(df["DSC"], df[FRAGILITY_COL])
rho_fn, p_fn = spearmanr(df["FN_ratio"], df[FRAGILITY_COL])

def p_str(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"

axes[0].text(0.03, 0.05, f"Spearman \u03c1 = {rho_dsc:.3f}\n{p_str(p_dsc)}",
             transform=axes[0].transAxes, fontsize=12, va="bottom", ha="left",
             bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.85))
axes[1].text(0.97, 0.05, f"Spearman \u03c1 = {rho_fn:.3f}\n{p_str(p_fn)}",
             transform=axes[1].transAxes, fontsize=12, va="bottom", ha="right",
             bbox=dict(boxstyle="round", facecolor="white", edgecolor="gray", alpha=0.85))

# ---- DSC good/poor boundary indicator (panel a only), computed honestly ----
poor_dsc = df.loc[df["group"] == "poor", "DSC"]
good_dsc = df.loc[df["group"] == "good", "DSC"]
BOUNDARY_COLOR = "#ea4540"
if len(poor_dsc) and len(good_dsc):
    if poor_dsc.max() < good_dsc.min():
        boundary = (poor_dsc.max() + good_dsc.min()) / 2
        axes[0].axvline(boundary, color=BOUNDARY_COLOR, linestyle=":", linewidth=1.4, alpha=0.8)
        axes[0].text(boundary, axes[0].get_ylim()[0] + 0.03 * (axes[0].get_ylim()[1] - axes[0].get_ylim()[0]),
                     " Sensitivity/Specificity\n boundary", fontsize=11, color=BOUNDARY_COLOR, va="bottom")
        print(f"DSC boundary is clean: poor max={poor_dsc.max():.3f}, good min={good_dsc.min():.3f} "
              f"-> drew line at {boundary:.3f}")
    else:
        lo, hi = sorted([poor_dsc.max(), good_dsc.min()])
        axes[0].axvspan(lo, hi, color=BOUNDARY_COLOR, alpha=0.15)
        axes[0].text((lo+hi)/2, axes[0].get_ylim()[0] + 0.03 * (axes[0].get_ylim()[1] - axes[0].get_ylim()[0]),
                     "Sensitivity/Specificity\noverlap region", fontsize=11, color=BOUNDARY_COLOR, ha="center", va="bottom")
        print(f"WARNING: good/poor groups OVERLAP on DSC (poor max={poor_dsc.max():.3f} > "
              f"good min={good_dsc.min():.3f}). This is expected -- the split is defined on "
              f"Sensitivity/Specificity, not DSC -- so a single 'DSC threshold' line would be "
              f"misleading. Drew a shaded overlap band instead.")

axes[0].set_xlabel("Dice Similarity Coefficient (DSC)")
axes[0].set_ylabel("Mean counterfactual fragility")
axes[0].set_title("(a) Mean Counterfactual Fragility vs.\nDice Similarity Coefficient")
axes[0].legend(loc="upper right")
axes[0].grid(True, linestyle="--", linewidth=0.6, alpha=0.35)

axes[1].set_xlabel("False-negative (FN) ratio")
axes[1].set_ylabel("Mean counterfactual fragility")
axes[1].set_title("(b) Mean Counterfactual Fragility vs.\nFalse-Negative Ratio")
axes[1].legend(loc="upper left")
axes[1].grid(True, linestyle="--", linewidth=0.6, alpha=0.35)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "fig10_explanation_validation.png")
plt.savefig(out_path, dpi=200, bbox_inches="tight")
print("Saved:", out_path)
print(f"(a) DSC vs fragility:      rho={rho_dsc:.4f}, p={p_dsc:.6f}")
print(f"(b) FN ratio vs fragility: rho={rho_fn:.4f}, p={p_fn:.6f}")
print("\nUpload this PNG back to embed as Figure 10.")
