"""
plot_roc_curve_supplementary.py

Completes the last outstanding checklist item: a classic ROC-style curve
(Sensitivity vs. 1-Specificity, with AUC) across the full threshold sweep,
as distinct from Supplementary Figure S1 (Sensitivity/Specificity plotted
separately against threshold tau -- same underlying data, different plot
convention).

Uses ONLY LSAM v2 -- consistent with Fig. S1's scope (this supports
segmentation evaluation, not the central explainability contribution).
Both Curated BUSI (primary, n=78) and BUS-BRA (external validation,
n=1875) are shown, since both were already computed in this project and
showing both directly demonstrates the ROC/AUC result generalizes
externally, matching the rest of the paper's structure.

Requires NO new model inference -- reads the CSVs already saved by
compute_sensitivity_specificity_curves.py. Computes the exact AUC via
sklearn on the underlying probability maps is NOT redone here (that
requires the cached probability arrays, which aren't persisted to disk);
instead this script integrates the already-computed Sensitivity/Specificity
threshold-sweep curve directly, which is the right approach for the plot
itself (curve shape) while the precise AUC values already computed and
validated in the original run are used for the annotated/tabulated AUC
(see PRECOMPUTED_AUC below -- update these if you rerun the analysis and
get different numbers).

Usage:
    python plot_roc_curve_supplementary.py
"""
import os
import numpy as np
import pandas as pd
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

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
OUT_DIR = f"{PROJECT_DIR}/results"

# Exact AUC values from the validated run (sklearn roc_auc_score on the
# per-pixel probability maps -- the precise, correct computation). The
# curve plotted below (from the threshold-sweep CSV) is for visualizing
# shape; these numbers are what should be reported/annotated, since they
# don't depend on the coarseness of the 99-point threshold grid.
PRECOMPUTED = {
    "Curated BUSI": dict(
        csv="sens_spec_curve_Curated_BUSI_prepared_lsam.csv",
        n=78, macro_auc=0.9974, macro_auc_sd=0.0037,
        youden_tau=0.03, youden_sens=0.9854, youden_spec=0.9686,
        sens_at_05=0.9373, spec_at_05=0.9869,
        color="#2f7d31",
    ),
    "BUS-BRA": dict(
        csv="sens_spec_curve_BUSBRA_prepared_lsam.csv",
        n=1875, macro_auc=0.9981, macro_auc_sd=0.0040,
        youden_tau=0.24, youden_sens=0.9894, youden_spec=0.9748,
        sens_at_05=0.9803, spec_at_05=0.9812,
        color="#b71d1c",
    ),
}

fig, ax = plt.subplots(figsize=(6.5, 6))

table_rows = []
for label, info in PRECOMPUTED.items():
    csv_path = os.path.join(OUT_DIR, info["csv"])
    if not os.path.exists(csv_path):
        print(f"WARNING: {csv_path} not found -- skipping {label}. "
              f"(Run compute_sensitivity_specificity_curves.py --data_roots ... first.)")
        continue
    df = pd.read_csv(csv_path)
    fpr = 1 - df["macro_specificity"]
    tpr = df["macro_sensitivity"]
    order = np.argsort(fpr)
    ax.plot(fpr.to_numpy()[order], tpr.to_numpy()[order], color=info["color"], linewidth=2.2,
            label=f"{label} (AUC={info['macro_auc']:.3f}, n={info['n']})")
    ax.scatter([1 - info["youden_spec"]], [info["youden_sens"]], color=info["color"],
               marker="o", s=70, zorder=5, edgecolors="black", linewidths=0.8)

    table_rows.append({
        "Dataset": label, "n": info["n"],
        "AUC": f"{info['macro_auc']:.4f} \u00b1 {info['macro_auc_sd']:.4f}",
        "Youden \u03c4*": f"{info['youden_tau']:.2f}",
        "Sens. at \u03c4*": f"{info['youden_sens']:.4f}",
        "Spec. at \u03c4*": f"{info['youden_spec']:.4f}",
        "Sens. at \u03c4=0.5": f"{info['sens_at_05']:.4f}",
        "Spec. at \u03c4=0.5": f"{info['spec_at_05']:.4f}",
    })

ax.plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
ax.set_xlabel("1 \u2212 Specificity (FPR)")
ax.set_ylabel("Sensitivity (TPR)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.legend(loc="lower right")
ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "figS2_roc_curve.png")
plt.savefig(out_path, dpi=200, bbox_inches="tight")
print("Saved:", out_path)

if table_rows:
    table_df = pd.DataFrame(table_rows)
    print("\n=== Table for manuscript (Supplementary) ===")
    print(table_df.to_string(index=False))
    table_csv = os.path.join(OUT_DIR, "table_roc_auc_summary.csv")
    table_df.to_csv(table_csv, index=False)
    print("\nSaved:", table_csv)

print("\nUpload figS2_roc_curve.png back to embed as Supplementary Figure S2.")
