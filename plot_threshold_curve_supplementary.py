"""
plot_threshold_curve_supplementary.py

Supplementary figure: LSAM v2's own Sensitivity and Specificity plotted
against the classification threshold tau, with the operating threshold
(tau=0.5, used for every reported mask in the paper) marked explicitly.

Uses ONLY LSAM v2 on Curated BUSI -- this is a segmentation-evaluation
support figure, not part of the central explainability contribution, so
it belongs in Supplementary Material, not the main Results.

Requires NO new model inference -- reads the CSV already saved by
compute_sensitivity_specificity_curves.py.

Usage:
    python plot_threshold_curve_supplementary.py
"""
import os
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

csv_path = os.path.join(OUT_DIR, "sens_spec_curve_Curated_BUSI_prepared_lsam.csv")
if not os.path.exists(csv_path):
    raise FileNotFoundError(
        f"{csv_path} not found. Run compute_sensitivity_specificity_curves.py "
        f"--data_roots data/Curated_BUSI_prepared first (LSAM v2 already "
        f"computed for this dataset in a previous run, so this should already exist)."
    )

df = pd.read_csv(csv_path)

fig, ax = plt.subplots(figsize=(6.5, 5))
ax.plot(df["threshold"], df["macro_sensitivity"], color="#2f7d31", linewidth=2.2, label="Sensitivity")
ax.plot(df["threshold"], df["macro_specificity"], color="#b71d1c", linewidth=2.2, label="Specificity")

OPERATING_THRESHOLD = 0.5
ax.axvline(OPERATING_THRESHOLD, color="black", linestyle="--", linewidth=1, alpha=0.6)
sens_at_op = df.loc[(df["threshold"] - OPERATING_THRESHOLD).abs().idxmin(), "macro_sensitivity"]
spec_at_op = df.loc[(df["threshold"] - OPERATING_THRESHOLD).abs().idxmin(), "macro_specificity"]
ax.text(OPERATING_THRESHOLD + 0.02, 0.05,
        f"operating threshold (\u03c4=0.5)\nused for all reported masks\nSens={sens_at_op:.3f}, Spec={spec_at_op:.3f}",
        fontsize=11, color="black", va="bottom")

ax.set_xlabel("Probability threshold \u03c4")
ax.set_ylabel("Metric value (macro-averaged per case)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.legend(loc="center right")
ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "figS1_threshold_curve.png")
plt.savefig(out_path, dpi=200, bbox_inches="tight")
print("Saved:", out_path)
print(f"At operating threshold tau={OPERATING_THRESHOLD}: Sensitivity={sens_at_op:.4f}, Specificity={spec_at_op:.4f}")
