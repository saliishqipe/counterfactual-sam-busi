"""
table_x_frozen_thresholds.py

Computes the complete Table X row set -- mean fragility, max fragility,
lesion-size fragility, prompt-shift fragility, mean operator disagreement,
number of valid operators -- under the FROZEN validation-derived good/poor
classification (from derive_thresholds_from_validation.py), rather than
the exploratory test-set Otsu split.

Table XI (the Spearman correlations) does NOT need to change: correlations
are computed across all cases and do not depend on the good/poor split at
all, so those numbers are unaffected by which thresholding method is used.

Usage:
    python table_x_frozen_thresholds.py
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
OUT_DIR = f"{PROJECT_DIR}/results"

OPERATORS = ("increase_contrast", "reduce_speckle_noise", "smooth_boundary",
             "change_lesion_size", "remove_shadow", "prompt_shift")


def mwu(poor, good, label):
    poor, good = poor.dropna(), good.dropna()
    if len(poor) < 2 or len(good) < 2:
        print(f"  {label:32s}: not enough data")
        return
    stat, p = mannwhitneyu(poor, good, alternative="two-sided")
    print(f"  {label:32s}: poor={poor.mean():.4f} \u00b1 {poor.std():.4f}   "
          f"good={good.mean():.4f} \u00b1 {good.std():.4f}   p={p:.5f}")


def main():
    csv_path = os.path.join(OUT_DIR, "good_poor_frozen_threshold_classification.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found. Run derive_thresholds_from_validation.py first.")
    df = pd.read_csv(csv_path)

    frag_cols = [f"{op}_fragility" for op in OPERATORS]
    reached_cols = [f"{op}_reached" for op in OPERATORS]
    if "mean_fragility" not in df.columns:
        df["mean_fragility"] = df[frag_cols].mean(axis=1)
    if "max_fragility" not in df.columns:
        df["max_fragility"] = df[frag_cols].max(axis=1)
    df["mean_operator_dice_drop"] = 1 - df[[f"{op}_dice" for op in OPERATORS]].mean(axis=1)
    df["n_operators_reached"] = df[reached_cols].sum(axis=1)

    poor = df.group == "poor"
    good = df.group == "good"
    n_poor, n_good = poor.sum(), good.sum()
    print(f"=== Table X (frozen validation-derived thresholds): n_poor={n_poor}, n_good={n_good} ===\n")

    mwu(df.loc[poor, "mean_fragility"], df.loc[good, "mean_fragility"], "Mean fragility")
    mwu(df.loc[poor, "max_fragility"], df.loc[good, "max_fragility"], "Maximum fragility")
    mwu(df.loc[poor, "change_lesion_size_fragility"], df.loc[good, "change_lesion_size_fragility"],
        "Lesion-size fragility")
    mwu(df.loc[poor, "prompt_shift_fragility"], df.loc[good, "prompt_shift_fragility"],
        "Prompt-shift fragility")
    mwu(df.loc[poor, "mean_operator_dice_drop"], df.loc[good, "mean_operator_dice_drop"],
        "Mean operator disagreement")
    mwu(df.loc[poor, "n_operators_reached"], df.loc[good, "n_operators_reached"],
        "Number of valid operators")

    out_csv = os.path.join(OUT_DIR, "table_x_frozen_thresholds_summary.csv")
    df.to_csv(out_csv, index=False)
    print("\nSaved:", out_csv)


if __name__ == "__main__":
    main()
