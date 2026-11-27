"""
correlate_operator_fragility_with_characteristics.py

Answers the actual "why" behind "Operator X had highest fragility" by
testing whether each operator's fragility is predicted by its natural
corresponding image characteristic (from Table Z / failure_characteristics
_analysis.csv), rather than leaving the dominant-operator finding as an
unexplained behavioral observation.

Natural pairings tested (operator fragility vs. characteristic):
  - increase_contrast_fragility   vs. lesion_contrast
  - smooth_boundary_fragility     vs. boundary_sharpness
  - change_lesion_size_fragility  vs. irregularity
  - change_lesion_size_fragility  vs. lesion_area_fraction
  - remove_shadow_fragility       vs. shadow_index (posterior contrast)
  - reduce_speckle_noise_fragility vs. noise_level
  - prompt_shift_fragility        vs. irregularity (testing whether
    REGULAR lesions are the ones sensitive to prompt placement, the
    mirror image of the lesion-size/irregularity link)

Also tests whether the categorical dominant operator (most_fragile_
operator, already used for Table IV) differs by each image
characteristic (Kruskal-Wallis across the operator groups), answering
"what does the dominant operator tell us about the lesion" with
evidence rather than narrative alone.

Usage:
    python correlate_operator_fragility_with_characteristics.py
"""
import os
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, kruskal

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
OUT_DIR = f"{PROJECT_DIR}/results"

NATURAL_PAIRINGS = [
    ("increase_contrast_fragility", "lesion_contrast",
     "Does low lesion-background contrast explain contrast-operator fragility?"),
    ("smooth_boundary_fragility", "boundary_sharpness",
     "Do fuzzy boundaries explain boundary-smoothing fragility?"),
    ("change_lesion_size_fragility", "irregularity",
     "Does irregular lesion shape explain lesion-shrinkage fragility?"),
    ("change_lesion_size_fragility", "lesion_area_fraction",
     "Does lesion size explain lesion-shrinkage fragility?"),
    ("remove_shadow_fragility", "shadow_index",
     "Does posterior-region contrast explain shadow-removal fragility?"),
    ("reduce_speckle_noise_fragility", "noise_level",
     "Does background noise explain speckle-reduction fragility?"),
    ("prompt_shift_fragility", "irregularity",
     "Are REGULAR lesions the ones sensitive to prompt placement "
     "(mirror image of the lesion-size/irregularity link)?"),
]


def main():
    cf_path = os.path.join(OUT_DIR, "counterfactual_batch_results.csv")
    feat_path = os.path.join(OUT_DIR, "failure_characteristics_analysis.csv")
    for p in (cf_path, feat_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p} not found.")

    cf_df = pd.read_csv(cf_path)
    feat_df = pd.read_csv(feat_path)
    df = cf_df.merge(feat_df, on="file", how="inner", suffixes=("", "_feat"))
    print(f"Merged {len(df)} cases\n")

    print("=== Does each operator's fragility correlate with its natural image characteristic? ===\n")
    summary_rows = []
    for frag_col, feat_col, question in NATURAL_PAIRINGS:
        if frag_col not in df.columns or feat_col not in df.columns:
            print(f"  SKIPPED ({frag_col} or {feat_col} not found): {question}")
            continue
        sub = df[[frag_col, feat_col]].dropna()
        if len(sub) < 5:
            continue
        rho, p = spearmanr(sub[frag_col], sub[feat_col])
        print(f"  {question}")
        print(f"    {frag_col} vs. {feat_col}: rho={rho:+.3f}, p={p:.4f}, n={len(sub)}")
        summary_rows.append({
            "operator_fragility": frag_col, "characteristic": feat_col,
            "question": question, "rho": rho, "p": p, "n": len(sub),
        })
        print()

    summary_df = pd.DataFrame(summary_rows).sort_values("p")
    print("=== Ranked by significance ===")
    print(summary_df[["operator_fragility", "characteristic", "rho", "p"]].to_string(index=False))

    # ---- Does the CATEGORICAL dominant operator differ by each characteristic? ----
    print("\n\n=== Does the dominant operator group differ in image characteristics? (Kruskal-Wallis) ===\n")
    characteristics = ["lesion_contrast", "boundary_sharpness", "irregularity",
                        "shadow_index", "lesion_area_fraction", "noise_level"]
    kw_rows = []
    for feat_col in characteristics:
        groups = [g[feat_col].dropna().values for _, g in df.groupby("most_fragile_operator")
                  if g[feat_col].notna().sum() >= 3]
        if len(groups) < 2:
            continue
        stat, p = kruskal(*groups)
        print(f"  {feat_col}: H={stat:.3f}, p={p:.4f}")
        means = df.groupby("most_fragile_operator")[feat_col].mean()
        print(f"    group means: {dict(means.round(3))}")
        kw_rows.append({"characteristic": feat_col, "H": stat, "p": p})

    kw_df = pd.DataFrame(kw_rows).sort_values("p")
    print("\n=== Ranked by significance ===")
    print(kw_df.to_string(index=False))

    out_csv = os.path.join(OUT_DIR, "operator_characteristic_correlations.csv")
    summary_df.to_csv(out_csv, index=False)
    kw_csv = os.path.join(OUT_DIR, "dominant_operator_characteristic_kruskal.csv")
    kw_df.to_csv(kw_csv, index=False)
    print("\nSaved:", out_csv)
    print("Saved:", kw_csv)


if __name__ == "__main__":
    main()
