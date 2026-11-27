"""
validate_explanation_framework.py

Answers the actual question the paper needs answered: does the
counterfactual explanation framework (fragility, dominant operator)
carry real information about WHERE and WHY segmentation fails -- not
"is LSAM v2 better than SAM," and not a new uncertainty pipeline built
from scratch. Everything this script needs already exists:

  - results/lsam_v2_test_all_results.csv   (DSC, Sensitivity, Specificity,
    FP_ratio, FN_ratio per case -- from evaluate_lsam_v2.py / v3)
  - results/counterfactual_batch_results.csv  (per-operator fragility,
    m_star, Dice, and the dominant/most-fragile operator per case --
    already computed by your existing counterfactual batch pipeline)

No model inference, no re-implementing perturbation operators. Just the
merge-and-correlate analysis a reviewer would actually want to see:

  1. Define good vs. poor predictions from Sensitivity/Specificity
     (Otsu-derived, per the mentorship-session guidance).
  2. Do poor predictions have significantly higher fragility (mean
     across all 6 operators, and the single most-fragile operator's
     value) than good predictions? (Mann-Whitney U)
  3. Do poor predictions get FEWER "not reached" (robust) operator
     outcomes -- i.e. does the search find a counterfactual more often
     for poor cases? (Mann-Whitney U on n_reached)
  4. Does the DISTRIBUTION of the dominant/most-fragile operator differ
     between good and poor cases? (chi-square / Fisher's exact)
  5. Spearman correlations between mean fragility and each of DSC,
     Sensitivity, Specificity, FP_ratio, FN_ratio -- and the same
     correlation broken out per INDIVIDUAL operator, to identify which
     operator's fragility is most diagnostic of failure.
  6. All of the above repeated within benign and malignant subgroups
     separately, connecting this analysis to the existing Table IV
     malignancy-association result rather than treating it separately.

This is the case-level version of the validation. A pixel-level spatial
version (does the uncertainty map activate specifically ON the FP/FN
pixels, not just correlate at the case level) is a natural follow-up
but requires re-running inference at each operator's already-calibrated
m_star -- happy to build that next if this case-level result looks
promising and you want the spatial confirmation too.

Usage:
    python validate_explanation_framework.py --data_root data/Curated_BUSI_prepared
"""
import os
import argparse
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, fisher_exact, chi2_contingency, spearmanr
from skimage.filters import threshold_otsu

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
OUT_DIR = f"{PROJECT_DIR}/results"

OPERATORS = ("increase_contrast", "reduce_speckle_noise", "smooth_boundary",
             "change_lesion_size", "remove_shadow", "prompt_shift")

ILLUSTRATIVE_CUTOFF = 0.75


def otsu_or_fallback(values):
    values = np.asarray(values)
    if len(np.unique(values)) < 2:
        return float(np.median(values))
    return float(threshold_otsu(values))


def mwu(poor, good, label):
    poor, good = poor.dropna(), good.dropna()
    if len(poor) < 2 or len(good) < 2:
        print(f"  {label:32s}: not enough data in one group")
        return
    stat, p = mannwhitneyu(poor, good, alternative="two-sided")
    direction = ">" if poor.mean() > good.mean() else "<"
    print(f"  {label:32s}: poor={poor.mean():.4f}+/-{poor.std():.4f}  "
          f"good={good.mean():.4f}+/-{good.std():.4f}   (poor {direction} good)   "
          f"U={stat:.1f}, p={p:.5f}")


def spearman_report(x, y, label):
    mask = x.notna() & y.notna()
    if mask.sum() < 5:
        print(f"  {label:40s}: not enough data")
        return
    rho, p = spearmanr(x[mask], y[mask])
    print(f"  {label:40s}: rho={rho:+.4f}, p={p:.5f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True,
                         help="Only used to locate the two results CSVs by "
                              "convention; no images/models are touched.")
    parser.add_argument("--results_csv", default=None)
    parser.add_argument("--cf_csv", default=None,
                         help="Default: results/counterfactual_batch_results.csv")
    parser.add_argument("--threshold_method", choices=["otsu", "illustrative"],
                         default="otsu")
    args = parser.parse_args()

    results_csv = args.results_csv or os.path.join(OUT_DIR, "lsam_v2_test_all_results.csv")
    cf_csv = args.cf_csv or os.path.join(OUT_DIR, "counterfactual_batch_results.csv")

    for path in (results_csv, cf_csv):
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found.")

    seg_df = pd.read_csv(results_csv)
    cf_df = pd.read_csv(cf_csv)

    df = seg_df.merge(cf_df, on="file", how="inner", suffixes=("", "_cf"))
    print(f"Merged {len(df)} cases (segmentation results x counterfactual batch)")
    if len(df) != len(seg_df) or len(df) != len(cf_df):
        print(f"  NOTE: {len(seg_df)} in results_csv, {len(cf_df)} in cf_csv, "
              f"{len(df)} matched -- check for filename mismatches if this is unexpected.")

    # ---- Derived per-case counterfactual summary metrics ----
    frag_cols = [f"{op}_fragility" for op in OPERATORS]
    dice_cols = [f"{op}_dice" for op in OPERATORS]
    reached_cols = [f"{op}_reached" for op in OPERATORS]

    df["mean_fragility"] = df[frag_cols].mean(axis=1)
    df["max_fragility"] = df[frag_cols].max(axis=1)
    df["mean_operator_dice_drop"] = 1 - df[dice_cols].mean(axis=1)
    df["n_operators_reached"] = df[reached_cols].sum(axis=1)

    # ---- 1. Good/poor split from Sensitivity/Specificity ----
    sens_otsu = otsu_or_fallback(df["Recall"])
    spec_otsu = otsu_or_fallback(df["Specificity"])
    sens_thresh, spec_thresh = (
        (sens_otsu, spec_otsu) if args.threshold_method == "otsu"
        else (ILLUSTRATIVE_CUTOFF, ILLUSTRATIVE_CUTOFF)
    )
    print(f"\n=== Good/poor split (method={args.threshold_method}) ===")
    print(f"  Sensitivity threshold: {sens_thresh:.4f}   Specificity threshold: {spec_thresh:.4f}")
    df["group"] = np.where(
        (df["Recall"] < sens_thresh) | (df["Specificity"] < spec_thresh), "poor", "good"
    )
    n_poor, n_good = (df.group == "poor").sum(), (df.group == "good").sum()
    print(f"  {n_poor} poor / {n_good} good ({100*n_poor/len(df):.1f}% flagged poor)")

    poor_mask, good_mask = df.group == "poor", df.group == "good"

    # ---- 2 & 3. Fragility / reached-count: poor vs. good ----
    print("\n=== Does fragility track the good/poor split? (Mann-Whitney U) ===")
    mwu(df.loc[poor_mask, "mean_fragility"], df.loc[good_mask, "mean_fragility"], "mean_fragility (all 6 ops)")
    mwu(df.loc[poor_mask, "max_fragility"], df.loc[good_mask, "max_fragility"], "max_fragility (dominant op)")
    mwu(df.loc[poor_mask, "mean_operator_dice_drop"], df.loc[good_mask, "mean_operator_dice_drop"],
        "mean 1-Dice across operators")
    mwu(df.loc[poor_mask, "n_operators_reached"], df.loc[good_mask, "n_operators_reached"],
        "n_operators_reached (0-6)")

    print("\n=== Per-operator fragility: poor vs. good ===")
    for op in OPERATORS:
        mwu(df.loc[poor_mask, f"{op}_fragility"], df.loc[good_mask, f"{op}_fragility"], op)

    # ---- 4. Dominant operator distribution: good vs. poor ----
    print("\n=== Dominant (most-fragile) operator distribution: good vs. poor ===")
    ct = pd.crosstab(df["group"], df["most_fragile_operator"])
    print(ct)
    if ct.shape[1] >= 2:
        chi2, p_chi2, dof, _ = chi2_contingency(ct.to_numpy())
        print(f"Chi-square test (all operators): chi2={chi2:.4f}, dof={dof}, p={p_chi2:.5f}")
    # Restrict to the two operators that dominate in the existing Table IV analysis,
    # for a directly interpretable 2x2 odds ratio.
    two_op_ct = ct[[c for c in ("change_lesion_size", "prompt_shift") if c in ct.columns]]
    if two_op_ct.shape == (2, 2):
        odds_ratio, p_fisher = fisher_exact(two_op_ct.to_numpy())
        print(f"Fisher's exact (change_lesion_size vs. prompt_shift only): "
              f"odds ratio={odds_ratio:.4f}, p={p_fisher:.5f}")

    # ---- 5. Correlations: fragility vs. segmentation quality metrics ----
    print("\n=== Spearman correlation: mean_fragility vs. segmentation metrics ===")
    for col in ["DSC", "Recall", "Specificity", "FP_ratio", "FN_ratio"]:
        spearman_report(df["mean_fragility"], df[col], f"mean_fragility vs. {col}")

    print("\n=== Spearman correlation: EACH operator's fragility vs. DSC ===")
    print("  (identifies which operator's fragility is most diagnostic of failure)")
    for op in OPERATORS:
        spearman_report(df[f"{op}_fragility"], df["DSC"], f"{op}_fragility vs. DSC")

    # ---- 6. Repeat within benign / malignant subgroups ----
    if "class" in df.columns:
        for cls in sorted(df["class"].dropna().unique()):
            sub = df[df["class"] == cls]
            n_poor_sub = int((sub.group == "poor").sum())
            n_good_sub = int((sub.group == "good").sum())
            print(f"\n=== Subgroup: {cls} (n={len(sub)}, poor={n_poor_sub}, good={n_good_sub}) ===")

            mwu(sub.loc[sub.group == "poor", "mean_fragility"],
                sub.loc[sub.group == "good", "mean_fragility"], "mean_fragility")
            mwu(sub.loc[sub.group == "poor", "max_fragility"],
                sub.loc[sub.group == "good", "max_fragility"], "max_fragility")
            spearman_report(sub["mean_fragility"], sub["DSC"], "mean_fragility vs. DSC")
            spearman_report(sub["max_fragility"], sub["DSC"], "max_fragility vs. DSC")

            # Confound check: does the dominant-operator split survive WITHIN
            # this class alone, or does it only appear when classes are pooled
            # (i.e. is it actually just restating the Table IV malignancy
            # association rather than adding independent information)?
            sub_ct = pd.crosstab(sub["group"], sub["most_fragile_operator"])
            print(f"  Dominant operator within {cls} (good vs. poor):")
            print("  " + sub_ct.to_string().replace("\n", "\n  "))
            if sub_ct.shape[0] == 2 and sub_ct.shape[1] >= 2:
                try:
                    chi2_s, p_chi2_s, dof_s, _ = chi2_contingency(sub_ct.to_numpy())
                    print(f"  Chi-square within {cls}: chi2={chi2_s:.4f}, dof={dof_s}, p={p_chi2_s:.5f}")
                except ValueError as e:
                    print(f"  Chi-square within {cls}: could not compute ({e})")
            else:
                print(f"  (only one group present within {cls} for at least one axis -- "
                      f"cannot test within-subgroup)")

    print("\n=== Interpretation note ===")
    print("If the dominant-operator association (Section 4 above) does NOT survive")
    print("within each class subgroup, but mean_fragility/max_fragility vs. DSC")
    print("correlations DO survive within each subgroup, that indicates: the")
    print("continuous fragility-DSC relationship is real and class-independent,")
    print("while the pooled dominant-operator-vs-poor/good association is likely")
    print("confounded by (i.e. largely restates) the existing malignancy association")
    print("in Table IV, rather than being independent new evidence.")

    # ---- Save ----
    out_csv = os.path.join(OUT_DIR, "explanation_framework_validation.csv")
    df.to_csv(out_csv, index=False)
    print("\nSaved full merged + derived table:", out_csv)


if __name__ == "__main__":
    main()
