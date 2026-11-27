"""
analyze_threshold_sensitivity.py

Phase 4: tests whether the paper's headline finding (counterfactual
sensitivity significantly associated with lesion malignancy) depends on
the specific validity threshold tau=0.9 used throughout, or holds across
a reasonable range of thresholds. A stricter tau (e.g. 0.95) makes
"valid" harder to reach (smaller Dice drop required); a looser tau (0.80)
makes it easier.

Reads the four per-threshold CSVs produced by run_counterfactual_batch.py
(--threshold X --out_csv results/counterfactual_batch_tauXXX.csv) and
reports, for each threshold:
  - valid-counterfactual rate per operator
  - dominant-operator distribution by class
  - Fisher's exact test (change_lesion_size vs prompt_shift, benign vs
    malignant) -- odds ratio, p-value
  - whether the malignancy association remains significant and
    directionally consistent

Usage:
    python analyze_threshold_sensitivity.py \
        --tau095 results/counterfactual_batch_tau095.csv \
        --tau090 results/counterfactual_batch_tau090.csv \
        --tau085 results/counterfactual_batch_tau085.csv \
        --tau080 results/counterfactual_batch_tau080.csv
"""
import argparse

import pandas as pd
from scipy.stats import fisher_exact, chi2_contingency

OPERATORS = ("increase_contrast", "reduce_speckle_noise", "smooth_boundary",
             "change_lesion_size", "remove_shadow", "prompt_shift")


def analyze_one_threshold(df, tau):
    print(f"\n{'='*70}")
    print(f"tau = {tau}")
    print(f"{'='*70}")

    print("Valid-counterfactual rate per operator:")
    for op in OPERATORS:
        rate = 100 * df[f"{op}_reached"].astype(bool).mean()
        print(f"  {op:22s}: {rate:5.1f}% reached")

    dominant_counts = df["most_fragile_operator"].value_counts()
    print("\nOverall dominant-operator distribution:")
    for op, count in dominant_counts.items():
        print(f"  {op:22s}: {count}/{len(df)} ({100*count/len(df):.1f}%)")

    print("\nDominant operator by class:")
    for cls in ["benign", "malignant"]:
        sub = df[df["class"] == cls]
        counts = sub["most_fragile_operator"].value_counts()
        print(f"  {cls} (n={len(sub)}):")
        for op, count in counts.items():
            print(f"    {op:22s}: {count} ({100*count/len(sub):.1f}%)")

    two_op_df = df[df["most_fragile_operator"].isin(["change_lesion_size", "prompt_shift"])]
    contingency = pd.crosstab(two_op_df["class"], two_op_df["most_fragile_operator"])
    print(f"\nContingency table:\n{contingency}")

    result = {"tau": tau, "n_total": len(df)}
    if contingency.shape == (2, 2):
        odds_ratio, p_fisher = fisher_exact(contingency)
        chi2, p_chi2, _, _ = chi2_contingency(contingency)
        print(f"\nFisher's exact: odds ratio = {odds_ratio:.4f}, p = {p_fisher:.6f}")
        print(f"Chi-square:     chi2 = {chi2:.3f}, p = {p_chi2:.6f}")
        result.update({"odds_ratio": odds_ratio, "p_fisher": p_fisher, "chi2": chi2, "p_chi2": p_chi2})
    else:
        print("\nContingency table is not 2x2 -- cannot run standard Fisher's exact.")
        result.update({"odds_ratio": None, "p_fisher": None, "chi2": None, "p_chi2": None})

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tau095", required=True)
    parser.add_argument("--tau090", required=True)
    parser.add_argument("--tau085", required=True)
    parser.add_argument("--tau080", required=True)
    args = parser.parse_args()

    summary_rows = []
    for tau, path in [(0.95, args.tau095), (0.90, args.tau090), (0.85, args.tau085), (0.80, args.tau080)]:
        df = pd.read_csv(path)
        result = analyze_one_threshold(df, tau)
        summary_rows.append(result)

    print(f"\n\n{'='*70}")
    print("SUMMARY ACROSS THRESHOLDS")
    print(f"{'='*70}")
    summary_df = pd.DataFrame(summary_rows)
    print(summary_df.to_string(index=False))

    print("\nInterpretation guide:")
    print("  If odds_ratio stays well below 1.0 and p_fisher stays well below 0.05")
    print("  across all four thresholds, the malignancy association is robust to the")
    print("  choice of validity threshold, not an artifact of tau=0.9 specifically.")
    print("  Large swings in odds_ratio or loss of significance at any tau would mean")
    print("  the finding is at least partly threshold-dependent and should be reported")
    print("  as such, with tau=0.9 clearly stated as the primary, pre-specified choice.")

    summary_df.to_csv("results/threshold_sensitivity_summary.csv", index=False)
    print("\nSaved: results/threshold_sensitivity_summary.csv")


if __name__ == "__main__":
    main()
