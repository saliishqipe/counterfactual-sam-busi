"""
analyze_percentile_fragility.py

Phase 3 robustness check: the fragility score used throughout this paper
is range-normalized (1 - m*/m_max), which depends entirely on the six
manually-calibrated search ranges in Table II being "fair" relative to
each other -- an operator with a too-generous m_max looks artificially
robust, and vice versa. This is a real methodological assumption, not
just a presentation choice.

This script recomputes fragility using PERCENTILE normalization instead:
each case's m* for a given operator is ranked against all OTHER cases'
m* for that SAME operator, so fragility depends only on relative
ordering within the operator's own empirical distribution, not on the
absolute magnitude scale or the chosen m_max. Cases that never reached
validity are treated as censored at m_max (Phase 2's censored-data
framing) and ranked as the most-robust tier for that operator, not
silently dropped or coded as an arbitrary fragility=0.

Then re-derives "dominant operator per case" and the benign/malignant
Fisher's exact association under this alternative normalization, to test
whether the paper's headline finding depends on the specific range
calibration in Table II or is robust to it.

Usage:
    python analyze_percentile_fragility.py --csv results/counterfactual_batch_results.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, chi2_contingency, spearmanr

OPERATORS = ("increase_contrast", "reduce_speckle_noise", "smooth_boundary",
             "change_lesion_size", "remove_shadow", "prompt_shift")


def compute_percentile_fragility(df):
    """For each operator: rank m* across all 78 cases (non-reached cases
    treated as m* = m_max, i.e. tied at the most-robust end). Percentile
    fragility = 1 - percentile_rank(m*), so smaller m* (more fragile) ->
    fragility close to 1, larger/censored m* -> fragility close to 0.

    IMPORTANT tie-handling: uses method='max' for the rank (not the
    pandas default 'average'). When most of an operator's 78 cases are
    censored (tied at m_max, e.g. increase_contrast reaches validity in
    only ~2/78 cases), 'average' tie-breaking assigns that entire tied
    block a MIDDLING percentile (~50th), which incorrectly inflates
    their fragility to ~0.5 instead of correctly placing them at the
    robust end near 0 -- exactly the failure mode that would spuriously
    make rarely-triggered operators "win" the dominant-operator
    comparison. Since m_max is the LARGEST value in the distribution
    (least fragile), the tied block should receive the HIGHEST rank in
    its tied group -- method='max' does this correctly (verified: gives
    a 76-way tie at the top of a 78-case distribution a percentile of
    100%, not ~50% as 'average' would, and not ~4% as 'min' would give
    in the wrong direction).
    """
    out = df.copy()
    for op in OPERATORS:
        m_col = f"{op}_m_star"
        reached_col = f"{op}_reached"
        max_range_col = f"{op}_max_range"

        effective_m = df[m_col].copy()
        censored_mask = ~df[reached_col].astype(bool)
        effective_m[censored_mask] = df.loc[censored_mask, max_range_col]

        pct_rank = effective_m.rank(pct=True, method="max")
        out[f"{op}_percentile_fragility"] = 1 - pct_rank

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    df = compute_percentile_fragility(df)

    print("=" * 70)
    print("1. Correlation between range-normalized and percentile fragility")
    print("=" * 70)
    for op in OPERATORS:
        rho, p = spearmanr(df[f"{op}_fragility"], df[f"{op}_percentile_fragility"])
        print(f"  {op:22s}: Spearman rho = {rho:.3f} (p={p:.2e})")
    print("  (rho close to 1.0 means the two normalizations agree on relative")
    print("   ordering within each operator; this does NOT mean they agree on")
    print("   which operator wins ACROSS operators for a given case, which is")
    print("   the actual quantity used to build Table IV -- checked next.)")

    pct_cols = [f"{op}_percentile_fragility" for op in OPERATORS]
    df["most_fragile_operator_pct"] = df[pct_cols].idxmax(axis=1).str.replace("_percentile_fragility", "", regex=False)

    print("\n" + "=" * 70)
    print("2. Dominant operator per case: range-normalized vs. percentile-normalized")
    print("=" * 70)
    agreement = (df["most_fragile_operator"] == df["most_fragile_operator_pct"]).mean()
    print(f"  Agreement rate: {100*agreement:.1f}% of cases have the same dominant operator under both normalizations")

    disagreements = df[df["most_fragile_operator"] != df["most_fragile_operator_pct"]]
    if len(disagreements) > 0:
        print(f"\n  {len(disagreements)} disagreement(s):")
        print(disagreements[["file", "class", "most_fragile_operator", "most_fragile_operator_pct"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("3. Dominant operator by class, under PERCENTILE normalization")
    print("=" * 70)
    for cls in ["benign", "malignant"]:
        sub = df[df["class"] == cls]
        counts = sub["most_fragile_operator_pct"].value_counts()
        n = len(sub)
        print(f"  {cls} (n={n}):")
        for op, count in counts.items():
            print(f"    {op:22s}: {count} ({100*count/n:.1f}%)")

    print("\n" + "=" * 70)
    print("4. Fisher's exact test, under PERCENTILE normalization")
    print("=" * 70)
    two_op_df = df[df["most_fragile_operator_pct"].isin(["change_lesion_size", "prompt_shift"])]
    contingency = pd.crosstab(two_op_df["class"], two_op_df["most_fragile_operator_pct"])
    print(contingency)
    if contingency.shape == (2, 2):
        odds_ratio, p_fisher = fisher_exact(contingency)
        chi2, p_chi2, _, _ = chi2_contingency(contingency)
        print(f"\n  Fisher's exact: odds ratio = {odds_ratio:.3f}, p = {p_fisher:.6f}")
        print(f"  Chi-square:     chi2 = {chi2:.3f}, p = {p_chi2:.6f}")
    else:
        print("  Contingency table is not 2x2 -- cannot run standard Fisher's exact directly.")

    print("\nInterpretation guide:")
    print("  High dominant-operator agreement (>85%) + Fisher's exact still highly")
    print("    significant under percentile normalization: the headline finding does")
    print("    NOT depend on the specific range calibration in Table II -- report this")
    print("    as a robustness check confirming the result.")
    print("  Meaningfully lower agreement or the association losing significance:")
    print("    the finding is at least partly an artifact of range calibration choices")
    print("    -- this would need to be reported as a real limitation, not buried.")


if __name__ == "__main__":
    main()
