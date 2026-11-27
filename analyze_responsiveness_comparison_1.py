"""
analyze_responsiveness_comparison.py

Formal class comparison for Table V (lesion-size responsiveness by class),
previously reported as descriptive mean +/- SD only with no significance
test, CI on the difference, or effect size.

Given the reported variance disparity between classes (benign SD~0.091 vs
malignant SD~0.048, nearly 2x), this reports:
  1. Welch's t-test (does not assume equal variances -- appropriate here)
  2. Mann-Whitney U test (nonparametric, robust to the unequal variances
     and any non-normality, as a cross-check on Welch's result)
  3. Bootstrap 95% CI on the difference in means (percentile method,
     resampling each group independently, which is valid under unequal
     variances unlike a naive pooled-variance approach)
  4. Effect size: both Cohen's d (Welch-adjusted, i.e. using the average
     of the two group SDs rather than a pooled SD that assumes equal
     variance) and Cliff's delta (a fully nonparametric, rank-based
     effect size that makes no distributional assumptions at all -- the
     more defensible one to lead with given the variance disparity)

Usage:
    python analyze_responsiveness_comparison.py --csv results/lesion_size_responsiveness.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind, mannwhitneyu


def cliffs_delta(x, y):
    """Cliff's delta: fraction of pairs where x > y minus fraction where x < y.
    Ranges [-1, 1]; 0 = complete overlap, +/-1 = complete separation.
    Rule of thumb (Romano et al. 2006): |d|<0.147 negligible, <0.33 small,
    <0.474 medium, else large."""
    nx, ny = len(x), len(y)
    greater = sum(1 for xi in x for yi in y if xi > yi)
    less = sum(1 for xi in x for yi in y if xi < yi)
    return (greater - less) / (nx * ny)


def welch_cohens_d(x, y):
    """Cohen's d using the average of the two group SDs (appropriate under
    unequal variances) rather than a pooled SD that assumes equal variance."""
    mean_diff = np.mean(x) - np.mean(y)
    avg_sd = np.sqrt((np.var(x, ddof=1) + np.var(y, ddof=1)) / 2)
    return mean_diff / avg_sd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--n_bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    benign = df[df["class"] == "benign"]["responsiveness"].to_numpy()
    malignant = df[df["class"] == "malignant"]["responsiveness"].to_numpy()

    print(f"Benign:    n={len(benign)}, mean={benign.mean():.4f}, SD={benign.std(ddof=1):.4f}")
    print(f"Malignant: n={len(malignant)}, mean={malignant.mean():.4f}, SD={malignant.std(ddof=1):.4f}")
    print(f"Variance ratio (benign/malignant): {benign.var(ddof=1) / malignant.var(ddof=1):.2f}")

    print("\n=== 1. Welch's t-test (unequal variances) ===")
    t_stat, p_welch = ttest_ind(malignant, benign, equal_var=False)
    print(f"t = {t_stat:.4f}, p = {p_welch:.6e}")

    print("\n=== 2. Mann-Whitney U test (nonparametric cross-check) ===")
    u_stat, p_mwu = mannwhitneyu(malignant, benign, alternative="two-sided")
    print(f"U = {u_stat:.1f}, p = {p_mwu:.6e}")

    print("\n=== 3. Bootstrap 95% CI on the difference in means (malignant - benign) ===")
    rng = np.random.default_rng(seed=args.seed)
    boot_diffs = np.empty(args.n_bootstrap)
    for i in range(args.n_bootstrap):
        b_sample = rng.choice(benign, size=len(benign), replace=True)
        m_sample = rng.choice(malignant, size=len(malignant), replace=True)
        boot_diffs[i] = m_sample.mean() - b_sample.mean()
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])
    observed_diff = malignant.mean() - benign.mean()
    print(f"Observed difference (malignant - benign): {observed_diff:.4f}")
    print(f"95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")

    print("\n=== 4. Effect sizes ===")
    d = welch_cohens_d(malignant, benign)
    delta = cliffs_delta(malignant, benign)
    print(f"Cohen's d (Welch-adjusted, average-SD denominator): {d:.3f}")

    def interpret_d(dv):
        ad = abs(dv)
        if ad < 0.2: return "negligible"
        elif ad < 0.5: return "small"
        elif ad < 0.8: return "medium"
        else: return "large"
    print(f"  ({interpret_d(d)} by conventional thresholds)")

    print(f"Cliff's delta (nonparametric, rank-based, no distributional assumptions): {delta:.3f}")

    def interpret_delta(dv):
        ad = abs(dv)
        if ad < 0.147: return "negligible"
        elif ad < 0.33: return "small"
        elif ad < 0.474: return "medium"
        else: return "large"
    print(f"  ({interpret_delta(delta)} by Romano et al. 2006 thresholds)")

    print("\nFor the manuscript, report (leading with the nonparametric results given")
    print("the variance disparity):")
    print(f'  "Malignant lesions showed significantly higher responsiveness than benign')
    print(f'  lesions (Mann-Whitney U={u_stat:.0f}, p={p_mwu:.2e}; Welch\'s t={t_stat:.2f}, ')
    print(f'  p={p_welch:.2e}), a difference of {observed_diff:.3f} (95% CI [{ci_lo:.3f}, {ci_hi:.3f}]),')
    print(f'  representing a {interpret_delta(delta)} effect (Cliff\'s delta = {delta:.3f})."')


if __name__ == "__main__":
    main()
