"""
compare_sam_vs_lsam_paired.py

Statistically valid PAIRED comparison: both models were evaluated on the
exact same real BUSI test cases (same file, same preprocessing), so
each case gives one paired (SAM, LSAM) observation. For every metric in
`metrics` below, reports:

  - Paired t-test (assumes differences are ~normal)
  - Wilcoxon signed-rank test (nonparametric, robust to the heavy-tailed
    HD/HD95/ASD distributions seen in the real results -- recommended
    as the primary significance result given how skewed those metrics
    can be)
  - A bootstrap 95% CI for the PAIRED DIFFERENCE itself (resampling case
    indices with replacement, recomputing the mean paired difference each
    time) -- this is what the paper needs alongside the p-value, since a
    p-value alone doesn't convey the size or precision of the effect.

Now includes the pixel-confusion-matrix ratio metrics (Precision, Recall,
Specificity, FP_ratio, FN_ratio) alongside DSC/HD/HD95/ASD. Raw TP/FP/FN/TN
counts are intentionally NOT included in this comparison -- they aren't
comparable across cases of different lesion size, so a paired test on the
ratios (not the raw counts) is what's meaningful here.

Usage:
    python compare_sam_vs_lsam_paired.py
"""
import pandas as pd
import numpy as np
from scipy.stats import ttest_rel, wilcoxon

RESULTS_DIR = "/home/shqipe/Desktop/conterfactual_lsam/results"
N_BOOTSTRAP = 2000
SEED = 42

sam = pd.read_csv(f"{RESULTS_DIR}/sam_baseline_test_all_results.csv")
lsam = pd.read_csv(f"{RESULTS_DIR}/lsam_v2_test_all_results.csv")

merged = pd.merge(sam, lsam, on="file", suffixes=("_sam", "_lsam"))
print(f"Paired cases (present in both): {len(merged)} / {len(sam)} SAM, {len(lsam)} LSAM")
if len(merged) < min(len(sam), len(lsam)):
    print("WARNING: some files didn't match between the two CSVs -- check for "
          "cases that were excluded (non-finite metrics) in only one run.")

metrics = ["DSC", "HD", "HD95", "ASD", "Precision", "Recall", "Specificity", "FP_ratio", "FN_ratio"]

rng = np.random.default_rng(seed=SEED)
n = len(merged)

print("\n======================================")
print("SAM vs LSAM v2 -- PAIRED comparison on real BUSI test set (n=%d)" % n)
print("======================================\n")

ci_rows = []
for metric in metrics:
    sam_vals = merged[f"{metric}_sam"].to_numpy()
    lsam_vals = merged[f"{metric}_lsam"].to_numpy()

    # Drop any pairs where either side is NaN for this metric (e.g. a
    # degenerate empty-prediction case that slipped through) so the
    # paired tests don't choke on NaNs.
    valid = np.isfinite(sam_vals) & np.isfinite(lsam_vals)
    if valid.sum() < n:
        print(f"NOTE: {metric}: dropping {n - valid.sum()} pair(s) with non-finite values before testing")
    sam_vals = sam_vals[valid]
    lsam_vals = lsam_vals[valid]
    n_metric = len(sam_vals)

    diff = lsam_vals - sam_vals
    t_stat, p_ttest = ttest_rel(lsam_vals, sam_vals)
    w_stat, p_wilcoxon = wilcoxon(lsam_vals, sam_vals)

    def sig(p):
        if p < 0.001: return "***"
        elif p < 0.01: return "**"
        elif p < 0.05: return "*"
        return "n.s."

    # Bootstrap 95% CI for the mean PAIRED DIFFERENCE (resample case indices,
    # keeping each case's SAM/LSAM pairing intact -- not resampling the two
    # groups independently, which would break the pairing).
    boot_diffs = np.empty(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        idx = rng.integers(0, n_metric, size=n_metric)
        boot_diffs[i] = diff[idx].mean()
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    print(f"Metric: {metric}  (n={n_metric})")
    print(f"  SAM:  {sam_vals.mean():.4f} +/- {sam_vals.std():.4f}")
    print(f"  LSAM: {lsam_vals.mean():.4f} +/- {lsam_vals.std():.4f}")
    print(f"  Mean paired difference (LSAM - SAM): {diff.mean():.4f}, 95% CI [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"  Paired t-test:        t={t_stat:.4f}, p={p_ttest:.6f} {sig(p_ttest)}")
    print(f"  Wilcoxon signed-rank: W={w_stat:.4f}, p={p_wilcoxon:.6f} {sig(p_wilcoxon)}  <- recommended primary result")
    print("--------------------------------------")

    ci_rows.append({
        "metric": metric, "n": n_metric, "mean_paired_diff": diff.mean(),
        "ci_lower_2.5%": ci_lo, "ci_upper_97.5%": ci_hi,
        "wilcoxon_p": p_wilcoxon, "ttest_p": p_ttest,
    })

pd.DataFrame(ci_rows).to_csv(f"{RESULTS_DIR}/sam_vs_lsam_paired_diff_ci.csv", index=False)
print(f"\nSaved: {RESULTS_DIR}/sam_vs_lsam_paired_diff_ci.csv")
print("\nReport the Wilcoxon result as primary in the paper given how skewed")
print("HD/HD95/ASD tend to be (paired-t assumes ~normal differences, which is")
print("often questionable for the boundary-distance metrics). Report the 95%")
print("CI on the paired difference alongside the p-value, not the p-value alone.")
