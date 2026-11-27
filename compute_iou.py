"""
compute_iou.py

Adds IoU to the segmentation comparison, derived correctly from the
already-computed per-case DSC values (IoU = DSC / (2 - DSC), the exact
algebraic relationship between Dice and Jaccard/IoU for the same
prediction-vs-reference overlap) -- NOT by transforming the already-
reported MEAN DSC, which would be wrong: IoU is a nonlinear function of
DSC, so mean(IoU) != f(mean(DSC)). This computes IoU per case first,
then aggregates, matching how DSC itself was originally computed.

Reuses the same paired-comparison machinery as compare_sam_vs_lsam_paired.py
(Wilcoxon, paired t-test, bootstrap 95% CI on the paired difference) so
IoU gets the same statistical rigor as the other four metrics in Table III,
not just a bare mean.

Usage:
    python compute_iou.py
"""
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, wilcoxon

RESULTS_DIR = "/home/shqipe/Desktop/conterfactual_lsam/results"
N_BOOTSTRAP = 2000
SEED = 42


def dsc_to_iou(dsc):
    """IoU = DSC / (2 - DSC). Undefined (division issue) only at DSC=2,
    which is impossible since DSC is bounded in [0,1]."""
    return dsc / (2 - dsc)


def main():
    sam = pd.read_csv(f"{RESULTS_DIR}/sam_baseline_test_all_results.csv")
    lsam = pd.read_csv(f"{RESULTS_DIR}/lsam_v2_test_all_results.csv")

    sam["IoU"] = dsc_to_iou(sam["DSC"])
    lsam["IoU"] = dsc_to_iou(lsam["DSC"])

    merged = pd.merge(sam[["file", "IoU"]], lsam[["file", "IoU"]], on="file", suffixes=("_sam", "_lsam"))
    print(f"Paired cases: {len(merged)}")

    sam_vals = merged["IoU_sam"].to_numpy()
    lsam_vals = merged["IoU_lsam"].to_numpy()
    diff = lsam_vals - sam_vals
    n = len(merged)

    print("\n=== IoU (derived from per-case DSC, then aggregated) ===")
    print(f"SAM:  {sam_vals.mean():.4f} +/- {sam_vals.std():.4f}")
    print(f"LSAM: {lsam_vals.mean():.4f} +/- {lsam_vals.std():.4f}")

    t_stat, p_ttest = ttest_rel(lsam_vals, sam_vals)
    w_stat, p_wilcoxon = wilcoxon(lsam_vals, sam_vals)

    rng = np.random.default_rng(seed=SEED)
    boot_diffs = np.empty(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, size=n)
        boot_diffs[i] = diff[idx].mean()
    ci_lo, ci_hi = np.percentile(boot_diffs, [2.5, 97.5])

    def sig(p):
        if p < 0.001: return "***"
        elif p < 0.01: return "**"
        elif p < 0.05: return "*"
        return "n.s."

    print(f"Mean paired difference (LSAM - SAM): {diff.mean():.4f}, 95% CI [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"Paired t-test:        t={t_stat:.4f}, p={p_ttest:.6f} {sig(p_ttest)}")
    print(f"Wilcoxon signed-rank: W={w_stat:.4f}, p={p_wilcoxon:.6f} {sig(p_wilcoxon)}  <- recommended primary result")

    print("\nFor Table III, add a row:")
    sig_text = "< 0.001" if p_wilcoxon < 0.001 else f"= {p_wilcoxon:.3f}"
    print(f'  ["IoU \\u2191", "{sam_vals.mean():.3f} \\u00B1 {sam_vals.std():.3f}", '
          f'"{lsam_vals.mean():.3f} \\u00B1 {lsam_vals.std():.3f}", '
          f'"{diff.mean():+.3f}", "[{ci_lo:.3f}, {ci_hi:.3f}]", "p {sig_text}"],')


if __name__ == "__main__":
    main()
