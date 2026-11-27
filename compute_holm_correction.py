"""
compute_holm_correction.py

Recomputes the five paired Wilcoxon tests behind Table III (DSC, IoU, HD,
HD95, ASD) at full floating-point precision (not the 6-decimal-rounded
"0.000000" the terminal printed before), then applies Holm-Bonferroni
correction for the multiple comparisons -- five tests reported together
without correction is exactly the kind of thing a reviewer can reasonably
ask about, even when (as here) every p-value is far below any reasonable
threshold either way.

Usage:
    python compute_holm_correction.py
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RESULTS_DIR = "/home/shqipe/Desktop/conterfactual_lsam/results"


def dsc_to_iou(dsc):
    return dsc / (2 - dsc)


def holm_bonferroni(p_values):
    """Returns adjusted p-values via Holm-Bonferroni step-down procedure.
    Sorts ascending, multiplies smallest by n, next by n-1, etc., then
    enforces monotonicity (each adjusted p >= the previous one)."""
    n = len(p_values)
    order = np.argsort(p_values)
    sorted_p = np.array(p_values)[order]
    adjusted = np.empty(n)
    for i, p in enumerate(sorted_p):
        adjusted[i] = min((n - i) * p, 1.0)
    for i in range(1, n):
        adjusted[i] = max(adjusted[i], adjusted[i - 1])
    result = np.empty(n)
    result[order] = adjusted
    return result


def main():
    sam = pd.read_csv(f"{RESULTS_DIR}/sam_baseline_test_all_results.csv")
    lsam = pd.read_csv(f"{RESULTS_DIR}/lsam_v2_test_all_results.csv")

    sam["IoU"] = dsc_to_iou(sam["DSC"])
    lsam["IoU"] = dsc_to_iou(lsam["DSC"])

    merged = pd.merge(sam, lsam, on="file", suffixes=("_sam", "_lsam"))
    metrics = ["DSC", "IoU", "HD", "HD95", "ASD"]

    print(f"Paired cases: {len(merged)}\n")
    raw_p_values = []
    for metric in metrics:
        sam_vals = merged[f"{metric}_sam"].to_numpy()
        lsam_vals = merged[f"{metric}_lsam"].to_numpy()
        w_stat, p = wilcoxon(lsam_vals, sam_vals)
        raw_p_values.append(p)
        print(f"{metric:6s}: W={w_stat:.4f}, raw p={p:.4e}")

    adjusted = holm_bonferroni(raw_p_values)

    print("\n=== Holm-Bonferroni corrected p-values ===")
    print(f"{'Metric':8s} {'Raw p':>14s} {'Adjusted p':>14s} {'Still sig. at 0.05?':>20s}")
    for metric, raw, adj in zip(metrics, raw_p_values, adjusted):
        sig = "Yes" if adj < 0.05 else "No"
        print(f"{metric:8s} {raw:14.4e} {adj:14.4e} {sig:>20s}")

    print("\nFor the paper, report:")
    for metric, raw, adj in zip(metrics, raw_p_values, adjusted):
        if adj < 0.001:
            adj_str = "p_adj < 0.001"
        else:
            adj_str = f"p_adj = {adj:.4f}"
        print(f"  {metric}: raw p = {raw:.2e}, {adj_str}")


if __name__ == "__main__":
    main()
