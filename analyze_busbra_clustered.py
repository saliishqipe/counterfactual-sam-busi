"""
analyze_busbra_clustered.py

BUS-BRA has 2 images per patient (left/right breast, same 'Case' number
in bus_data.csv). The current paired Wilcoxon test on Table VI/VII treats
all 1875 images as independent, but they're really ~1064 clusters of
1-2 correlated observations each -- violating the independence
assumption a standard paired test requires, and potentially overstating
significance.

This re-tests the SAM-vs-LSAM paired difference using a cluster bootstrap:
resampling PATIENTS (not images) with replacement, so within-patient
correlation is preserved rather than ignored. If the cluster-aware CI is
similar to the naive image-level CI already reported, the original result
is trustworthy despite the clustering. If it widens substantially, that's
a real correction needed.

Usage:
    python analyze_busbra_clustered.py \
        --sam_csv results/sam_baseline_test_all_results.csv \
        --lsam_csv results/lsam_v2_test_all_results.csv \
        --metadata_csv BUS_BRA/BUSBRA/bus_data.csv
"""
import argparse

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sam_csv", required=True)
    parser.add_argument("--lsam_csv", required=True)
    parser.add_argument("--metadata_csv", required=True)
    parser.add_argument("--n_bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sam = pd.read_csv(args.sam_csv)
    lsam = pd.read_csv(args.lsam_csv)
    meta = pd.read_csv(args.metadata_csv)

    meta["suffix"] = meta["ID"].str.replace("bus_", "", regex=False)
    sam["suffix"] = sam["file"].str.replace(".png", "", regex=False).str.split("_", n=1).str[1]
    lsam["suffix"] = lsam["file"].str.replace(".png", "", regex=False).str.split("_", n=1).str[1]

    merged = pd.merge(sam, lsam, on="suffix", suffixes=("_sam", "_lsam"))
    merged = pd.merge(merged, meta[["suffix", "Case"]], on="suffix", how="left")

    n_missing_case = merged["Case"].isna().sum()
    if n_missing_case > 0:
        print(f"WARNING: {n_missing_case} cases could not be matched to a patient Case ID, dropping them")
        merged = merged.dropna(subset=["Case"])

    n_images = len(merged)
    n_patients = merged["Case"].nunique()
    cluster_sizes = merged.groupby("Case").size()
    print(f"Total images: {n_images}, unique patients: {n_patients}")
    print(f"Cluster size distribution: {cluster_sizes.value_counts().to_dict()} "
          f"(images per patient -> number of patients with that many images)")

    def dsc_to_iou(dsc):
        return dsc / (2 - dsc)

    merged["IoU_sam"] = dsc_to_iou(merged["DSC_sam"])
    merged["IoU_lsam"] = dsc_to_iou(merged["DSC_lsam"])

    metrics = ["DSC", "IoU", "HD", "HD95", "ASD"]
    rng = np.random.default_rng(seed=args.seed)
    patient_ids = merged["Case"].unique()

    print("\n" + "=" * 70)
    print("CLUSTER BOOTSTRAP (resampling PATIENTS, not images) vs. NAIVE image-level CI")
    print("=" * 70)

    for metric in metrics:
        diff = merged[f"{metric}_lsam"] - merged[f"{metric}_sam"]
        merged[f"{metric}_diff"] = diff

        naive_boot = np.empty(args.n_bootstrap)
        diff_vals = diff.to_numpy()
        for i in range(args.n_bootstrap):
            idx = rng.integers(0, len(diff_vals), size=len(diff_vals))
            naive_boot[i] = diff_vals[idx].mean()
        naive_ci = np.percentile(naive_boot, [2.5, 97.5])

        cluster_boot = np.empty(args.n_bootstrap)
        case_groups = {case: merged[merged["Case"] == case][f"{metric}_diff"].to_numpy()
                       for case in patient_ids}
        for i in range(args.n_bootstrap):
            sampled_patients = rng.choice(patient_ids, size=len(patient_ids), replace=True)
            sampled_diffs = np.concatenate([case_groups[p] for p in sampled_patients])
            cluster_boot[i] = sampled_diffs.mean()
        cluster_ci = np.percentile(cluster_boot, [2.5, 97.5])

        print(f"\n{metric}: mean diff = {diff.mean():.4f}")
        print(f"  Naive (image-level) 95% CI:   [{naive_ci[0]:.4f}, {naive_ci[1]:.4f}]  (width: {naive_ci[1]-naive_ci[0]:.4f})")
        print(f"  Cluster-aware (patient) 95% CI: [{cluster_ci[0]:.4f}, {cluster_ci[1]:.4f}]  (width: {cluster_ci[1]-cluster_ci[0]:.4f})")
        widening = (cluster_ci[1] - cluster_ci[0]) / (naive_ci[1] - naive_ci[0])
        print(f"  Cluster CI is {widening:.2f}x the width of the naive CI")

    print("\n" + "=" * 70)
    print("PATIENT-LEVEL PAIRED WILCOXON TEST (the actual significance-test fix)")
    print("=" * 70)
    print("The cluster bootstrap above only corrected the confidence intervals.")
    print("The Wilcoxon significance test itself was still computed on 1875 image-level")
    print("pairs, which are not independent (811 patients contributed 2 correlated images).")
    print("This aggregates to one mean-per-patient observation per model, then runs the")
    print("paired test across the ~1064 independent patients, with Holm-Bonferroni")
    print("correction across the five metrics.\n")

    from scipy.stats import wilcoxon

    patient_level = merged.groupby("Case").agg({
        **{f"{m}_sam": "mean" for m in metrics},
        **{f"{m}_lsam": "mean" for m in metrics},
    }).reset_index()
    n_patients_used = len(patient_level)
    print(f"Patient-level observations: {n_patients_used}\n")

    raw_p_values = {}
    for metric in metrics:
        sam_vals = patient_level[f"{metric}_sam"].to_numpy()
        lsam_vals = patient_level[f"{metric}_lsam"].to_numpy()
        w_stat, p = wilcoxon(lsam_vals, sam_vals)
        raw_p_values[metric] = p
        mean_diff = (lsam_vals - sam_vals).mean()
        print(f"  {metric}: patient-level mean diff = {mean_diff:.4f}, W = {w_stat:.1f}, raw p = {p:.4e}")

    # Holm-Bonferroni correction across the 5 patient-level p-values
    sorted_metrics = sorted(raw_p_values, key=raw_p_values.get)
    n = len(raw_p_values)
    adjusted = {}
    prev = 0
    for i, m in enumerate(sorted_metrics):
        adj = min((n - i) * raw_p_values[m], 1.0)
        adj = max(adj, prev)
        adjusted[m] = adj
        prev = adj

    print("\nHolm-Bonferroni corrected patient-level p-values:")
    for m in metrics:
        sig = "significant" if adjusted[m] < 0.05 else "NOT significant"
        print(f"  {m}: raw p = {raw_p_values[m]:.4e}, Holm-adj p = {adjusted[m]:.4e}  ({sig} at alpha=0.05)")

    print("\nReport these patient-level, Holm-corrected p-values as the primary")
    print("significance test for BUS-BRA (n=1064 patients), not the original")
    print("image-level Wilcoxon (n=1875) -- the image-level test remains useful as a")
    print("descriptive/sensitivity check but should not be the inferential claim.")


if __name__ == "__main__":
    main()
