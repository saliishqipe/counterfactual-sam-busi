"""
analyze_busbra_malignancy_clustered.py

Extends the patient-clustering fix already applied to BUS-BRA's
segmentation significance test (analyze_busbra_clustered.py) to the
malignancy-association Fisher's exact test (Table VIII/IX), which is
still computed at the image level (n=1875) despite 811/1064 patients
contributing two correlated images (left/right breast).

Two patient-level approaches, both reported:
  1. One-image-per-patient: randomly keep only one image per patient
     (repeated with many resamples for stability), then run the
     image-level Fisher's exact test on each reduced, fully-independent
     sample -- reports the distribution of odds ratios/p-values across
     resamples rather than a single point estimate.
  2. Patient-level permutation test: a nonparametric test that shuffles
     malignancy labels across patients (not images) under the null, then
     compares the observed odds ratio to the null distribution -- this
     properly respects patient-level exchangeability.

Usage:
    python analyze_busbra_malignancy_clustered.py \
        --batch_csv results/counterfactual_batch_busbra.csv \
        --metadata_csv BUS_BRA/BUSBRA/bus_data.csv
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_csv", required=True)
    parser.add_argument("--metadata_csv", required=True)
    parser.add_argument("--n_resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rng = np.random.default_rng(seed=args.seed)

    df = pd.read_csv(args.batch_csv)
    meta = pd.read_csv(args.metadata_csv)

    meta["suffix"] = meta["ID"].str.replace("bus_", "", regex=False)
    df["suffix"] = df["file"].str.replace(".png", "", regex=False).str.split("_", n=1).str[1]
    df = pd.merge(df, meta[["suffix", "Case"]], on="suffix", how="left")

    df = df[df["most_fragile_operator"].isin(["change_lesion_size", "prompt_shift"])].copy()
    n_missing = df["Case"].isna().sum()
    if n_missing:
        print(f"WARNING: {n_missing} cases could not be matched to a patient Case ID, dropping")
        df = df.dropna(subset=["Case"])

    n_patients = df["Case"].nunique()
    print(f"Cases in 2-operator subset: {len(df)}, unique patients: {n_patients}")

    print("\n" + "=" * 70)
    print("IMAGE-LEVEL (as currently reported in Table VIII/IX)")
    print("=" * 70)
    contingency_img = pd.crosstab(df["class"], df["most_fragile_operator"])
    print(contingency_img)
    or_img, p_img = fisher_exact(contingency_img)
    print(f"Odds ratio = {or_img:.4f}, p = {p_img:.4e}")

    print("\n" + "=" * 70)
    print(f"APPROACH 1: One-image-per-patient resampling ({args.n_resamples} resamples)")
    print("=" * 70)
    print("Randomly keeps one image per patient each time (removing within-patient")
    print("correlation entirely), reports the distribution of results across resamples.\n")

    # Group ONCE up front (the slow part previously was re-grouping inside the
    # loop via groupby().apply() on every one of 2000 iterations). Each patient
    # has 1 or 2 images (confirmed earlier: cluster sizes {2: 811, 1: 253}), so
    # we pad each patient's row-positions to a fixed width and do the random
    # per-resample selection with pure numpy indexing -- no pandas grouping
    # inside the loop at all.
    df_reset = df.reset_index(drop=True)
    patient_groups = df_reset.groupby("Case").indices  # computed once
    patient_ids = np.array(list(patient_groups.keys()))
    group_arrays = [patient_groups[p] for p in patient_ids]
    lengths = np.array([len(g) for g in group_arrays])
    max_len = lengths.max()
    padded = np.full((len(group_arrays), max_len), -1, dtype=int)
    for i, g in enumerate(group_arrays):
        padded[i, :len(g)] = g

    class_arr = df_reset["class"].to_numpy()
    op_arr = df_reset["most_fragile_operator"].to_numpy()

    ors, ps = [], []
    for _ in range(args.n_resamples):
        rand_offsets = rng.integers(0, lengths)
        selected_positions = padded[np.arange(len(patient_ids)), rand_offsets]
        sampled_class = class_arr[selected_positions]
        sampled_op = op_arr[selected_positions]
        contingency = pd.crosstab(pd.Series(sampled_class), pd.Series(sampled_op))
        if contingency.shape == (2, 2) and (contingency.to_numpy() > 0).all():
            or_val, p_val = fisher_exact(contingency)
            ors.append(or_val)
            ps.append(p_val)

    ors = np.array(ors)
    ps = np.array(ps)
    print(f"Valid resamples: {len(ors)}/{args.n_resamples}")
    print(f"Odds ratio: median={np.median(ors):.4f}, 95% range=[{np.percentile(ors, 2.5):.4f}, {np.percentile(ors, 97.5):.4f}]")
    print(f"p-value:    median={np.median(ps):.4e}, max={np.max(ps):.4e}")
    print(f"Fraction of resamples significant at alpha=0.05: {100*np.mean(ps < 0.05):.1f}%")

    print("\n" + "=" * 70)
    print("APPROACH 2: Patient-level permutation test")
    print("=" * 70)
    print("Shuffles malignancy labels across PATIENTS (not images) under the null,")
    print("comparing the observed odds ratio to the permutation-null distribution.\n")

    patient_class_series = df_reset.drop_duplicates("Case").set_index("Case")["class"]
    patient_class_arr = patient_class_series.loc[patient_ids].to_numpy()  # aligned to patient_ids order
    # map each row of df_reset to its patient's index position (0..n_patients-1)
    patient_id_to_pos = {p: i for i, p in enumerate(patient_ids)}
    row_patient_pos = df_reset["Case"].map(patient_id_to_pos).to_numpy()

    observed_or = or_img

    perm_ors = np.empty(args.n_resamples)
    for i in range(args.n_resamples):
        perm_order = rng.permutation(len(patient_class_arr))
        shuffled_patient_class = patient_class_arr[perm_order]
        shuffled_row_class = shuffled_patient_class[row_patient_pos]  # broadcast back to row level
        contingency = pd.crosstab(pd.Series(shuffled_row_class), pd.Series(op_arr))
        if contingency.shape == (2, 2) and (contingency.to_numpy() > 0).all():
            perm_ors[i], _ = fisher_exact(contingency)
        else:
            perm_ors[i] = 1.0  # null odds ratio under degenerate table

    # two-sided permutation p-value: how extreme is the observed OR (in log-space,
    # since OR is not symmetric around 1) relative to the permutation null
    log_observed = np.log(observed_or)
    log_perm = np.log(perm_ors[perm_ors > 0])
    perm_p = np.mean(np.abs(log_perm) >= np.abs(log_observed))
    print(f"Observed odds ratio: {observed_or:.4f}")
    print(f"Permutation-null OR distribution: median={np.median(perm_ors):.4f}, "
          f"95% range=[{np.percentile(perm_ors, 2.5):.4f}, {np.percentile(perm_ors, 97.5):.4f}]")
    print(f"Patient-level permutation p-value: {perm_p:.4e}")

    print("\nInterpretation guide:")
    print("  If both patient-aware approaches keep p well below 0.05 and the odds ratio")
    print("  distribution stays consistently below 1 (same direction as the image-level")
    print("  result), the malignancy association is confirmed robust to patient clustering.")


if __name__ == "__main__":
    main()
