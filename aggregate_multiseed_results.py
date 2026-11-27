"""
aggregate_multiseed_results.py

Phase 11: evaluates whether Table III's segmentation improvement is
robust to training randomness, or specific to one lucky checkpoint.

Runs evaluate_lsam_v2.py's per-case evaluation logic against each of N
seed-specific checkpoints on the SAME fixed Curated BUSI test set, then
reports both:
  1. Per-seed summary (mean+/-SD across the 78 test cases, as in Table III)
  2. Cross-seed summary (mean+/-SD of each seed's mean, i.e. how much do
     the five training runs disagree with each other) -- this is the
     number that actually answers "was this luck?", distinct from the
     already-reported per-case variance within a single run.

Does not retrain anything itself -- assumes N checkpoints already exist
(one per seed, produced by train_lsam_v2_from_scratch.py --seed X).

Usage:
    python aggregate_multiseed_results.py \
        --data_root data/Curated_BUSI_prepared \
        --checkpoint_pattern "checkpoints/lsam_v2_best_Curated_BUSI_prepared_seed{seed}.pth" \
        --seeds 42 123 456 789 2024
"""
import argparse
import subprocess
import sys

import numpy as np
import pandas as pd


def evaluate_one_checkpoint(seed, checkpoint_path, data_root):
    """Calls evaluate_lsam_v2.py as a subprocess for this checkpoint, then
    copies its output CSV to a seed-specific filename before the next seed
    overwrites the default output path."""
    print(f"\n{'='*70}\nEvaluating seed={seed}: {checkpoint_path}\n{'='*70}")
    result = subprocess.run(
        ["python", "evaluate_lsam_v2.py", "--data_root", data_root, "--checkpoint", checkpoint_path],
        capture_output=True, text=True
    )
    print(result.stdout[-2000:])
    if result.returncode != 0:
        print(f"ERROR evaluating seed {seed}:", result.stderr[-2000:], file=sys.stderr)
        return None

    seed_csv = f"results/lsam_v2_test_all_results_seed{seed}.csv"
    subprocess.run(["cp", "results/lsam_v2_test_all_results.csv", seed_csv])
    return seed_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--checkpoint_pattern", required=True,
                         help="Checkpoint path template with {seed} placeholder")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--skip_eval", action="store_true",
                         help="Skip re-running evaluation; assume results/lsam_v2_test_all_results_seed{N}.csv already exist")
    args = parser.parse_args()

    metrics = ["DSC", "IoU", "HD", "HD95", "ASD"]
    per_seed_means = {m: [] for m in metrics}
    per_case_dfs = {}

    for seed in args.seeds:
        seed_csv = f"results/lsam_v2_test_all_results_seed{seed}.csv"
        if not args.skip_eval:
            checkpoint_path = args.checkpoint_pattern.format(seed=seed)
            result_csv = evaluate_one_checkpoint(seed, checkpoint_path, args.data_root)
            if result_csv is None:
                print(f"Skipping seed {seed} due to evaluation error.")
                continue
        try:
            df = pd.read_csv(seed_csv)
        except FileNotFoundError:
            print(f"WARNING: {seed_csv} not found, skipping seed {seed}. "
                  f"Did you run without --skip_eval first, or is the filename different?")
            continue

        if "IoU" not in df.columns:
            df["IoU"] = df["DSC"] / (2 - df["DSC"])

        per_case_dfs[seed] = df
        for m in metrics:
            per_seed_means[m].append(df[m].mean())

    n_seeds_used = len(per_case_dfs)
    print(f"\n\n{'='*70}")
    print(f"MULTI-SEED SUMMARY ({n_seeds_used}/{len(args.seeds)} seeds successfully evaluated)")
    print(f"{'='*70}\n")

    print(f"{'Metric':8s} {'Per-seed means (one per training run)':45s}")
    for m in metrics:
        vals = per_seed_means[m]
        vals_str = ", ".join(f"{v:.4f}" for v in vals)
        print(f"{m:8s} {vals_str}")

    print(f"\n{'Metric':8s} {'Cross-seed mean':>16s} {'Cross-seed SD':>16s} {'Coeff. of Variation':>20s}")
    for m in metrics:
        vals = np.array(per_seed_means[m])
        mean = vals.mean()
        sd = vals.std(ddof=1) if len(vals) > 1 else 0.0
        cv = 100 * sd / abs(mean) if mean != 0 else float("nan")
        print(f"{m:8s} {mean:16.4f} {sd:16.4f} {cv:19.2f}%")

    print("\nInterpretation guide:")
    print("  Cross-seed SD much smaller than the per-case SD already reported in Table III")
    print("    (e.g. DSC per-case SD=0.055) means training randomness contributes far less")
    print("    variance than case-to-case variance -- the reported improvement is not an")
    print("    artifact of one lucky training run.")
    print("  Cross-seed SD comparable to or larger than the per-case SD would mean the")
    print("    single-run result in Table III should not be treated as representative of")
    print("    the architecture -- report the cross-seed mean+/-SD instead.")

    summary_df = pd.DataFrame({
        "seed": list(per_case_dfs.keys()),
        **{m: per_seed_means[m] for m in metrics}
    })
    summary_df.to_csv("results/multiseed_summary.csv", index=False)
    print(f"\nSaved per-seed summary to results/multiseed_summary.csv")


if __name__ == "__main__":
    main()
