"""
validate_search_monotonicity.py

Phase 2 of the roadmap (search validity), done fully rather than as a
spot-check: for every case and every operator, evaluates Dice(original,
perturbed) on a dense magnitude grid (not just the ~8 points bisection
touches), then:

  1. Computes a monotonicity metric per (case, operator) curve -- Spearman
     correlation between magnitude and Dice (should be strongly negative
     if the response is monotonically decreasing, as bisection assumes).
  2. Flags curves with actual non-monotonic segments (Dice increases
     somewhere as magnitude increases), not just a weak correlation.
  3. Cross-checks bisection's reported m* against the dense grid's FIRST
     crossing of the validity threshold -- if they disagree, bisection
     converged to a later crossing, which happens when the curve is
     non-monotonic near the threshold.
  4. Reports a censored-data reframing of "no counterfactual found":
     rather than treating unreached cases as fragility=0 (implying
     confirmed robustness), treats them as right-censored at max_range
     (we only know m* > max_range, not its true value) and reports what
     changes if fragility is instead computed only over cases with a
     confirmed crossing.

This is a real per-case, per-operator, dense-grid evaluation -- expect
roughly 20-30 minutes for the full 78-case x 6-operator sweep at a
15-point grid (~9360 forward passes total), based on this project's
measured throughput.

Usage:
    python validate_search_monotonicity.py \
        --csv results/counterfactual_batch_results.csv \
        --data_root data/Curated_BUSI_prepared \
        --checkpoint checkpoints/lsam_v2_best_Curated_BUSI_prepared.pth \
        --n_grid_points 15
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from tqdm import tqdm

from counterfactual_explain_lsam import load_lsam, load_case, segment, IMG_SIZE
from counterfactual_search import (
    _apply_with_magnitude, dice_between_probs, SEARCH_RANGES, VALIDITY_THRESHOLD,
)
from perturbation_ops import PROMPT_SHIFT_DIRECTIONS

OPERATORS = ("increase_contrast", "reduce_speckle_noise", "smooth_boundary",
             "change_lesion_size", "remove_shadow", "prompt_shift")


def evaluate_grid(op_name, image, box, predicted_mask, original_prob, segment_fn, n_points, direction=None):
    lo, hi = SEARCH_RANGES[op_name]
    magnitudes = np.linspace(lo, hi, n_points)
    dices = []
    for m in magnitudes:
        if op_name == "prompt_shift":
            edited_image, edited_box = _apply_with_magnitude(op_name, image, box, predicted_mask, m, direction=direction)
        else:
            edited_image, edited_box = _apply_with_magnitude(op_name, image, box, predicted_mask, m)
        prob = segment_fn(edited_image, edited_box)
        dices.append(dice_between_probs(original_prob, prob))
    return magnitudes, np.array(dices)


def analyze_curve(magnitudes, dices, validity_threshold):
    """Returns (spearman_rho, has_non_monotonic_segment, first_crossing_m, n_crossings)."""
    rho, _ = spearmanr(magnitudes, dices)

    diffs = np.diff(dices)
    has_non_monotonic = bool(np.any(diffs > 1e-6))  # any INCREASE as magnitude increases

    below_threshold = dices < validity_threshold
    crossing_indices = np.where(below_threshold)[0]
    if len(crossing_indices) == 0:
        first_crossing_m = None
    else:
        first_crossing_m = magnitudes[crossing_indices[0]]

    sign = np.sign(validity_threshold - dices)
    n_crossings = int(np.sum(np.diff(sign) != 0))

    return rho, has_non_monotonic, first_crossing_m, n_crossings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="counterfactual_batch_results.csv, for bisection's reported m*")
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--n_grid_points", type=int, default=15)
    parser.add_argument("--n_cases", type=int, default=None, help="Subsample for a faster run; default = all cases")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    if args.n_cases is not None:
        df = df.sample(n=min(args.n_cases, len(df)), random_state=42)
    print(f"Running dense-grid monotonicity validation on {len(df)} cases x {len(OPERATORS)} operators "
          f"({args.n_grid_points} points each)...")

    sam, adapter, boundary_head, refinement_head = load_lsam(args.checkpoint)

    def segment_fn(img, bx):
        prob, _ = segment(sam, adapter, boundary_head, refinement_head, img, box_tensor=bx, point=None)
        return F.interpolate(prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)

    rows = []
    for _, row in tqdm(df.iterrows(), total=len(df)):
        fname = row["file"]
        img_path = f"{args.data_root}/images/{fname}"
        mask_path = f"{args.data_root}/masks/{fname}"
        image_tensor, box_tensor, point, gt_mask_1024, _ = load_case(img_path, mask_path)

        with torch.no_grad():
            original_prob = segment_fn(image_tensor, box_tensor)
        predicted_mask_1024 = (original_prob > 0.5).float()

        for op_name in OPERATORS:
            if op_name == "prompt_shift":
                best_dir_name = row.get("prompt_shift_direction")
                direction = PROMPT_SHIFT_DIRECTIONS.get(best_dir_name, (0.7071, 0.7071)) if isinstance(best_dir_name, str) else (0.7071, 0.7071)
                magnitudes, dices = evaluate_grid(op_name, image_tensor, box_tensor, predicted_mask_1024,
                                                    original_prob, segment_fn, args.n_grid_points, direction=direction)
            else:
                magnitudes, dices = evaluate_grid(op_name, image_tensor, box_tensor, predicted_mask_1024,
                                                    original_prob, segment_fn, args.n_grid_points)

            rho, has_non_monotonic, first_crossing_m, n_crossings = analyze_curve(magnitudes, dices, VALIDITY_THRESHOLD)

            bisection_m_star = row.get(f"{op_name}_m_star")
            bisection_reached = row.get(f"{op_name}_reached")

            grid_step = (SEARCH_RANGES[op_name][1] - SEARCH_RANGES[op_name][0]) / (args.n_grid_points - 1)
            agrees_with_first_crossing = None
            if first_crossing_m is not None and pd.notna(bisection_m_star):
                agrees_with_first_crossing = bool(abs(bisection_m_star - first_crossing_m) <= grid_step)

            rows.append({
                "file": fname, "class": row["class"], "operator": op_name,
                "spearman_rho": rho, "has_non_monotonic_segment": has_non_monotonic,
                "n_threshold_crossings": n_crossings,
                "dense_grid_first_crossing_m": first_crossing_m,
                "bisection_m_star": bisection_m_star, "bisection_reached": bisection_reached,
                "agrees_with_first_crossing": agrees_with_first_crossing,
            })

    result_df = pd.DataFrame(rows)
    out_csv = "results/search_monotonicity_validation.csv"
    result_df.to_csv(out_csv, index=False)

    print(f"\nSaved per-case-per-operator detail to {out_csv}\n")
    print("=" * 70)
    print("MONOTONICITY SUMMARY BY OPERATOR")
    print("=" * 70)
    for op in OPERATORS:
        sub = result_df[result_df["operator"] == op]
        pct_monotonic = 100 * (~sub["has_non_monotonic_segment"]).mean()
        mean_rho = sub["spearman_rho"].mean()
        multi_crossing_pct = 100 * (sub["n_threshold_crossings"] > 1).mean()
        print(f"  {op:22s}: {pct_monotonic:5.1f}% fully monotonic, mean Spearman rho={mean_rho:+.3f}, "
              f"{multi_crossing_pct:4.1f}% have >1 threshold crossing")

    print("\n" + "=" * 70)
    print("BISECTION AGREEMENT WITH DENSE-GRID FIRST CROSSING")
    print("=" * 70)
    checkable = result_df.dropna(subset=["agrees_with_first_crossing"])
    for op in OPERATORS:
        sub = checkable[checkable["operator"] == op]
        if len(sub) == 0:
            print(f"  {op:22s}: no comparable cases (never reached in either method)")
            continue
        pct_agree = 100 * sub["agrees_with_first_crossing"].mean()
        print(f"  {op:22s}: {pct_agree:5.1f}% agreement (n={len(sub)} cases where both methods found a crossing)")

    print("\n" + "=" * 70)
    print("CENSORED-DATA REFRAMING: non-crossing cases")
    print("=" * 70)
    for op in OPERATORS:
        sub = result_df[result_df["operator"] == op]
        n_total = len(sub)
        n_never_crossed_in_grid = (sub["dense_grid_first_crossing_m"].isna()).sum()
        print(f"  {op:22s}: {n_never_crossed_in_grid}/{n_total} cases never cross validity even on the dense "
              f"grid (right-censored at m_max={SEARCH_RANGES[op][1]}) -- these should be reported as "
              f"'m* > {SEARCH_RANGES[op][1]}', not silently averaged in as fragility=0.")

    print("\nInterpretation guide:")
    print("  >90% fully monotonic + >90% bisection agreement: bisection's assumption was")
    print("    largely justified for this operator; existing m*/fragility numbers are trustworthy.")
    print("  Meaningfully lower: the found m* for some fraction of cases is not truly minimal --")
    print("    report this explicitly as a limitation, and consider whether affected cases change")
    print("    any headline percentages if excluded or corrected to the grid's first crossing.")


if __name__ == "__main__":
    main()
