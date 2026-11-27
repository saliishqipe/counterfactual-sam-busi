"""
analyze_counterfactual_batch.py

Two things the raw batch summary didn't give you:

1. A proper statistical test (Fisher's exact test -- more appropriate
   than chi-square here given how lopsided/small some cells are) for
   whether the benign vs. malignant dominant-operator split is real,
   not just a descriptive percentage difference.

2. A search-range calibration check: for the 4 operators that almost
   never dominated (contrast, speckle, boundary, shadow), verifies
   whether pushing PAST their configured max range would eventually
   flip the prediction on a sample of cases. If it would, the near-zero
   fragility is a range-calibration artifact, not evidence the model
   ignores that factor -- an important distinction before claiming
   "the model is robust to X" in the paper.

Usage:
    python analyze_counterfactual_batch.py --csv results/counterfactual_batch_results.csv
"""
import argparse
import pandas as pd
from scipy.stats import fisher_exact, chi2_contingency

import torch
import torch.nn.functional as F

from counterfactual_explain_lsam import load_lsam, load_case, segment, IMG_SIZE
from counterfactual_search import dice_between_probs, _apply_with_magnitude


def significance_test(df):
    print("=" * 60)
    print("1. Statistical test: benign vs malignant dominant operator")
    print("=" * 60)

    # Collapse to the 2 operators that ever actually dominate --
    # the other 4 had zero occurrences, so a full 6x2 table is mostly
    # empty cells and not meaningful to test.
    sub = df[df["most_fragile_operator"].isin(["prompt_shift", "change_lesion_size"])]
    table = pd.crosstab(sub["class"], sub["most_fragile_operator"])
    print("\nContingency table:")
    print(table)

    odds_ratio, p_fisher = fisher_exact(table)
    chi2, p_chi2, dof, expected = chi2_contingency(table)

    print(f"\nFisher's exact test: odds ratio = {odds_ratio:.3f}, p = {p_fisher:.6f}")
    print(f"Chi-square test:     chi2 = {chi2:.3f}, p = {p_chi2:.6f}")
    print("\n(Fisher's exact is the more defensible test to cite given cell sizes;")
    print("chi-square is reported alongside since it's more commonly expected by")
    print("reviewers -- both should agree in direction and significance here.)")


def range_calibration_check(n_check=5):
    print("\n" + "=" * 60)
    print("2. Search-range calibration check (contrast, speckle, boundary, shadow)")
    print("=" * 60)
    print(f"Testing whether pushing 3x past each operator's configured max range")
    print(f"would flip the prediction, on {n_check} sample cases. If YES for most")
    print(f"cases, the near-zero fragility reported for that operator is a range-")
    print(f"calibration artifact, not evidence the model ignores that factor.\n")

    from counterfactual_search import SEARCH_RANGES
    import os

    PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
    data_root = f"{PROJECT_DIR}/data/LSAM_train_dataset"
    with open(os.path.join(data_root, "test_split.txt")) as f:
        test_files = [line.strip() for line in f if line.strip()][:n_check]

    sam, adapter, boundary_head, refinement_head = load_lsam()

    def segment_fn(img, bx):
        prob, _ = segment(sam, adapter, boundary_head, refinement_head, img, box_tensor=bx, point=None)
        return F.interpolate(prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)

    ops_to_check = ["increase_contrast", "reduce_speckle_noise", "smooth_boundary", "remove_shadow"]
    results = {op: 0 for op in ops_to_check}

    for fname in test_files:
        img_path = os.path.join(data_root, "images", fname)
        mask_path = os.path.join(data_root, "masks", fname)
        image_tensor, box_tensor, point, gt_mask_1024, image_np = load_case(img_path, mask_path)
        original_prob = segment_fn(image_tensor, box_tensor)
        predicted_mask_1024 = (original_prob > 0.5).float()

        for op_name in ops_to_check:
            _, hi = SEARCH_RANGES[op_name]
            extreme_m = hi * 3.0  # 3x past the configured max
            edited_image, edited_box = _apply_with_magnitude(
                op_name, image_tensor, box_tensor, predicted_mask_1024, extreme_m
            )
            new_prob = segment_fn(edited_image, edited_box)
            dice = dice_between_probs(original_prob, new_prob)
            flipped = dice < 0.9
            if flipped:
                results[op_name] += 1
            print(f"  {fname} / {op_name}: extreme magnitude {extreme_m:.2f}, "
                  f"Dice={dice:.3f}, {'FLIPPED' if flipped else 'still robust'}")

    print("\nSummary (out of {} cases tested at 3x max range):".format(n_check))
    for op, n in results.items():
        verdict = "RANGE TOO SMALL -- widen it" if n > 0 else "genuinely robust, not a range artifact"
        print(f"  {op:22s}: {n}/{n_check} flipped -> {verdict}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--skip_range_check", action="store_true",
                         help="Skip part 2 (requires reloading the model, slower)")
    parser.add_argument("--n_range_check_cases", type=int, default=5)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    significance_test(df)

    if not args.skip_range_check:
        range_calibration_check(n_check=args.n_range_check_cases)


if __name__ == "__main__":
    main()
