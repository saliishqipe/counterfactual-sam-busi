"""
compute_proximity_diversity.py

Fills in the two remaining metrics flagged as "not yet computed" in
Section IV-B:

1. Proximity: mean m*/m_max per operator, over cases where that operator
   found a valid counterfactual. Already fully available in the batch
   CSV -- no model re-run needed.

2. Diversity: for each case where >=2 operators found a valid
   counterfactual, applies each operator at its ALREADY-KNOWN minimal
   magnitude (from the CSV, no search needed) and computes pairwise
   (1 - Dice) between the resulting masks. High diversity = different
   operators push the prediction in genuinely different directions;
   low diversity = redundant explanations. Averaged over all cases with
   >=2 valid operators (reports what fraction of cases that covers).

Usage:
    python compute_proximity_diversity.py --csv results/counterfactual_batch_results.csv --data_root data/LSAM_train_dataset
"""
import argparse
import itertools

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from counterfactual_explain_lsam import load_lsam, load_case, segment, OPERATORS, IMG_SIZE
from counterfactual_search import _apply_with_magnitude, dice_between_probs


def compute_proximity(df):
    print("=" * 60)
    print("1. Proximity (mean m*/m_max, over cases where found)")
    print("=" * 60)
    for op in OPERATORS:
        reached = df[df[f"{op}_reached"] == True]
        if len(reached) == 0:
            print(f"  {op:22s}: never found -- no proximity defined")
            continue
        proximity = reached[f"{op}_m_star"] / reached[f"{op}_max_range"]
        print(f"  {op:22s}: {proximity.mean():.3f} +/- {proximity.std():.3f}  (n={len(reached)} cases)")


def compute_diversity(df, data_root, checkpoint_path):
    print("\n" + "=" * 60)
    print("2. Diversity (pairwise 1-Dice among found counterfactuals' masks)")
    print("=" * 60)

    # Which cases have >=2 operators that found a counterfactual?
    reached_cols = [f"{op}_reached" for op in OPERATORS]
    df["n_reached"] = df[reached_cols].sum(axis=1)
    multi_cases = df[df["n_reached"] >= 2]
    print(f"\n{len(multi_cases)}/{len(df)} cases ({100*len(multi_cases)/len(df):.1f}%) "
          f"had >=2 operators find a valid counterfactual -- diversity is only "
          f"defined for these.")

    if len(multi_cases) == 0:
        print("No cases with >=2 valid counterfactuals -- diversity undefined for this run.")
        return

    sam, adapter, boundary_head, refinement_head = load_lsam(checkpoint_path)

    def segment_fn(img, bx):
        prob, _ = segment(sam, adapter, boundary_head, refinement_head, img, box_tensor=bx, point=None)
        return F.interpolate(prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)

    case_diversities = []

    for _, row in multi_cases.iterrows():
        fname = row["file"]
        img_path = f"{data_root}/images/{fname}"
        mask_path = f"{data_root}/masks/{fname}"
        image_tensor, box_tensor, point, gt_mask_1024, _ = load_case(img_path, mask_path)

        original_prob = segment_fn(image_tensor, box_tensor)
        predicted_mask_1024 = (original_prob > 0.5).float()

        masks = {}
        for op in OPERATORS:
            if not row[f"{op}_reached"]:
                continue
            m_star = row[f"{op}_m_star"]
            edited_image, edited_box = _apply_with_magnitude(op, image_tensor, box_tensor, predicted_mask_1024, m_star)
            prob = segment_fn(edited_image, edited_box)
            masks[op] = (prob > 0.5).float()

        # pairwise 1-Dice among all found operators' resulting masks
        pairs = list(itertools.combinations(masks.keys(), 2))
        pair_dists = []
        for op_a, op_b in pairs:
            d = dice_between_probs(masks[op_a], masks[op_b])
            pair_dists.append(1 - d)

        case_diversity = np.mean(pair_dists)
        case_diversities.append(case_diversity)

    print(f"\nMean diversity across {len(case_diversities)} multi-counterfactual cases: "
          f"{np.mean(case_diversities):.3f} +/- {np.std(case_diversities):.3f}")
    print("(0 = redundant explanations, resulting masks nearly identical;")
    print(" 1 = maximally different, resulting masks share no overlap)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--checkpoint", default=None,
                         help="Path to trained checkpoint. Default: checkpoints/lsam_v2_best_{dataset_folder_name}.pth")
    args = parser.parse_args()

    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint
    else:
        import os
        dataset_tag = os.path.basename(os.path.normpath(args.data_root))
        checkpoint_path = f"checkpoints/lsam_v2_best_{dataset_tag}.pth"
        if not os.path.exists(checkpoint_path):
            checkpoint_path = "checkpoints/lsam_v2_best.pth"
    print("Using checkpoint:", checkpoint_path)

    df = pd.read_csv(args.csv)
    compute_proximity(df)
    compute_diversity(df, args.data_root, checkpoint_path)


if __name__ == "__main__":
    main()
