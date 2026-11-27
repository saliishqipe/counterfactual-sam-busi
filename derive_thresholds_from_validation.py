"""
derive_thresholds_from_validation.py

Fixes the methodological issue with using Otsu thresholds derived from
the same 78 test cases they're later applied to (data leakage between
threshold-derivation and evaluation, even though it's unsupervised).

Correct procedure, if a validation split is available:
  1. Run inference + confusion-matrix metrics on the 38-case VALIDATION
     split (never seen during threshold derivation before now).
  2. Derive Sensitivity/Specificity Otsu thresholds from THAT set.
  3. FREEZE those thresholds.
  4. Apply them to the 78-case TEST set (no re-fitting).
  5. Report how many test cases are classified good/poor under the frozen
     thresholds, and re-run the fragility comparisons from
     validate_explanation_framework.py using this classification instead.

Definition used: a prediction is classified as poor when Sensitivity is
below the validation-derived Sensitivity threshold OR Specificity is
below the validation-derived Specificity threshold.

If no validation split file is found, this script does NOT fabricate one.
It prints a clear message and exits, telling you to keep the existing
test-set-Otsu results but relabel them explicitly as "exploratory, post
hoc stratification" rather than a validated reliability rule -- per the
instruction not to overstate what a same-set threshold can support.

Usage:
    python derive_thresholds_from_validation.py --data_root data/Curated_BUSI_prepared
"""
import os
import argparse
import numpy as np
import pandas as pd
import cv2
from glob import glob
from tqdm import tqdm

import torch
from segment_anything import sam_model_registry
from lesion_adapter_v2 import LesionSpecializedAdapterV2, BoundaryHead, MaskRefinementHead
from preprocessing import preprocess_pipeline
from confusion_metrics import compute_confusion_metrics
from skimage.filters import threshold_otsu
from scipy.stats import mannwhitneyu, fisher_exact

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
SAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/sam_vit_b_01ec64.pth"
CURATED_BUSI_LSAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/lsam_v2_best_Curated_BUSI_prepared.pth"
OUT_DIR = f"{PROJECT_DIR}/results"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 1024

OPERATORS = ("increase_contrast", "reduce_speckle_noise", "smooth_boundary",
             "change_lesion_size", "remove_shadow", "prompt_shift")


def get_box(mask, pad=5):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2 = min(mask.shape[1] - 1, x2 + pad)
    y2 = min(mask.shape[0] - 1, y2 + pad)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def load_lsam_v2(checkpoint_path):
    sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT)
    sam.to(DEVICE); sam.eval()
    adapter = LesionSpecializedAdapterV2().to(DEVICE)
    boundary_head = BoundaryHead().to(DEVICE)
    refinement_head = MaskRefinementHead().to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    sam.mask_decoder.load_state_dict(checkpoint["sam_mask_decoder"])
    adapter.load_state_dict(checkpoint["adapter"])
    boundary_head.load_state_dict(checkpoint["boundary_head"])
    refinement_head.load_state_dict(checkpoint["refinement_head"])
    adapter.eval(); boundary_head.eval(); refinement_head.eval()
    return sam, adapter, boundary_head, refinement_head


def evaluate_split(sam, adapter, refinement_head, image_dir, mask_dir, file_list):
    rows = []
    for fname in tqdm(file_list, desc="Evaluating"):
        img_path = os.path.join(image_dir, fname)
        mask_path = os.path.join(mask_dir, fname)
        if not (os.path.exists(img_path) and os.path.exists(mask_path)):
            continue
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gt = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt = (gt > 0).astype(np.uint8)
        if gt.sum() == 0:
            continue
        box = get_box(gt)
        if box is None:
            continue
        original_h, original_w = image.shape[:2]
        image_resized = preprocess_pipeline(image, target_size=IMG_SIZE)
        scale_x, scale_y = IMG_SIZE / original_w, IMG_SIZE / original_h
        box_scaled = box.copy()
        box_scaled[0] *= scale_x; box_scaled[2] *= scale_x
        box_scaled[1] *= scale_y; box_scaled[3] *= scale_y
        image_tensor = torch.tensor(image_resized).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)
        box_tensor = torch.tensor(box_scaled).unsqueeze(0).float().to(DEVICE)
        with torch.no_grad():
            image_prep = sam.preprocess(image_tensor)
            image_embedding = sam.image_encoder(image_prep)
            sparse_embeddings, dense_embeddings = sam.prompt_encoder(
                points=None, boxes=box_tensor, masks=None)
            adapted = adapter(image_embedding)
            low_res_masks, _ = sam.mask_decoder(
                image_embeddings=adapted, image_pe=sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings, dense_prompt_embeddings=dense_embeddings,
                multimask_output=False)
            low_res_masks = refinement_head(low_res_masks)
            prob = torch.sigmoid(low_res_masks).squeeze().cpu().numpy()
        prob_resized = cv2.resize(prob, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
        pred = (prob_resized > 0.5).astype(np.uint8)
        cm = compute_confusion_metrics(pred, gt)
        rows.append({"file": fname, **cm})
    return pd.DataFrame(rows)


def otsu_or_fallback(values):
    values = np.asarray(values)
    if len(np.unique(values)) < 2:
        return float(np.median(values))
    return float(threshold_otsu(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--val_split_file", default=None,
                         help="Default: <data_root>/val_split.txt")
    parser.add_argument("--results_csv", default=None,
                         help="Test-set results, default: results/lsam_v2_test_all_results.csv")
    parser.add_argument("--cf_csv", default=None,
                         help="Default: results/counterfactual_batch_results.csv")
    args = parser.parse_args()

    val_split_file = args.val_split_file or os.path.join(args.data_root, "val_split.txt")

    if not os.path.exists(val_split_file):
        print(f"No validation split file found at: {val_split_file}")
        print("Checked common alternate names too:")
        for alt in ["val_split.txt", "validation_split.txt", "valid_split.txt"]:
            p = os.path.join(args.data_root, alt)
            print(f"  {p}: {'FOUND' if os.path.exists(p) else 'not found'}")
        print()
        print("=" * 70)
        print("CANNOT derive frozen validation-set thresholds -- no per-case")
        print("validation results available.")
        print()
        print("Keep the existing test-set-Otsu good/poor classification, but")
        print("relabel it explicitly in the manuscript as:")
        print('  "exploratory, post hoc stratification"')
        print("rather than a validated reliability rule. Do not describe the")
        print("Otsu thresholds as clinically validated.")
        print("=" * 70)
        return

    print(f"Found validation split: {val_split_file}")
    with open(val_split_file) as f:
        val_files = [line.strip() for line in f if line.strip()]
    print(f"{len(val_files)} validation cases")

    checkpoint_path = CURATED_BUSI_LSAM_CHECKPOINT
    print("Device:", DEVICE, "| Checkpoint:", checkpoint_path)
    sam, adapter, boundary_head, refinement_head = load_lsam_v2(checkpoint_path)

    image_dir = os.path.join(args.data_root, "images")
    mask_dir = os.path.join(args.data_root, "masks")
    val_df = evaluate_split(sam, adapter, refinement_head, image_dir, mask_dir, val_files)

    val_csv = os.path.join(OUT_DIR, "lsam_v2_validation_all_results.csv")
    val_df.to_csv(val_csv, index=False)
    print(f"Saved validation-set per-case results: {val_csv} (n={len(val_df)})")

    # ---- Derive FROZEN thresholds from validation set only ----
    sens_thresh = otsu_or_fallback(val_df["Recall"])
    spec_thresh = otsu_or_fallback(val_df["Specificity"])
    print(f"\nFrozen thresholds (derived from n={len(val_df)} validation cases):")
    print(f"  Sensitivity threshold: {sens_thresh:.4f}")
    print(f"  Specificity threshold: {spec_thresh:.4f}")

    # ---- Apply to the 78-case TEST set (no re-fitting) ----
    results_csv = args.results_csv or os.path.join(OUT_DIR, "lsam_v2_test_all_results.csv")
    test_df = pd.read_csv(results_csv)
    test_df["group"] = np.where(
        (test_df["Recall"] < sens_thresh) | (test_df["Specificity"] < spec_thresh), "poor", "good"
    )
    n_poor, n_good = (test_df.group == "poor").sum(), (test_df.group == "good").sum()
    print(f"\nApplied to n={len(test_df)} test cases: {n_poor} poor / {n_good} good "
          f"({100*n_poor/len(test_df):.1f}% flagged poor)")

    # ---- Re-run fragility comparisons with frozen-threshold classification ----
    cf_csv = args.cf_csv or os.path.join(OUT_DIR, "counterfactual_batch_results.csv")
    cf_df = pd.read_csv(cf_csv)
    merged = test_df.merge(cf_df, on="file", how="inner", suffixes=("", "_cf"))

    frag_cols = [f"{op}_fragility" for op in OPERATORS]
    merged["mean_fragility"] = merged[frag_cols].mean(axis=1)
    merged["max_fragility"] = merged[frag_cols].max(axis=1)

    poor_mask, good_mask = merged.group == "poor", merged.group == "good"
    print("\n=== Fragility comparison under FROZEN (validation-derived) thresholds ===")
    for col, label in [("mean_fragility", "mean_fragility"), ("max_fragility", "max_fragility")]:
        poor_v, good_v = merged.loc[poor_mask, col].dropna(), merged.loc[good_mask, col].dropna()
        if len(poor_v) > 1 and len(good_v) > 1:
            stat, p = mannwhitneyu(poor_v, good_v, alternative="two-sided")
            print(f"  {label}: poor={poor_v.mean():.4f}+/-{poor_v.std():.4f}  "
                  f"good={good_v.mean():.4f}+/-{good_v.std():.4f}   U={stat:.1f}, p={p:.5f}")
        else:
            print(f"  {label}: not enough cases in one group (poor n={len(poor_v)}, good n={len(good_v)})")

    out_csv = os.path.join(OUT_DIR, "good_poor_frozen_threshold_classification.csv")
    merged.to_csv(out_csv, index=False)
    print("\nSaved:", out_csv)
    print(f"\nManuscript definition to use: 'A prediction was classified as poor when "
          f"sensitivity was below the validation-derived threshold ({sens_thresh:.3f}) or "
          f"specificity was below the validation-derived threshold ({spec_thresh:.3f}).'")


if __name__ == "__main__":
    main()
