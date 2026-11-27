"""
evaluate_lsam_v3.py

Evaluates the v2 architecture (4-block adapter + mask refinement +
boundary head) on the real, fixed test split and reports:

  1. Per-case mean +/- SD across the test set -- the primary, correct
     result. This is what should be reported and cited in the paper.
  2. A bootstrap 95% confidence interval for each metric, computed by
     resampling the per-case results with replacement. This quantifies
     sampling uncertainty around the mean -- it is NOT 10 independent
     experiments, and is not labeled as "runs" anywhere in this script's
     output, on purpose. A genuine repeated-runs result would require
     retraining the model with different random seeds (or k-fold
     cross-validation) and evaluating each trained model on the same
     held-out test set -- a materially bigger undertaking than resampling,
     and not what this script does.

In addition to the overlap/distance metrics (DSC, HD, HD95, ASD), this
script also computes pixel-level confusion-matrix metrics per case
(Precision, Recall/Sensitivity, Specificity, FP_ratio, FN_ratio -- see
confusion_metrics.py for exact definitions).

For a real paired comparison against another model (e.g. SAM), use
compare_sam_vs_lsam_paired.py, which runs a paired Wilcoxon/t-test across
matched per-case results -- that is the statistically valid way to
compare two models here, not by comparing bootstrap CIs to each other.

Usage:
    python evaluate_lsam_v2.py \
        --data_root /path/to/LSAM_train_dataset \
        --n_bootstrap 2000
"""
import os
import csv
import argparse
import numpy as np
import pandas as pd
import cv2
from glob import glob
from tqdm import tqdm

import torch

from segment_anything import sam_model_registry
from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric

from lesion_adapter_v2 import LesionSpecializedAdapterV2, BoundaryHead, MaskRefinementHead
from preprocessing import preprocess_pipeline
from confusion_metrics import compute_confusion_metrics


PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
SAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/sam_vit_b_01ec64.pth"
DEFAULT_LSAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/lsam_v2_best.pth"
OUT_DIR = f"{PROJECT_DIR}/results"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 1024

# Columns written to the per-case CSV and reported in the summary.
FIELDNAMES = [
    "file", "DSC", "HD", "HD95", "ASD",
    "TP", "FP", "FN", "TN",
    "Precision", "Recall", "Specificity", "FPR_pixelwise", "FP_ratio", "FN_ratio",
]

# Metrics printed as mean +/- SD in the "report this" summary block.
# (TP/FP/FN/TN raw counts are saved to the CSV but not summarized as
# mean +/- SD since they aren't comparable across cases of different
# lesion size.)
SUMMARY_METRICS = ["DSC", "HD", "HD95", "ASD", "Precision", "Recall", "Specificity", "FP_ratio", "FN_ratio"]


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


def compute_metrics(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)

    pred_t = torch.tensor(pred).unsqueeze(0).unsqueeze(0).float().to(DEVICE)
    gt_t = torch.tensor(gt).unsqueeze(0).unsqueeze(0).float().to(DEVICE)

    dice_metric = DiceMetric(include_background=False, reduction="mean")
    hd_metric = HausdorffDistanceMetric(include_background=False, percentile=None)
    hd95_metric = HausdorffDistanceMetric(include_background=False, percentile=95)
    asd_metric = SurfaceDistanceMetric(include_background=False, symmetric=True, reduction="mean")

    dice = dice_metric(pred_t, gt_t).item()
    hd = hd_metric(pred_t, gt_t).item()
    hd95 = hd95_metric(pred_t, gt_t).item()
    asd = asd_metric(pred_t, gt_t).item()
    return dice, hd, hd95, asd


def load_lsam_v2(checkpoint_path):
    sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT)
    sam.to(DEVICE)
    sam.eval()

    adapter = LesionSpecializedAdapterV2().to(DEVICE)
    boundary_head = BoundaryHead().to(DEVICE)
    refinement_head = MaskRefinementHead().to(DEVICE)

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    sam.mask_decoder.load_state_dict(checkpoint["sam_mask_decoder"])
    adapter.load_state_dict(checkpoint["adapter"])
    boundary_head.load_state_dict(checkpoint["boundary_head"])
    refinement_head.load_state_dict(checkpoint["refinement_head"])

    adapter.eval()
    boundary_head.eval()
    refinement_head.eval()
    return sam, adapter, boundary_head, refinement_head


def evaluate_test_set(sam, adapter, boundary_head, refinement_head, data_root, pred_dir):
    image_dir = os.path.join(data_root, "images")
    mask_dir = os.path.join(data_root, "masks")
    split_file = os.path.join(data_root, "test_split.txt")

    if os.path.exists(split_file):
        with open(split_file) as f:
            test_files = [line.strip() for line in f if line.strip()]
    else:
        print(f"WARNING: {split_file} not found -- evaluating on ALL images in {image_dir}, "
              f"which likely includes train/val cases too. Run prepare_busi_dataset.py first.")
        test_files = sorted(os.path.basename(p) for p in glob(os.path.join(image_dir, "*.png")))

    os.makedirs(pred_dir, exist_ok=True)
    rows = []

    for fname in tqdm(test_files):
        img_path = os.path.join(image_dir, fname)
        mask_path = os.path.join(mask_dir, fname)
        if not (os.path.exists(img_path) and os.path.exists(mask_path)):
            print(f"WARNING: missing file for {fname}, skipping")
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

        # Block 1: real preprocessing (matches training)
        image_resized = preprocess_pipeline(image, target_size=IMG_SIZE)

        scale_x = IMG_SIZE / original_w
        scale_y = IMG_SIZE / original_h
        box_scaled = box.copy()
        box_scaled[0] *= scale_x; box_scaled[2] *= scale_x
        box_scaled[1] *= scale_y; box_scaled[3] *= scale_y

        image_tensor = torch.tensor(image_resized).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)
        box_tensor = torch.tensor(box_scaled).unsqueeze(0).float().to(DEVICE)

        with torch.no_grad():
            image_prep = sam.preprocess(image_tensor)
            image_embedding = sam.image_encoder(image_prep)
            sparse_embeddings, dense_embeddings = sam.prompt_encoder(
                points=None, boxes=box_tensor, masks=None
            )
            adapted_embedding = adapter(image_embedding)
            low_res_masks, _ = sam.mask_decoder(
                image_embeddings=adapted_embedding,
                image_pe=sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
            low_res_masks = refinement_head(low_res_masks)

            # upsample the continuous probability map BEFORE thresholding
            # (fixes the boundary-metric inflation bug flagged earlier --
            # do NOT threshold at 256x256 then nearest-upsample)
            pred_prob = torch.sigmoid(low_res_masks)
            pred_prob_np = pred_prob.squeeze().cpu().numpy()
            pred_prob_resized = cv2.resize(pred_prob_np, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
            pred_original = (pred_prob_resized > 0.5).astype(np.uint8)

        dsc, hd, hd95, asd = compute_metrics(pred_original, gt)

        if not np.isfinite([dsc, hd, hd95, asd]).all():
            print(f"WARNING: non-finite metric for {fname} (likely empty prediction), excluding from aggregate")
            continue

        cm = compute_confusion_metrics(pred_original, gt)

        cv2.imwrite(os.path.join(pred_dir, fname), pred_original * 255)
        rows.append({
            "file": fname, "DSC": dsc, "HD": hd, "HD95": hd95, "ASD": asd,
            **cm,
        })

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True, help="Folder containing images/, masks/, test_split.txt")
    parser.add_argument("--n_bootstrap", type=int, default=2000,
                         help="Number of bootstrap resamples for the 95%% CI (2000 is a reasonable default "
                              "for a stable percentile CI; this is NOT a count of independent experiments).")
    parser.add_argument("--checkpoint", default=None,
                         help="Path to the trained checkpoint. Default: checkpoints/lsam_v2_best_{dataset_folder_name}.pth, "
                              "matching train_lsam_v2_from_scratch.py's naming convention.")
    args = parser.parse_args()

    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint
    else:
        dataset_tag = os.path.basename(os.path.normpath(args.data_root))
        checkpoint_path = f"{PROJECT_DIR}/checkpoints/lsam_v2_best_{dataset_tag}.pth"
        if not os.path.exists(checkpoint_path):
            # fall back to the old undecorated name for backward compatibility
            checkpoint_path = DEFAULT_LSAM_CHECKPOINT

    print("Device:", DEVICE)
    print("Using LSAM v2 checkpoint:", checkpoint_path)

    sam, adapter, boundary_head, refinement_head = load_lsam_v2(checkpoint_path)

    pred_dir = os.path.join(OUT_DIR, "LSAM_v2_predictions_test")
    rows = evaluate_test_set(sam, adapter, boundary_head, refinement_head, args.data_root, pred_dir)

    all_results_csv = os.path.join(OUT_DIR, "lsam_v2_test_all_results.csv")
    with open(all_results_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    df = pd.DataFrame(rows)
    print(f"\nEvaluated {len(df)} test cases (single, fixed test set)")
    print("\n=== PRIMARY RESULT: per-case mean +/- SD -- report this in the paper ===")
    for metric in SUMMARY_METRICS:
        print(f"  {metric}: {df[metric].mean():.4f} +/- {df[metric].std():.4f}")

    # ---- bootstrap 95% CI (sampling-uncertainty estimate, NOT independent runs) ----
    print(f"\n=== SECONDARY: bootstrap 95% CI ({args.n_bootstrap} resamples of the same "
          f"{len(df)} cases -- a sampling-uncertainty estimate, not independent experiments) ===")
    rng = np.random.default_rng(seed=42)
    boot_means = {metric: [] for metric in SUMMARY_METRICS}
    for _ in range(args.n_bootstrap):
        sample = df.sample(n=len(df), replace=True, random_state=rng.integers(0, 1_000_000))
        for metric in boot_means:
            boot_means[metric].append(sample[metric].mean())

    ci_rows = []
    for metric, values in boot_means.items():
        values = np.array(values)
        lo, hi = np.percentile(values, [2.5, 97.5])
        print(f"  {metric}: mean={values.mean():.4f}, 95% CI [{lo:.4f}, {hi:.4f}]")
        ci_rows.append({"metric": metric, "bootstrap_mean": values.mean(), "ci_lower_2.5%": lo, "ci_upper_97.5%": hi})

    ci_csv = os.path.join(OUT_DIR, "lsam_v2_bootstrap_ci.csv")
    pd.DataFrame(ci_rows).to_csv(ci_csv, index=False)

    print("\nSaved:", all_results_csv)
    print("Saved:", ci_csv)
    print("\nFor a paired comparison against another model (e.g. SAM), use")
    print("compare_sam_vs_lsam_paired.py -- a paired Wilcoxon/t-test on matched")
    print("per-case results, not a comparison of these bootstrap CIs to each other.")


if __name__ == "__main__":
    main()
