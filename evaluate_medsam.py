"""
evaluate_sam_baseline_busi.py

Evaluates VANILLA SAM (no adapter, no refinement, no boundary head --
just the frozen pretrained model with a box prompt) on the exact same
BUSI test_split.txt used by evaluate_lsam_v2.py, with the SAME
preprocessing pipeline. This is required for a fair, paired comparison --
an older SAM baseline evaluated on phantom data with no preprocessing
would not be comparable to the LSAM v2 numbers.

In addition to the overlap/distance metrics (DSC, HD, HD95, ASD), this
script also computes pixel-level confusion-matrix metrics per case
(Precision, Recall/Sensitivity, Specificity, FP_ratio, FN_ratio -- see
confusion_metrics.py for exact definitions).

Produces sam_baseline_test_all_results.csv in the same format as
lsam_v2_test_all_results.csv (same "file" column values, same metric
columns), so the two can be merged and compared case-by-case.

Note: since vanilla SAM here is frozen (no training, deterministic given
a fixed box prompt), a single evaluation run is sufficient -- unlike
LSAM v2, which may be evaluated across multiple training seeds.

Usage:
    python evaluate_sam_baseline_busi.py --data_root data/LSAM_train_dataset
"""
import os
import csv
import argparse
import numpy as np
import cv2
from tqdm import tqdm

import torch
from segment_anything import sam_model_registry
from monai.metrics import DiceMetric, HausdorffDistanceMetric, SurfaceDistanceMetric

from preprocessing import preprocess_pipeline
from confusion_metrics import compute_confusion_metrics


PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
SAM_CHECKPOINT = "/home/shqipe/Desktop/sam_phantom_project/checkpoints/medsam/medsam_vit_b.pth"
OUT_DIR = f"{PROJECT_DIR}/results"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 1024

FIELDNAMES = [
    "file", "DSC", "HD", "HD95", "ASD",
    "TP", "FP", "FN", "TN",
    "Precision", "Recall", "Specificity", "FPR_pixelwise", "FP_ratio", "FN_ratio",
]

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

    return (
        dice_metric(pred_t, gt_t).item(),
        hd_metric(pred_t, gt_t).item(),
        hd95_metric(pred_t, gt_t).item(),
        asd_metric(pred_t, gt_t).item(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    args = parser.parse_args()

    print("Device:", DEVICE)
    print("Evaluating VANILLA SAM (frozen, no adapter) on BUSI test split")

    sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT)
    sam.to(DEVICE)
    sam.eval()

    image_dir = os.path.join(args.data_root, "images")
    mask_dir = os.path.join(args.data_root, "masks")
    split_file = os.path.join(args.data_root, "test_split.txt")
    with open(split_file) as f:
        test_files = [line.strip() for line in f if line.strip()]

    pred_dir = os.path.join(OUT_DIR, "MedSAM_predictions_test")
    os.makedirs(pred_dir, exist_ok=True)
    rows = []

    for fname in tqdm(test_files):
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
        # SAME preprocessing as LSAM v2, for a fair comparison
        image_resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_CUBIC).astype(np.float32); image_resized = (image_resized - image_resized.min()) / max(image_resized.max() - image_resized.min(), 1e-8)

        scale_x = IMG_SIZE / original_w
        scale_y = IMG_SIZE / original_h
        box_scaled = box.copy()
        box_scaled[0] *= scale_x; box_scaled[2] *= scale_x
        box_scaled[1] *= scale_y; box_scaled[3] *= scale_y

        image_tensor = torch.tensor(image_resized).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)
        box_tensor = torch.tensor(box_scaled).unsqueeze(0).float().to(DEVICE)

        with torch.no_grad():
            image_prep = (lambda _x: _x)(image_tensor)
            image_embedding = sam.image_encoder(image_prep)  # NO adapter -- raw SAM features
            sparse_embeddings, dense_embeddings = sam.prompt_encoder(
                points=None, boxes=box_tensor, masks=None
            )
            low_res_masks, _ = sam.mask_decoder(
                image_embeddings=image_embedding,   # unmodified, stock SAM decoder too
                image_pe=sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
            )
            pred_prob = torch.sigmoid(low_res_masks)
            pred_prob_np = pred_prob.squeeze().cpu().numpy()
            pred_prob_resized = cv2.resize(pred_prob_np, (original_w, original_h), interpolation=cv2.INTER_LINEAR)
            pred_original = (pred_prob_resized > 0.5).astype(np.uint8)

        dsc, hd, hd95, asd = compute_metrics(pred_original, gt)
        if not np.isfinite([dsc, hd, hd95, asd]).all():
            print(f"WARNING: non-finite metric for {fname}, excluding")
            continue

        cm = compute_confusion_metrics(pred_original, gt)

        cv2.imwrite(os.path.join(pred_dir, fname), pred_original * 255)
        rows.append({
            "file": fname, "DSC": dsc, "HD": hd, "HD95": hd95, "ASD": asd,
            **cm,
        })

    out_csv = os.path.join(OUT_DIR, "medsam_test_all_results.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    df_summary = {m: np.array([r[m] for r in rows]) for m in SUMMARY_METRICS}
    print(f"\nEvaluated {len(rows)} cases")
    for metric in SUMMARY_METRICS:
        vals = df_summary[metric]
        print(f"{metric}: {vals.mean():.4f} +/- {vals.std():.4f}")
    print("Saved:", out_csv)
    print("\nNext: python compare_sam_vs_lsam_paired.py")


if __name__ == "__main__":
    main()
