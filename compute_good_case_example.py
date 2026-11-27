"""
compute_good_case_example.py

Closes the "show uncertainty for representative GOOD predictions" gap --
Figure 11c and Figure 12 currently only show the representative POOR case
(benign_id_212.png). This computes the exact same disagreement-map
visualization for a representative GOOD case, so the contrast between
low-uncertainty/correct and high-uncertainty/error cases is visible
side by side rather than asserted from summary statistics alone.

Case selection: the good case with DSC closest to the median DSC among
"good" cases (Table X's Sensitivity/Specificity-based classification) --
deliberately NOT the single best-DSC case, since a near-perfect outlier
would be a less representative, less convincing comparison than a
solidly-good but typical case.

Produces the same 3-panel visualization as Figure 11c (image+contours,
FP/FN map, disagreement map) using the pooled 6-operator disagreement map,
for direct visual pairing with the existing poor-case panel.

Usage:
    python compute_good_case_example.py --data_root data/Curated_BUSI_prepared
"""
import os
import argparse
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from segment_anything import sam_model_registry
from lesion_adapter_v2 import LesionSpecializedAdapterV2, BoundaryHead, MaskRefinementHead
from preprocessing import preprocess_pipeline

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
SAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/sam_vit_b_01ec64.pth"
CURATED_BUSI_LSAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/lsam_v2_best_Curated_BUSI_prepared.pth"
OUT_DIR = f"{PROJECT_DIR}/results"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 1024

DIRECTION_ANGLES_DEG = {
    "right": 0, "down_right": 45, "down": 90, "down_left": 135,
    "left": 180, "up_left": 225, "up": 270, "up_right": 315,
}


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


def contrast_enhance(x, m):
    mu = x.mean(axis=(0, 1), keepdims=True)
    return np.clip(mu + (1 + m) * (x - mu), 0, 255).astype(np.float32)


def speckle_reduce(x, m):
    x_u8 = np.clip(x, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(x_u8, 9).astype(np.float32)
    return (1 - m) * x + m * med


def boundary_smooth(x, m, yhat_1024):
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(yhat_1024, kernel, iterations=6)
    eroded = cv2.erode(yhat_1024, kernel, iterations=6)
    band = ((dilated > 0) & (eroded == 0)).astype(np.float32)[..., None]
    sigma = max(m, 0.01)
    ksize = int(2 * round(3 * sigma) + 1)
    blurred = cv2.GaussianBlur(x, (ksize, ksize), sigmaX=sigma)
    return x * (1 - band) + blurred * band


def lesion_shrink(x, m, yhat_1024):
    ys, xs = np.where(yhat_1024 > 0)
    if len(xs) == 0:
        return x.copy()
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x2 - x1, y2 - y1
    pad_x, pad_y = int(w * 0.2), int(h * 0.2)
    rx1, ry1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    rx2, ry2 = min(x.shape[1] - 1, x2 + pad_x), min(x.shape[0] - 1, y2 + pad_y)
    if rx2 <= rx1 or ry2 <= ry1:
        return x.copy()
    region = x[ry1:ry2, rx1:rx2]
    scale = max(1 - m, 0.05)
    new_w, new_h = max(1, int(region.shape[1] * scale)), max(1, int(region.shape[0] * scale))
    shrunk = cv2.resize(region, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    out = x.copy()
    canvas = cv2.resize(shrunk, (region.shape[1], region.shape[0]), interpolation=cv2.INTER_NEAREST)
    out[ry1:ry2, rx1:rx2] = canvas
    return out


def posterior_inpaint(x, m, yhat_1024):
    ys, xs = np.where(yhat_1024 > 0)
    if len(xs) == 0:
        return x.copy()
    x1, x2, y1, y2 = xs.min(), xs.max(), ys.min(), ys.max()
    h = y2 - y1
    sy1, sy2 = y2, min(x.shape[0], y2 + h)
    if sy2 <= sy1:
        return x.copy()
    mask = np.zeros(x.shape[:2], dtype=np.uint8)
    mask[sy1:sy2, x1:x2] = 255
    x_u8 = np.clip(x, 0, 255).astype(np.uint8)
    inpainted = cv2.inpaint(x_u8, mask, 3, cv2.INPAINT_TELEA).astype(np.float32)
    blend_mask = (mask > 0).astype(np.float32)[..., None]
    return (1 - m * blend_mask) * x + m * blend_mask * inpainted


def run_inference(sam, adapter, refinement_head, image_np, box_scaled, original_h, original_w):
    image_tensor = torch.tensor(image_np).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)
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
    return cv2.resize(prob, (original_w, original_h), interpolation=cv2.INTER_LINEAR)


def get_magnitude(row, op):
    reached = bool(row[f"{op}_reached"])
    return row[f"{op}_m_star"] if reached and not pd.isna(row[f"{op}_m_star"]) else row[f"{op}_max_range"]


def process_case(sam, adapter, refinement_head, image, gt, box, cf_row):
    original_h, original_w = image.shape[:2]
    image_resized = preprocess_pipeline(image, target_size=IMG_SIZE)
    scale_x, scale_y = IMG_SIZE / original_w, IMG_SIZE / original_h
    box_scaled = box.copy()
    box_scaled[0] *= scale_x; box_scaled[2] *= scale_x
    box_scaled[1] *= scale_y; box_scaled[3] *= scale_y

    prob_orig = run_inference(sam, adapter, refinement_head, image_resized, box_scaled, original_h, original_w)
    pred_orig = (prob_orig > 0.5).astype(np.uint8)
    yhat_1024 = (cv2.resize(prob_orig, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)

    prob_maps = [prob_orig]
    m = get_magnitude(cf_row, "increase_contrast")
    prob_maps.append(run_inference(sam, adapter, refinement_head, contrast_enhance(image_resized, m),
                                    box_scaled, original_h, original_w))
    m = get_magnitude(cf_row, "reduce_speckle_noise")
    prob_maps.append(run_inference(sam, adapter, refinement_head, speckle_reduce(image_resized, m),
                                    box_scaled, original_h, original_w))
    m = get_magnitude(cf_row, "smooth_boundary")
    prob_maps.append(run_inference(sam, adapter, refinement_head, boundary_smooth(image_resized, m, yhat_1024),
                                    box_scaled, original_h, original_w))
    m = get_magnitude(cf_row, "change_lesion_size")
    prob_maps.append(run_inference(sam, adapter, refinement_head, lesion_shrink(image_resized, m, yhat_1024),
                                    box_scaled, original_h, original_w))
    m = get_magnitude(cf_row, "remove_shadow")
    prob_maps.append(run_inference(sam, adapter, refinement_head, posterior_inpaint(image_resized, m, yhat_1024),
                                    box_scaled, original_h, original_w))
    m = get_magnitude(cf_row, "prompt_shift")
    direction = cf_row["prompt_shift_direction"]
    theta = np.deg2rad(DIRECTION_ANGLES_DEG.get(direction, 0))
    box_shifted = box_scaled.copy()
    dx, dy = m * np.cos(theta), m * np.sin(theta)
    box_shifted[0] += dx; box_shifted[2] += dx
    box_shifted[1] += dy; box_shifted[3] += dy
    prob_maps.append(run_inference(sam, adapter, refinement_head, image_resized, box_shifted, original_h, original_w))

    U = np.stack(prob_maps, axis=0).var(axis=0)
    return prob_orig, pred_orig, U


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--good_poor_csv", default=None,
                         help="Default: results/good_poor_frozen_threshold_classification.csv")
    parser.add_argument("--cf_csv", default=None)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or CURATED_BUSI_LSAM_CHECKPOINT
    cf_csv = args.cf_csv or os.path.join(OUT_DIR, "counterfactual_batch_results.csv")
    cf_df = pd.read_csv(cf_csv).set_index("file")

    gp_csv = args.good_poor_csv or os.path.join(OUT_DIR, "good_poor_frozen_threshold_classification.csv")
    gp_df = pd.read_csv(gp_csv)

    good_df = gp_df[gp_df["group"] == "good"].dropna(subset=["DSC"])
    if len(good_df) == 0:
        raise RuntimeError("No 'good' cases found in the classification CSV.")
    median_dsc = good_df["DSC"].median()
    good_df = good_df.copy()
    good_df["dist_to_median"] = (good_df["DSC"] - median_dsc).abs()
    chosen = good_df.sort_values("dist_to_median").iloc[0]
    fname = chosen["file"]
    dsc = chosen["DSC"]
    print(f"Selected representative GOOD case: {fname} (DSC={dsc:.3f}, "
          f"median good-group DSC={median_dsc:.3f})")

    print("Device:", DEVICE)
    sam, adapter, boundary_head, refinement_head = load_lsam_v2(checkpoint_path)

    image_dir = os.path.join(args.data_root, "images")
    mask_dir = os.path.join(args.data_root, "masks")

    img_path = os.path.join(image_dir, fname)
    mask_path = os.path.join(mask_dir, fname)
    image = cv2.imread(img_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gt = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    gt = (gt > 0).astype(np.uint8)
    box = get_box(gt)
    cf_row = cf_df.loc[fname]

    prob_orig, pred_orig, U = process_case(sam, adapter, refinement_head, image, gt, box, cf_row)

    npz_path = os.path.join(OUT_DIR, f"representative_good_case_{fname.replace('.png','')}.npz")
    np.savez(npz_path, image=image, gt=gt, pred=pred_orig, U=U, dsc=dsc)
    print("Saved:", npz_path)

    # ---- Matching 3-panel figure (same style as Figure 11c) ----
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    axes[0].imshow(image)
    axes[0].contour(gt, colors="#2f7d31", linewidths=1.8)
    axes[0].contour(pred_orig, colors="#b71d1c", linewidths=1.8, linestyles="dashed")
    axes[0].set_title(f"Representative GOOD case\n(DSC={dsc:.3f}); GT=green, pred=red", pad=12)
    axes[0].axis("off")

    fp = (pred_orig > 0) & (gt == 0)
    fn = (pred_orig == 0) & (gt > 0)
    error_rgb = np.zeros((*gt.shape, 3), dtype=np.uint8)
    error_rgb[fp] = [183, 29, 28]
    error_rgb[fn] = [255, 191, 104]
    axes[1].imshow(image, alpha=0.5)
    axes[1].imshow(error_rgb, alpha=0.8)
    axes[1].set_title("FP (red) / FN (tan)", pad=12)
    axes[1].axis("off")

    im = axes[2].imshow(U, cmap="inferno")
    axes[2].set_title("Disagreement map U(x,y)", pad=12)
    axes[2].axis("off")
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    out_fig = os.path.join(OUT_DIR, "fig_representative_good_case.png")
    plt.savefig(out_fig, dpi=180, bbox_inches="tight")
    print("Saved:", out_fig)
    print(f"\nMean disagreement in this good case: {U.mean():.5f} "
          f"(compare to poor-case example's overall pattern in Figure 11c)")


if __name__ == "__main__":
    main()
