"""
compute_operator_specific_maps.py

Completes the last checklist item: PER-OPERATOR disagreement maps, as
distinct from Figure 11's pooled map (variance across all six operators
combined into one map). This computes, for each of the six perturbation
operators separately:

    D_op(x,y) = |p_op(x,y) - p_original(x,y)|

i.e. how much THIS operator's perturbation alone moved the prediction at
each pixel, using the exact same m_star/m_max magnitudes from
counterfactual_batch_results.csv as compute_disagreement_maps.py (same
methodology, just not pooled into a single variance map).

For each operator, tests:
  - Is mean D_op higher in error (FP/FN) than correct (TP/TN) regions?
    (paired Wilcoxon signed-rank test, n=78)
  - error-overlap@10%: does this operator's own disagreement map
    specifically flag error pixels, or is it diffuse?

This directly extends the case-level finding that lesion-region shrinkage
was the most diagnostic operator for predicting DSC (Section III-C,
rho=-0.672) by testing whether it is ALSO the operator whose disagreement
map best localizes errors spatially -- tying the case-level and
pixel-level evidence together.

Also builds a 6-panel comparison figure for the SAME representative poor
case used in Figure 11 (benign_id_212.png, DSC=0.699), so the six
operator-specific maps can be visually compared side by side.

Usage:
    python compute_operator_specific_maps.py --data_root data/Curated_BUSI_prepared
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
from scipy.stats import wilcoxon

from segment_anything import sam_model_registry
from lesion_adapter_v2 import LesionSpecializedAdapterV2, BoundaryHead, MaskRefinementHead
from preprocessing import preprocess_pipeline

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
SAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/sam_vit_b_01ec64.pth"
CURATED_BUSI_LSAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/lsam_v2_best_Curated_BUSI_prepared.pth"
OUT_DIR = f"{PROJECT_DIR}/results"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 1024

OPERATORS = ("increase_contrast", "reduce_speckle_noise", "smooth_boundary",
             "change_lesion_size", "remove_shadow", "prompt_shift")
OPERATOR_LABELS = {
    "increase_contrast": "Contrast", "reduce_speckle_noise": "Speckle reduction",
    "smooth_boundary": "Boundary smoothing", "change_lesion_size": "Lesion-region shrinkage",
    "remove_shadow": "Posterior inpainting", "prompt_shift": "Prompt displacement",
}

DIRECTION_ANGLES_DEG = {
    "right": 0, "down_right": 45, "down": 90, "down_left": 135,
    "left": 180, "up_left": 225, "up": 270, "up_right": 315,
}

REPRESENTATIVE_CASE = "benign_id_212.png"  # same case used in Figure 11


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


def perturbed_prob(op, m, sam, adapter, refinement_head, image_resized, box_scaled,
                    yhat_1024, original_h, original_w, cf_row):
    if op == "increase_contrast":
        x_pert = contrast_enhance(image_resized, m)
        return run_inference(sam, adapter, refinement_head, x_pert, box_scaled, original_h, original_w)
    if op == "reduce_speckle_noise":
        x_pert = speckle_reduce(image_resized, m)
        return run_inference(sam, adapter, refinement_head, x_pert, box_scaled, original_h, original_w)
    if op == "smooth_boundary":
        x_pert = boundary_smooth(image_resized, m, yhat_1024)
        return run_inference(sam, adapter, refinement_head, x_pert, box_scaled, original_h, original_w)
    if op == "change_lesion_size":
        x_pert = lesion_shrink(image_resized, m, yhat_1024)
        return run_inference(sam, adapter, refinement_head, x_pert, box_scaled, original_h, original_w)
    if op == "remove_shadow":
        x_pert = posterior_inpaint(image_resized, m, yhat_1024)
        return run_inference(sam, adapter, refinement_head, x_pert, box_scaled, original_h, original_w)
    if op == "prompt_shift":
        direction = cf_row["prompt_shift_direction"]
        theta = np.deg2rad(DIRECTION_ANGLES_DEG.get(direction, 0))
        box_shifted = box_scaled.copy()
        dx, dy = m * np.cos(theta), m * np.sin(theta)
        box_shifted[0] += dx; box_shifted[2] += dx
        box_shifted[1] += dy; box_shifted[3] += dy
        return run_inference(sam, adapter, refinement_head, image_resized, box_shifted, original_h, original_w)
    raise ValueError(op)


def overlap_at_k(D, error_mask, k_percent):
    n_top = max(1, int(D.size * k_percent / 100))
    flat_idx = np.argpartition(D.ravel(), -n_top)[-n_top:]
    top_mask = np.zeros(D.size, dtype=bool)
    top_mask[flat_idx] = True
    top_mask = top_mask.reshape(D.shape)
    return np.logical_and(top_mask, error_mask).sum() / n_top


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--cf_csv", default=None)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or CURATED_BUSI_LSAM_CHECKPOINT
    cf_csv = args.cf_csv or os.path.join(OUT_DIR, "counterfactual_batch_results.csv")
    cf_df = pd.read_csv(cf_csv).set_index("file")

    results_csv = os.path.join(OUT_DIR, "lsam_v2_test_all_results.csv")
    dsc_lookup = {}
    if os.path.exists(results_csv):
        dsc_lookup = dict(zip(pd.read_csv(results_csv)["file"], pd.read_csv(results_csv)["DSC"]))

    print("Device:", DEVICE)
    sam, adapter, boundary_head, refinement_head = load_lsam_v2(checkpoint_path)

    image_dir = os.path.join(args.data_root, "images")
    mask_dir = os.path.join(args.data_root, "masks")
    split_file = os.path.join(args.data_root, "test_split.txt")
    with open(split_file) as f:
        test_files = [line.strip() for line in f if line.strip()]

    rows = []
    representative_maps = {}

    for fname in tqdm(test_files, desc="Computing per-operator maps"):
        if fname not in cf_df.index:
            continue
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

        cf_row = cf_df.loc[fname]
        original_h, original_w = image.shape[:2]
        image_resized = preprocess_pipeline(image, target_size=IMG_SIZE)
        scale_x, scale_y = IMG_SIZE / original_w, IMG_SIZE / original_h
        box_scaled = box.copy()
        box_scaled[0] *= scale_x; box_scaled[2] *= scale_x
        box_scaled[1] *= scale_y; box_scaled[3] *= scale_y

        prob_orig = run_inference(sam, adapter, refinement_head, image_resized, box_scaled, original_h, original_w)
        pred_orig = (prob_orig > 0.5).astype(np.uint8)
        yhat_1024 = (cv2.resize(prob_orig, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)

        pred_b, gt_b = pred_orig > 0, gt > 0
        error_mask = (pred_b & ~gt_b) | (~pred_b & gt_b)
        correct_mask = (pred_b & gt_b) | (~pred_b & ~gt_b)

        for op in OPERATORS:
            m = get_magnitude(cf_row, op)
            prob_op = perturbed_prob(op, m, sam, adapter, refinement_head, image_resized, box_scaled,
                                      yhat_1024, original_h, original_w, cf_row)
            D = np.abs(prob_op - prob_orig)

            mean_D_error = float(D[error_mask].mean()) if error_mask.any() else np.nan
            mean_D_correct = float(D[correct_mask].mean()) if correct_mask.any() else np.nan
            overlap10 = overlap_at_k(D, error_mask, 10)

            rows.append({
                "file": fname, "operator": op, "DSC": dsc_lookup.get(fname, np.nan),
                "mean_D_error": mean_D_error, "mean_D_correct": mean_D_correct,
                "error_overlap_at_10pct": overlap10,
            })

            if fname == REPRESENTATIVE_CASE:
                representative_maps[op] = D

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "operator_specific_disagreement.csv")
    df.to_csv(out_csv, index=False)
    print("\nSaved:", out_csv)

    print("\n=== Per-operator: does disagreement localize to errors? (paired Wilcoxon, n=78) ===")
    summary_rows = []
    for op in OPERATORS:
        sub = df[df["operator"] == op].dropna(subset=["mean_D_error", "mean_D_correct"])
        if len(sub) < 3:
            continue
        stat, p = wilcoxon(sub["mean_D_error"], sub["mean_D_correct"])
        ratio = sub["mean_D_error"].mean() / sub["mean_D_correct"].mean() if sub["mean_D_correct"].mean() > 0 else np.nan
        overlap_mean = sub["error_overlap_at_10pct"].mean()
        print(f"  {OPERATOR_LABELS[op]:24s}: D_error={sub['mean_D_error'].mean():.5f}  "
              f"D_correct={sub['mean_D_correct'].mean():.5f}  ratio={ratio:.2f}x  "
              f"overlap@10%={overlap_mean:.4f}  p={p:.6f}")
        summary_rows.append({
            "operator": OPERATOR_LABELS[op], "mean_D_error": sub["mean_D_error"].mean(),
            "mean_D_correct": sub["mean_D_correct"].mean(), "ratio": ratio,
            "error_overlap_10pct": overlap_mean, "wilcoxon_p": p,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("ratio", ascending=False)
    print("\n=== Ranked by error-localization strength (error/correct disagreement ratio) ===")
    print(summary_df.to_string(index=False))
    summary_csv = os.path.join(OUT_DIR, "operator_specific_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print("\nSaved:", summary_csv)

    if len(representative_maps) == len(OPERATORS):
        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        for ax, op in zip(axes.ravel(), OPERATORS):
            im = ax.imshow(representative_maps[op], cmap="inferno")
            ax.set_title(OPERATOR_LABELS[op], pad=10)
            ax.axis("off")
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        out_fig = os.path.join(OUT_DIR, "fig_operator_specific_maps.png")
        plt.savefig(out_fig, dpi=180, bbox_inches="tight")
        print("\nSaved representative-case 6-panel figure:", out_fig)
    else:
        print(f"\nWARNING: representative case {REPRESENTATIVE_CASE} not found in test set "
              f"or not all operators computed for it -- 6-panel figure skipped.")


if __name__ == "__main__":
    main()
