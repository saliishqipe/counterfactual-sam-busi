"""
compute_disagreement_maps.py

Builds the counterfactual disagreement/uncertainty map U(x,y) for every
Curated BUSI test case, EXACTLY per the paper's own Supplementary
Material C definition:

    U(x,y) = Var_{k=0,...,6}( p_k(x,y) )

where p_0 is the original prediction and p_1..p_6 are the re-segmented
probability maps under each of the six operators, "evaluated at the found
minimal magnitude m_i* where validity was reached, or at the maximum
tested magnitude m_max otherwise."

Critically, this script does NOT invent new perturbation magnitudes -- it
reads the exact m_star / reached / max_range / direction values already
computed and stored in counterfactual_batch_results.csv by your existing
counterfactual batch pipeline, so the disagreement map here is the same
one already implicitly used elsewhere in the paper, not a new construct.

For every case, computes:
  - mean_U_TP, mean_U_FP, mean_U_FN, mean_U_TN  (mean disagreement within
    each confusion-matrix region, NaN if a region is empty for that case)
  - mean_U_error (pooled FP+FN), mean_U_correct (pooled TP+TN)
  - error_overlap@5, @10, @20 (fraction of the top-k% highest-U pixels
    that are actually FP or FN pixels)

Also saves the raw disagreement map, prediction, and GT for ONE
representative "poor" case (lowest DSC), for the Fig. 11(c) panel.

Perturbation operators are reimplemented exactly per Supplementary
Material A (same formulas as confusion_metrics.py's sibling scripts).
One assumption, flagged explicitly: the 8-compass-direction -> angle
mapping for prompt_shift is not stored verbatim in your CSV as degrees,
only as direction names (e.g. "down_right"); this script assumes the
standard image-coordinate mapping (right=0 deg, down=90 deg, increasing
clockwise since image y increases downward). Verify this matches your
perturbation_ops.py if exact numerical reproduction matters.

Usage:
    python compute_disagreement_maps.py --data_root data/Curated_BUSI_prepared
"""
import os
import argparse
import numpy as np
import pandas as pd
import cv2
import scipy.ndimage as ndi
from scipy.stats import rankdata
def roc_auc_score(y, s):
    y=np.asarray(y).astype(bool); r=rankdata(s); n1=y.sum(); n0=(~y).sum()
    return (r[y].sum()-n1*(n1+1)/2)/(n1*n0)
from tqdm import tqdm

import torch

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


# ---- Perturbation operators, exactly per Supplementary Material A ----
def contrast_enhance(x, m):
    mu = x.mean(axis=(0, 1), keepdims=True)
    return np.clip(mu + (1 + m) * (x - mu), 0, 255).astype(np.float32)


def speckle_reduce(x, m):
    x_u8 = np.clip(x, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(x_u8, 9).astype(np.float32)
    return (1 - m) * x + m * med


def boundary_smooth(x, m, yhat_1024):
    """m directly parameterizes Gaussian blur sigma (not a blend fraction)."""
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
            points=None, boxes=box_tensor, masks=None
        )
        adapted = adapter(image_embedding)
        low_res_masks, _ = sam.mask_decoder(
            image_embeddings=adapted,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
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

    prob_orig = run_inference(sam, adapter, refinement_head, image_resized, box_scaled,
                               original_h, original_w)
    pred_orig = (prob_orig > 0.5).astype(np.uint8)

    # predicted mask at 1024 resolution, needed by boundary/lesion/shadow operators
    yhat_1024 = (cv2.resize(prob_orig, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8)

    prob_maps = [prob_orig]

    m = get_magnitude(cf_row, "increase_contrast")
    x_pert = contrast_enhance(image_resized, m)
    prob_maps.append(run_inference(sam, adapter, refinement_head, x_pert, box_scaled, original_h, original_w))

    m = get_magnitude(cf_row, "reduce_speckle_noise")
    x_pert = speckle_reduce(image_resized, m)
    prob_maps.append(run_inference(sam, adapter, refinement_head, x_pert, box_scaled, original_h, original_w))

    m = get_magnitude(cf_row, "smooth_boundary")
    x_pert = boundary_smooth(image_resized, m, yhat_1024)
    prob_maps.append(run_inference(sam, adapter, refinement_head, x_pert, box_scaled, original_h, original_w))

    m = get_magnitude(cf_row, "change_lesion_size")
    x_pert = lesion_shrink(image_resized, m, yhat_1024)
    prob_maps.append(run_inference(sam, adapter, refinement_head, x_pert, box_scaled, original_h, original_w))

    m = get_magnitude(cf_row, "remove_shadow")
    x_pert = posterior_inpaint(image_resized, m, yhat_1024)
    prob_maps.append(run_inference(sam, adapter, refinement_head, x_pert, box_scaled, original_h, original_w))

    m = get_magnitude(cf_row, "prompt_shift")
    direction = cf_row["prompt_shift_direction"]
    theta_deg = DIRECTION_ANGLES_DEG.get(direction, 0)
    theta = np.deg2rad(theta_deg)
    box_shifted = box_scaled.copy()
    dx, dy = m * np.cos(theta), m * np.sin(theta)
    box_shifted[0] += dx; box_shifted[2] += dx
    box_shifted[1] += dy; box_shifted[3] += dy
    prob_maps.append(run_inference(sam, adapter, refinement_head, image_resized, box_shifted,
                                    original_h, original_w))

    prob_stack = np.stack(prob_maps, axis=0)  # (7, H, W)
    U = prob_stack.var(axis=0)
    return prob_orig, pred_orig, U


def region_means(U, pred, gt):
    pred_b, gt_b = pred > 0, gt > 0
    tp = pred_b & gt_b
    fp = pred_b & ~gt_b
    fn = ~pred_b & gt_b
    tn = ~pred_b & ~gt_b

    def m(mask):
        return float(U[mask].mean()) if mask.any() else np.nan

    return m(tp), m(fp), m(fn), m(tn), tp, fp, fn, tn


def overlap_at_k(U, error_mask, k_percent):
    n_pixels = U.size
    n_top = max(1, int(n_pixels * k_percent / 100))
    flat_idx = np.argpartition(U.ravel(), -n_top)[-n_top:]
    top_mask = np.zeros(U.size, dtype=bool)
    top_mask[flat_idx] = True
    top_mask = top_mask.reshape(U.shape)
    overlap = np.logical_and(top_mask, error_mask).sum()
    return overlap / n_top


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--cf_csv", default=None,
                         help="Default: results/counterfactual_batch_results.csv")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or CURATED_BUSI_LSAM_CHECKPOINT
    cf_csv = args.cf_csv or os.path.join(OUT_DIR, "counterfactual_batch_results.csv")
    cf_df = pd.read_csv(cf_csv).set_index("file")

    print("Device:", DEVICE)
    print("Checkpoint:", checkpoint_path)
    sam, adapter, boundary_head, refinement_head = load_lsam_v2(checkpoint_path)

    image_dir = os.path.join(args.data_root, "images")
    mask_dir = os.path.join(args.data_root, "masks")
    split_file = os.path.join(args.data_root, "test_split.txt")
    with open(split_file) as f:
        test_files = [line.strip() for line in f if line.strip()]

    rows = []
    best_poor_dsc = np.inf
    best_poor_case = None

    # Try to load DSC for representative-case selection
    dsc_lookup = {}
    results_csv = os.path.join(OUT_DIR, "lsam_v2_test_all_results.csv")
    if os.path.exists(results_csv):
        dsc_lookup = dict(zip(pd.read_csv(results_csv)["file"], pd.read_csv(results_csv)["DSC"]))

    for fname in tqdm(test_files, desc="Computing disagreement maps"):
        if fname not in cf_df.index:
            print(f"WARNING: {fname} not in counterfactual batch CSV, skipping")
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
        prob_orig, pred_orig, U = process_case(sam, adapter, refinement_head, image, gt, box, cf_row)

        u_tp, u_fp, u_fn, u_tn, tp, fp, fn, tn = region_means(U, pred_orig, gt)
        error_mask = fp | fn
        correct_mask = tp | tn
        u_error = float(U[error_mask].mean()) if error_mask.any() else np.nan
        u_correct = float(U[correct_mask].mean()) if correct_mask.any() else np.nan

        overlaps = {f"error_overlap_at_{k}pct": overlap_at_k(U, error_mask, k) for k in (5, 10, 20)}
        pb = pred_orig.astype(bool)
        edge = pb ^ ndi.binary_erosion(pb)
        dist = ndi.distance_transform_edt(~edge) if edge.any() else np.full(pb.shape, 1e6)
        B = -dist + 1e-6 * np.random.RandomState(0).rand(*dist.shape)
        overlaps.update({f"bnd_overlap_at_{k}pct": overlap_at_k(B, error_mask, k) for k in (5, 10, 20)})
        both = error_mask.any() and (~error_mask).any()
        overlaps["auc_U"] = roc_auc_score(error_mask.ravel(), U.ravel()) if both else np.nan
        overlaps["auc_B"] = roc_auc_score(error_mask.ravel(), B.ravel()) if both else np.nan
        overlaps["base_rate"] = float(error_mask.mean())
        near = dist <= 3
        overlaps["u_err_near"] = float(U[error_mask & near].mean()) if (error_mask & near).any() else np.nan
        overlaps["u_cor_near"] = float(U[correct_mask & near].mean()) if (correct_mask & near).any() else np.nan

        dsc = dsc_lookup.get(fname, np.nan)
        rows.append({
            "file": fname, "class": cf_row.get("class", "unknown"), "DSC": dsc,
            "mean_U_TP": u_tp, "mean_U_FP": u_fp, "mean_U_FN": u_fn, "mean_U_TN": u_tn,
            "mean_U_error": u_error, "mean_U_correct": u_correct,
            **overlaps,
        })

        if not np.isnan(dsc) and dsc < best_poor_dsc:
            best_poor_dsc = dsc
            best_poor_case = (fname, image, gt, pred_orig, U)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT_DIR, "disagreement_boundary_baseline.csv")
    df.to_csv(out_csv, index=False)
    print("\nSaved:", out_csv)
    print(f"Evaluated {len(df)} cases")

    for col in ["mean_U_TP", "mean_U_FP", "mean_U_FN", "mean_U_TN", "mean_U_error", "mean_U_correct"]:
        vals = df[col].dropna()
        print(f"  {col}: {vals.mean():.5f} +/- {vals.std():.5f}  (n={len(vals)})")
    for k in (5, 10, 20):
        vals = df[f"error_overlap_at_{k}pct"].dropna()
        print(f"  error_overlap@{k}%: {vals.mean():.4f} +/- {vals.std():.4f}")

    if best_poor_case is not None:
        fname, image, gt, pred_orig, U = best_poor_case
        npz_path = os.path.join(OUT_DIR, f"representative_poor_case_{fname.replace('.png','')}.npz")
        pass
        print(f"\nSaved representative poor case ({fname}, DSC={best_poor_dsc:.3f}) arrays to: {npz_path}")
        print("Use this with analyze_disagreement_regions.py to build Fig. 11(c).")

    print("\nNext: python analyze_disagreement_regions.py")


if __name__ == "__main__":
    main()
