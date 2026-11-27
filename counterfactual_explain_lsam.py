"""
counterfactual_explain_lsam.py  (v2 -- full diagram match)

Stage 6 (Counterfactual Explanation Module), now wired to the FULL
diagram architecture:

    Block 1: real preprocessing (preprocessing.py)
    Block 2: prompt encoding -- box OR point
    Block 3: frozen SAM ViT-B backbone
    Block 4: LesionSpecializedAdapterV2, 4 stages (lesion_adapter_v2.py)
    Block 5: mask decoder (fine-tuned) + boundary head (parallel)
    Block 6: this file -- 6 perturbation ops, re-segmentation, diff/impact
             analysis, Grad-CAM, sensitivity scores, uncertainty map, report

>>> REQUIRES lsam_v2_best.pth (produced by train_lsam_v2_from_scratch.py). <<<
This is a NEW model trained from scratch with the full 4-block adapter and
real preprocessing -- not a modification of lsam_full_best.pth. Run
train_lsam_v2_from_scratch.py first, then point LSAM_CHECKPOINT below at
its output (default path already matches).

Usage:
    python counterfactual_explain_lsam.py \
        --image /path/to/case.png --mask /path/to/case_mask.png \
        [--point x y]  # optional, defaults to GT-derived box prompt \
        --out_dir cf_reports/
"""
import os
import argparse

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

from segment_anything import sam_model_registry

from preprocessing import preprocess_pipeline
from lesion_adapter_v2 import LesionSpecializedAdapterV2, BoundaryHead, MaskRefinementHead


# =========================
# PATHS (match train_lsam_full.py / evaluate_lsam.py conventions)
# =========================
PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
SAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/sam_vit_b_01ec64.pth"
DEFAULT_LSAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/lsam_v2_best.pth"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 1024
MASK_SIZE = 256


# =========================
# Load model -- now the 4-block adapter
# =========================
def load_lsam(checkpoint_path=None):
    if checkpoint_path is None:
        checkpoint_path = DEFAULT_LSAM_CHECKPOINT
    sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT)
    sam.to(DEVICE)
    sam.eval()

    adapter = LesionSpecializedAdapterV2().to(DEVICE)
    boundary_head = BoundaryHead().to(DEVICE)
    refinement_head = MaskRefinementHead().to(DEVICE)

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    sam.mask_decoder.load_state_dict(checkpoint["sam_mask_decoder"])
    adapter.load_state_dict(checkpoint["adapter"])  # must be the v2, 4-block state dict
    boundary_head.load_state_dict(checkpoint["boundary_head"])
    refinement_head.load_state_dict(checkpoint["refinement_head"])

    adapter.eval()
    boundary_head.eval()
    refinement_head.eval()
    return sam, adapter, boundary_head, refinement_head


# =========================
# Core inference call -- now supports box OR point prompt (diagram Block 2)
# =========================
@torch.no_grad()
def segment(sam, adapter, boundary_head, refinement_head, image_tensor_1024, box_tensor=None, point=None):
    """image_tensor_1024: (1,3,1024,1024) float, RGB, NOT yet SAM-normalized.
    Exactly one of box_tensor (1,4 xyxy) or point ((coords (1,1,2), labels (1,1)))
    should be provided, matching the diagram's "Box / Point" prompt flexibility.
    Returns: (pred_prob, boundary_prob), both (1,1,256,256), low-res (SAM native)."""
    image = sam.preprocess(image_tensor_1024)
    image_embedding = sam.image_encoder(image)

    if point is not None:
        coords, labels = point
        sparse_embeddings, dense_embeddings = sam.prompt_encoder(
            points=(coords, labels), boxes=None, masks=None,
        )
    else:
        sparse_embeddings, dense_embeddings = sam.prompt_encoder(
            points=None, boxes=box_tensor, masks=None,
        )

    adapted_embedding = adapter(image_embedding)

    low_res_masks, _ = sam.mask_decoder(
        image_embeddings=adapted_embedding,
        image_pe=sam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )
    low_res_masks = refinement_head(low_res_masks)  # diagram: "SAM Decoder + Refinement"

    boundary_logits = boundary_head(adapted_embedding)
    boundary_logits = F.interpolate(
        boundary_logits, size=low_res_masks.shape[-2:], mode="bilinear", align_corners=False
    )
    return torch.sigmoid(low_res_masks), torch.sigmoid(boundary_logits)


def segment_with_grad(sam, adapter, refinement_head, image_tensor_1024, box_tensor=None, point=None):
    """Same as segment() but WITHOUT the no_grad decorator, for Grad-CAM."""
    image = sam.preprocess(image_tensor_1024)
    image_embedding = sam.image_encoder(image)
    with torch.no_grad():
        if point is not None:
            coords, labels = point
            sparse_embeddings, dense_embeddings = sam.prompt_encoder(
                points=(coords, labels), boxes=None, masks=None,
            )
        else:
            sparse_embeddings, dense_embeddings = sam.prompt_encoder(
                points=None, boxes=box_tensor, masks=None,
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
    return low_res_masks, adapted_embedding


from perturbation_ops import (
    op_increase_contrast, op_reduce_speckle_noise, op_smooth_boundary,
    op_change_lesion_size, op_remove_shadow, op_prompt_shift,
)
from counterfactual_search import search_minimal_counterfactual, search_minimal_counterfactual_multidirectional, SEARCH_RANGES


OPERATORS = (
    "increase_contrast", "reduce_speckle_noise", "smooth_boundary",
    "change_lesion_size", "remove_shadow", "prompt_shift",
)


# =========================
# Grad-CAM, hooked to the LAST conv of MultiLesionContextBlock -- the
# closest trainable layer to the decoders in the real adapter.
# =========================
class GradCAM:
    def __init__(self, target_layer):
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._fwd)
        target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inp, out):
        self.activations = out.detach()

    def _bwd(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, logits, foreground_mask=None):
        """foreground_mask: (B,1,h,w) binary, same spatial size as logits.
        If given, backprop only from predicted-foreground pixels (standard
        Seg-Grad-CAM practice) -- summing over the WHOLE image (including
        the much larger background region) lets background gradients
        dominate and produces attributions unrelated to the lesion, which
        is what an unweighted logits.sum() was doing before this fix."""
        if foreground_mask is not None:
            score = (logits * foreground_mask).sum()
        else:
            score = logits.sum()
        score.backward(retain_graph=True)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        cam_flat = cam.view(cam.shape[0], -1)
        cmin, cmax = cam_flat.min(dim=1, keepdim=True)[0], cam_flat.max(dim=1, keepdim=True)[0]
        return ((cam_flat - cmin) / (cmax - cmin + 1e-8)).view_as(cam)


# =========================
# Data loading helpers (mirror train_lsam_full.py / evaluate_lsam.py)
# =========================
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


def load_case(image_path, mask_path, point_xy=None):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    gt = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    gt = (gt > 0).astype(np.uint8)

    h, w = image.shape[:2]
    # --- Block 1: real preprocessing (speckle/intensity/contrast), not just resize ---
    image_resized = preprocess_pipeline(image, target_size=IMG_SIZE)

    sx, sy = IMG_SIZE / w, IMG_SIZE / h
    box = get_box(gt)
    box_scaled = box.copy()
    box_scaled[0] *= sx; box_scaled[2] *= sx
    box_scaled[1] *= sy; box_scaled[3] *= sy

    mask_resized = cv2.resize(gt.astype(np.float32), (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST)

    image_tensor = torch.tensor(image_resized).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)
    box_tensor = torch.tensor(box_scaled).unsqueeze(0).float().to(DEVICE)
    mask_1024 = F.interpolate(
        torch.tensor(mask_resized).unsqueeze(0).unsqueeze(0).to(DEVICE),
        size=(IMG_SIZE, IMG_SIZE), mode="nearest",
    )

    point = None
    if point_xy is not None:
        px, py = point_xy
        px_scaled, py_scaled = px * sx, py * sy
        coords = torch.tensor([[[px_scaled, py_scaled]]], dtype=torch.float32, device=DEVICE)  # (1,1,2)
        labels = torch.tensor([[1]], dtype=torch.float32, device=DEVICE)  # 1 = foreground click
        point = (coords, labels)

    return image_tensor, box_tensor, point, mask_1024, image_resized


def apply_op(op_name, image_tensor, box_tensor, current_mask_1024):
    if op_name == "increase_contrast":
        return op_increase_contrast(image_tensor), box_tensor
    elif op_name == "reduce_speckle_noise":
        return op_reduce_speckle_noise(image_tensor), box_tensor
    elif op_name == "smooth_boundary":
        return op_smooth_boundary(image_tensor, current_mask_1024), box_tensor
    elif op_name == "change_lesion_size":
        return op_change_lesion_size(image_tensor, current_mask_1024), box_tensor
    elif op_name == "remove_shadow":
        return op_remove_shadow(image_tensor, current_mask_1024), box_tensor
    elif op_name == "prompt_shift":
        return image_tensor, op_prompt_shift(box_tensor)
    else:
        raise ValueError(op_name)


# =========================
# Report generation
# =========================
def to_uint8(t):
    arr = t.detach().cpu().squeeze().numpy()
    arr = np.clip(arr, 0, 1)
    return (arr * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--point", nargs=2, type=float, default=None, metavar=("X", "Y"),
                         help="Optional point prompt (pixel coords in the ORIGINAL image). "
                              "If omitted, a GT-derived box prompt is used instead.")
    parser.add_argument("--out_dir", default="cf_reports")
    parser.add_argument("--mode", choices=["search", "fixed"], default="search",
                         help="'search' (default): binary-search the minimal perturbation "
                              "magnitude that changes the prediction (true counterfactual, "
                              "Wachter et al. framing). 'fixed': old fixed-magnitude "
                              "sensitivity-analysis behavior. NOTE: 'search' currently only "
                              "supports box prompts -- point-prompt cases automatically fall "
                              "back to 'fixed'.")
    parser.add_argument("--checkpoint", default=None,
                         help="Path to trained checkpoint. Default: checkpoints/lsam_v2_best.pth")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    sam, adapter, boundary_head, refinement_head = load_lsam(args.checkpoint)
    # Grad-CAM hooks the last conv of feature_refinement -- now the true
    # final trainable layer before the decoders in the 4-block adapter.
    gradcam = GradCAM(adapter.feature_refinement.proj)

    point_xy = tuple(args.point) if args.point is not None else None
    image_tensor, box_tensor, point, gt_mask_1024, image_np_1024 = load_case(
        args.image, args.mask, point_xy=point_xy
    )
    # gt_mask_1024 is kept only for optional GT-vs-prediction comparison in
    # the report; it must NOT be passed into apply_op() (see fix above).
    use_box = None if point is not None else box_tensor

    original_prob, original_boundary = segment(sam, adapter, boundary_head, refinement_head, image_tensor, box_tensor=use_box, point=point)
    original_prob_1024 = F.interpolate(original_prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
    original_boundary_1024 = F.interpolate(original_boundary, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)

    # IMPORTANT: perturbation geometry (boundary band, lesion bbox, shadow
    # region) must be anchored to the MODEL'S OWN prediction, not the GT
    # mask -- otherwise the "explanation" leaks label information the model
    # never had access to. Only the box/point *prompt* is allowed to come
    # from GT (matching evaluate_lsam.py's simulated-user-click convention).
    predicted_mask_1024 = (original_prob_1024 > 0.5).float()

    # Grad-CAM on the original prediction (requires grad)
    logits, _ = segment_with_grad(sam, adapter, refinement_head, image_tensor, box_tensor=use_box, point=point)
    fg_mask_native_res = (torch.sigmoid(logits) > 0.5).float().detach()
    cam = gradcam(logits, foreground_mask=fg_mask_native_res)

    use_search = (args.mode == "search") and (point is None)
    if args.mode == "search" and point is not None:
        print("WARNING: --mode search requested but a point prompt is in use; "
              "falling back to --mode fixed for this case (search only supports box prompts).")

    results = {}

    if use_search:
        def segment_fn(img, bx):
            prob, _ = segment(sam, adapter, boundary_head, refinement_head, img, box_tensor=bx, point=None)
            # Upsample to 1024 here so it matches original_prob_1024's resolution --
            # segment() returns native 256x256, and comparing that directly against
            # a 1024x1024 tensor inside dice_between_probs() crashes with a shape
            # mismatch (confirmed via traceback).
            return F.interpolate(prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)

        for op_name in OPERATORS:
            if op_name == "prompt_shift":
                sr = search_minimal_counterfactual_multidirectional(
                    image_tensor, box_tensor, predicted_mask_1024, original_prob_1024, segment_fn
                )
            else:
                sr = search_minimal_counterfactual(
                    op_name, image_tensor, box_tensor, predicted_mask_1024, original_prob_1024, segment_fn
                )
            final_image = sr.edited_image if sr.edited_image is not None else image_tensor
            final_box = sr.edited_box
            _, new_boundary = segment(sam, adapter, boundary_head, refinement_head, final_image, box_tensor=final_box, point=None)

            new_prob_1024 = F.interpolate(sr.final_prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            new_boundary_1024 = F.interpolate(new_boundary, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            diff = (original_prob_1024 - new_prob_1024).abs()
            boundary_diff = (original_boundary_1024 - new_boundary_1024).abs()

            results[op_name] = {
                "edited_image": final_image if op_name != "prompt_shift" else None,
                "new_prob": new_prob_1024,
                "new_boundary": new_boundary_1024,
                "diff": diff,
                "boundary_diff": boundary_diff,
                "impact": sr.normalized_fragility,          # used for ranking / bar chart
                "minimal_magnitude": sr.minimal_magnitude,
                "max_range": sr.max_range,
                "reached_validity": sr.reached_validity,
                "dice_at_minimal": sr.dice_at_minimal,
                "direction": sr.direction,                   # only set for prompt_shift
            }
    else:
        for op_name in OPERATORS:
            edited_image, edited_box = apply_op(op_name, image_tensor, box_tensor, predicted_mask_1024)

            if point is not None:
                if op_name == "prompt_shift":
                    coords, labels = point
                    shifted_coords = coords + torch.tensor([20.0, 20.0], device=coords.device)
                    new_prob, new_boundary = segment(
                        sam, adapter, boundary_head, refinement_head, image_tensor, box_tensor=None, point=(shifted_coords, labels)
                    )
                else:
                    new_prob, new_boundary = segment(
                        sam, adapter, boundary_head, refinement_head, edited_image, box_tensor=None, point=point
                    )
            else:
                new_prob, new_boundary = segment(
                    sam, adapter, boundary_head, refinement_head, edited_image, box_tensor=edited_box, point=None
                )

            new_prob_1024 = F.interpolate(new_prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            new_boundary_1024 = F.interpolate(new_boundary, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
            diff = (original_prob_1024 - new_prob_1024).abs()
            boundary_diff = (original_boundary_1024 - new_boundary_1024).abs()
            impact = diff.mean().item()
            results[op_name] = {
                "edited_image": edited_image if op_name != "prompt_shift" else None,
                "new_prob": new_prob_1024,
                "new_boundary": new_boundary_1024,
                "diff": diff,
                "boundary_diff": boundary_diff,
                "impact": impact,
                "minimal_magnitude": None,
                "max_range": None,
                "reached_validity": None,
                "dice_at_minimal": None,
            }

    # ---- Uncertainty Map (Optional output in the diagram) ----
    # Cheap proxy: pixelwise std across the original + all 6 counterfactual
    # predictions. High-variance regions are where a small, clinically
    # plausible edit changes the model's mind -- exactly the "unstable"
    # pixels a clinician would want flagged. Not a substitute for a proper
    # MC-dropout/ensemble uncertainty estimate (the adapter has no dropout
    # layers to sample from), but requires no retraining and reuses
    # predictions already computed above.
    all_probs = torch.cat([original_prob_1024] + [results[op]["new_prob"] for op in OPERATORS], dim=0)
    uncertainty_map = all_probs.std(dim=0, keepdim=True)

    # ---- render ----
    n = len(OPERATORS)
    fig, axes = plt.subplots(5, n, figsize=(3 * n, 15))
    axes[0, 0].imshow(image_np_1024); axes[0, 0].set_title("Original image")
    axes[0, 1].imshow(to_uint8(original_prob_1024), cmap="gray"); axes[0, 1].set_title("Predicted mask")
    axes[0, 2].imshow(to_uint8(original_boundary_1024), cmap="gray"); axes[0, 2].set_title("Predicted boundary")
    axes[0, 3].imshow(to_uint8(cam), cmap="jet"); axes[0, 3].set_title("Grad-CAM")
    axes[0, 4].imshow(to_uint8(uncertainty_map / (uncertainty_map.max() + 1e-8)), cmap="magma")
    axes[0, 4].set_title("Uncertainty map")
    for c in range(5, n):
        axes[0, c].axis("off")

    for c, op in enumerate(OPERATORS):
        r = results[op]
        if r["edited_image"] is not None:
            edited_rgb = r["edited_image"][0].permute(1, 2, 0).detach().cpu().numpy()
            axes[1, c].imshow(np.clip(edited_rgb, 0, 255).astype(np.uint8))
        else:
            axes[1, c].imshow(image_np_1024)
            axes[1, c].text(0.5, 0.5, "(prompt shifted)", ha="center", va="center", transform=axes[1, c].transAxes)
        axes[1, c].set_title(op.replace("_", " "))

        axes[2, c].imshow(to_uint8(r["new_prob"]), cmap="gray")
        axes[2, c].set_title("re-seg. mask")

        axes[3, c].imshow(to_uint8(r["new_boundary"]), cmap="gray")
        axes[3, c].set_title("re-seg. boundary")

        axes[4, c].imshow(to_uint8(r["diff"]), cmap="bwr")
        if r.get("minimal_magnitude") is not None:
            dir_suffix = f" [{r['direction']}]" if r.get("direction") else ""
            axes[4, c].set_title(f"m*={r['minimal_magnitude']:.3f}/{r['max_range']:.2f}{dir_suffix}\n(Dice={r['dice_at_minimal']:.3f})")
        elif r.get("reached_validity") is False:
            axes[4, c].set_title("no CF found\nin search range")
        else:
            axes[4, c].set_title(f"Δ mask (score={r['impact']:.4f})")

    for row in axes:
        for ax in row:
            ax.axis("off")

    dominant = max(results, key=lambda k: results[k]["impact"])
    title_word = "fragile" if use_search else "influential"
    fig.suptitle(f"Most {title_word} operation: {dominant.replace('_', ' ')}", fontsize=14)
    fig.tight_layout()

    case_name = os.path.splitext(os.path.basename(args.image))[0]
    out_path = os.path.join(args.out_dir, f"{case_name}_cf_report.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(6, 4))
    names = list(results.keys())
    ax2.bar([n.replace("_", "\n") for n in names], [results[n]["impact"] for n in names])
    ax2.set_ylabel("Fragility (1 − minimal magnitude / range)" if use_search else "Sensitivity score (mean |Δ prob|)")
    plt.xticks(rotation=20, ha="right")
    fig2.tight_layout()
    fig2.savefig(out_path.replace(".png", "_sensitivity.png"), dpi=150)
    plt.close(fig2)

    print("Saved:", out_path)
    print("Dominant sensitivity:", dominant)


if __name__ == "__main__":
    main()
