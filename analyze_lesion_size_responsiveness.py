"""
analyze_lesion_size_responsiveness.py

Phase 1 diagnostic (see roadmap Section 7 / review): the current
change_lesion_size validity criterion (Dice(new_pred, ORIGINAL_pred) < 0.9)
can't distinguish "the model correctly tracked the induced size change"
(good, expected behavior) from "the model's prediction became genuinely
erratic" (real fragility) -- both register as "a counterfactual was found."

This script computes a second, complementary metric for every case where
change_lesion_size already found a valid counterfactual (using the exact
same m* already found): a RESPONSIVENESS score = Dice(actual new
prediction, expected transformed mask), where the "expected transformed
mask" is built by applying the IDENTICAL crop/resize/paste geometry used
to edit the image to the model's own original predicted mask instead.

High responsiveness (close to 1.0) at a given case means the model's
predicted mask shrank/grew almost exactly as a perfectly responsive
model would -- i.e., what we've been calling "fragility" for that case
is largely correct tracking, not instability. Low responsiveness means
the prediction deviated from the expected geometric transform in some
other way -- genuine evidence of fragility, independent of whether the
prediction merely "changed."

This does NOT re-run the search or change any existing reported numbers
by itself -- it's a diagnostic to determine whether Phase 1's full fix
(redefining validity around this criterion and re-running the entire
batch) is actually necessary, and how much it would likely change the
malignant/change-lesion-size finding.

Usage:
    python analyze_lesion_size_responsiveness.py \
        --csv results/counterfactual_batch_results.csv \
        --data_root data/Curated_BUSI_prepared \
        --checkpoint checkpoints/lsam_v2_best_Curated_BUSI_prepared.pth
"""
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from counterfactual_explain_lsam import load_lsam, load_case, segment, IMG_SIZE
from counterfactual_search import dice_between_probs


def warp_mask_like_lesion_size_op(mask_1024, ref_mask, scale):
    """Applies the EXACT same crop/resize/paste geometry as
    op_change_lesion_size (perturbation_ops.py), but to a mask, using
    nearest-neighbor interpolation to preserve binary values. This is
    the mask a perfectly size-responsive model would produce."""
    b, c, h, w = mask_1024.shape
    out = mask_1024.clone()
    m = ref_mask[0, 0]
    ys, xs = torch.where(m > 0.5)
    if len(ys) == 0:
        return out
    y0, y1 = ys.min().item(), ys.max().item()
    x0, x1 = xs.min().item(), xs.max().item()
    pad = int(0.2 * max(y1 - y0, x1 - x0, 1))
    y0, y1 = max(0, y0 - pad), min(h, y1 + pad)
    x0, x1 = max(0, x0 - pad), min(w, x1 + pad)
    patch = mask_1024[:, :, y0:y1, x0:x1]
    new_h, new_w = max(int((y1 - y0) * scale), 1), max(int((x1 - x0) * scale), 1)
    resized = F.interpolate(patch, size=(new_h, new_w), mode="nearest")
    th, tw = y1 - y0, x1 - x0
    rh, rw = resized.shape[-2:]
    if rh >= th and rw >= tw:
        top, left = (rh - th) // 2, (rw - tw) // 2
        resized = resized[:, :, top:top + th, left:left + tw]
    else:
        ph, pw = max(th - rh, 0), max(tw - rw, 0)
        resized = F.pad(resized, [pw // 2, pw - pw // 2, ph // 2, ph - ph // 2],
                         mode="constant", value=0)[:, :, :th, :tw]
    out[:, :, y0:y1, x0:x1] = resized
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    found = df[df["change_lesion_size_reached"] == True].copy()
    print(f"Analyzing {len(found)} cases where change_lesion_size found a valid counterfactual...\n")

    sam, adapter, boundary_head, refinement_head = load_lsam(args.checkpoint)

    def segment_fn(img, bx):
        prob, _ = segment(sam, adapter, boundary_head, refinement_head, img, box_tensor=bx, point=None)
        return F.interpolate(prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)

    from perturbation_ops import op_change_lesion_size

    rows = []
    for _, row in found.iterrows():
        fname = row["file"]
        m_star = row["change_lesion_size_m_star"]
        img_path = f"{args.data_root}/images/{fname}"
        mask_path = f"{args.data_root}/masks/{fname}"

        image_tensor, box_tensor, point, gt_mask_1024, _ = load_case(img_path, mask_path)
        original_prob = segment_fn(image_tensor, box_tensor)
        predicted_mask_1024 = (original_prob > 0.5).float()

        scale = 1.0 - m_star
        edited_image = op_change_lesion_size(image_tensor, predicted_mask_1024, scale=max(scale, 0.1))
        actual_new_prob = segment_fn(edited_image, box_tensor)
        actual_new_mask = (actual_new_prob > 0.5).float()

        expected_mask = warp_mask_like_lesion_size_op(predicted_mask_1024, predicted_mask_1024, scale)

        responsiveness = dice_between_probs(actual_new_mask, expected_mask)
        rows.append({"file": fname, "class": row["class"], "m_star": m_star, "responsiveness": responsiveness})

    result_df = pd.DataFrame(rows)
    out_csv = "results/lesion_size_responsiveness.csv"
    result_df.to_csv(out_csv, index=False)

    print("=== Responsiveness score (Dice between actual prediction and expected geometrically-transformed mask) ===")
    print("(1.0 = model perfectly tracked the induced shrink -- 'fragility' here is mostly correct responsiveness)")
    print("(low = model's prediction deviated from the expected transform -- genuine evidence of fragility)\n")
    print(f"Overall: {result_df['responsiveness'].mean():.3f} +/- {result_df['responsiveness'].std():.3f} (n={len(result_df)})")
    for cls in ["benign", "malignant"]:
        sub = result_df[result_df["class"] == cls]
        if len(sub) > 0:
            print(f"  {cls}: {sub['responsiveness'].mean():.3f} +/- {sub['responsiveness'].std():.3f} (n={len(sub)})")

    print(f"\nSaved per-case detail to {out_csv}")
    print("\nInterpretation guide:")
    print("  Mean responsiveness > ~0.85: most of the reported change-lesion-size fragility")
    print("    is likely correct model responsiveness, not real instability -- the paper's")
    print("    framing needs a real correction, not just a caveat.")
    print("  Mean responsiveness < ~0.6: the model's predictions deviate substantially from")
    print("    what geometric tracking alone would predict -- genuine fragility, current")
    print("    framing is largely defensible as-is.")
    print("  In between: a real mix -- worth reporting both numbers in the paper rather than")
    print("    picking one framing.")


if __name__ == "__main__":
    main()
