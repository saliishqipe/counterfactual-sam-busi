"""
diagnose_search_reproducibility.py

Tests whether search_minimal_counterfactual() gives the same result when
run multiple times on the EXACT same case, with no code changes -- this
isolates whether the discrepancy we found between run_counterfactual_batch.py
and a standalone counterfactual_explain_lsam.py run is:

  (a) GPU/CUDA non-determinism (repeated calls in this script will also
      disagree with each other), or
  (b) a real logic difference between the two scripts (repeated calls
      HERE will agree with each other every time, pointing to a bug
      rather than nondeterminism)

Usage:
    python diagnose_search_reproducibility.py \
        --image data/Curated_BUSI_prepared/images/benign_id_171.png \
        --mask data/Curated_BUSI_prepared/masks/benign_id_171.png \
        --checkpoint checkpoints/lsam_v2_best_Curated_BUSI_prepared.pth \
        --operator prompt_shift \
        --n_repeats 5
"""
import argparse

import torch
import torch.nn.functional as F

from counterfactual_explain_lsam import load_lsam, load_case, segment, IMG_SIZE
from counterfactual_search import search_minimal_counterfactual


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--operator", default="prompt_shift")
    parser.add_argument("--n_repeats", type=int, default=5)
    args = parser.parse_args()

    sam, adapter, boundary_head, refinement_head = load_lsam(args.checkpoint)

    def segment_fn(img, bx):
        prob, _ = segment(sam, adapter, boundary_head, refinement_head, img, box_tensor=bx, point=None)
        return F.interpolate(prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)

    image_tensor, box_tensor, point, gt_mask_1024, _ = load_case(args.image, args.mask)

    print(f"Running search_minimal_counterfactual for '{args.operator}' "
          f"{args.n_repeats} times on the SAME case, same process, no code changes...\n")

    results = []
    for i in range(args.n_repeats):
        with torch.no_grad():
            original_prob = segment_fn(image_tensor, box_tensor)
        predicted_mask_1024 = (original_prob > 0.5).float()

        sr = search_minimal_counterfactual(
            args.operator, image_tensor, box_tensor, predicted_mask_1024, original_prob, segment_fn
        )
        m_star = sr.minimal_magnitude
        reached = sr.reached_validity
        print(f"  Run {i+1}: reached={reached}, m*={m_star}")
        results.append((reached, m_star))

    print("\n=== Verdict ===")
    unique_results = set(results)
    if len(unique_results) == 1:
        print("IDENTICAL across all repeats within this process.")
        print("If this still differs from run_counterfactual_batch.py's recorded value,")
        print("the discrepancy is likely cross-PROCESS nondeterminism (GPU state/algorithm")
        print("selection differs between separate script invocations), not a logic bug.")
        print("Fix: set torch.backends.cudnn.deterministic=True and")
        print("torch.backends.cudnn.benchmark=False at the top of every script that loads the model.")
    else:
        print(f"VARIED across repeats: {len(unique_results)} distinct outcomes out of {args.n_repeats} runs.")
        print("This confirms non-determinism WITHIN a single process/session, not just")
        print("between separate script runs -- most likely non-deterministic GPU kernels")
        print("(cuDNN algorithm autotuning) combined with search sensitivity near a")
        print("non-monotonic or borderline threshold-crossing region in Dice(magnitude).")
        print("This is a more fundamental issue -- see Section 5 of the review (monotonicity).")


if __name__ == "__main__":
    main()
