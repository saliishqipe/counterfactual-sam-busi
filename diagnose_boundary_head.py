"""
diagnose_boundary_head.py

Checks the boundary head's ACTUAL output on a real image (not random
noise) -- the earlier random-noise test couldn't distinguish "healthy
network" from "learned to output near-zero specifically on real feature
distributions," which is the actual collapse hypothesis.

Usage:
    python diagnose_boundary_head.py --image data/LSAM_train_dataset/images/malignant_80.png
"""
import argparse
import cv2
import numpy as np
import torch

from segment_anything import sam_model_registry
from lesion_adapter_v2 import LesionSpecializedAdapterV2, BoundaryHead, MaskRefinementHead
from preprocessing import preprocess_pipeline

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
SAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/sam_vit_b_01ec64.pth"
LSAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/lsam_v2_best.pth"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 1024


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    args = parser.parse_args()

    sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT).to(DEVICE).eval()
    adapter = LesionSpecializedAdapterV2().to(DEVICE)
    boundary_head = BoundaryHead().to(DEVICE)

    ckpt = torch.load(LSAM_CHECKPOINT, map_location=DEVICE)
    sam.mask_decoder.load_state_dict(ckpt["sam_mask_decoder"])
    adapter.load_state_dict(ckpt["adapter"])
    boundary_head.load_state_dict(ckpt["boundary_head"])
    adapter.eval()
    boundary_head.eval()

    image = cv2.imread(args.image)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = preprocess_pipeline(image, target_size=IMG_SIZE)
    image_tensor = torch.tensor(image_resized).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)

    with torch.no_grad():
        image_prep = sam.preprocess(image_tensor)
        image_embedding = sam.image_encoder(image_prep)
        adapted_embedding = adapter(image_embedding)
        boundary_logits = boundary_head(adapted_embedding)
        boundary_prob = torch.sigmoid(boundary_logits)

    print(f"Boundary output on REAL image features ({args.image}):")
    print(f"  min:  {boundary_prob.min().item():.6f}")
    print(f"  max:  {boundary_prob.max().item():.6f}")
    print(f"  mean: {boundary_prob.mean().item():.6f}")
    print(f"  fraction of pixels > 0.5: {(boundary_prob > 0.5).float().mean().item():.6f}")
    print(f"  fraction of pixels > 0.1: {(boundary_prob > 0.1).float().mean().item():.6f}")
    print()
    if boundary_prob.max().item() < 0.05:
        print("COLLAPSED: max probability across the whole map is under 0.05 -- ")
        print("the head is outputting near-zero everywhere, confirming the collapse.")
    elif boundary_prob.mean().item() < 0.01 and boundary_prob.max().item() > 0.3:
        print("LIKELY HEALTHY: low mean is expected (boundary pixels are a small")
        print("minority of the image), but max probability rising above 0.3 means")
        print("it IS discriminating boundary vs. non-boundary pixels somewhat --")
        print("the near-black VISUALIZATION may just be a colormap/scaling issue")
        print("in the report figure, not a real collapse. Check the actual spatial")
        print("pattern, not just the raw intensity, before concluding it's broken.")
    else:
        print("Inconclusive from these numbers alone -- share the printed values.")


if __name__ == "__main__":
    main()
