"""
train_lsam_v2_from_scratch.py

Trains the full v2 architecture (real preprocessing + 4-block adapter)
FROM SCRATCH, rather than warm-starting from lsam_full_best.pth. This is
simpler and more defensible than warm-starting: all 4 adapter blocks and
the mask decoder co-adapt to the same (new) preprocessed input
distribution together, instead of stitching 2 pretrained blocks to 2
randomly-initialized ones.

This is structurally identical to train_lsam_full.py, with two changes:
  1. the dataset applies Block-1 preprocessing (preprocessing.py)
  2. the adapter is LesionSpecializedAdapterV2 (4 blocks, lesion_adapter_v2.py)

Output: lsam_v2_best.pth. Once trained, re-run evaluate_lsam_full_10_runs.py
(pointed at this checkpoint + adapter class) to get real DSC/HD/HD95/ASD
numbers for the new architecture -- and consider re-running
compare_sam_vs_lsam.py-style analysis as an "old LSAM vs new LSAM"
ablation, which doubles as a legitimate additional result for the paper.
"""
import os
import argparse
import random
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from segment_anything import sam_model_registry

from preprocessing import preprocess_pipeline
from lesion_adapter_v2 import LesionSpecializedAdapterV2, BoundaryHead, MaskRefinementHead


# =========================
# PATHS (same convention as train_lsam_full.py)
# =========================
PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"

DEFAULT_DATA_ROOT = f"{PROJECT_DIR}/data/LSAM_train_dataset"

SAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/sam_vit_b_01ec64.pth"
OUT_DIR = f"{PROJECT_DIR}/checkpoints"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 1024
MASK_SIZE = 256
BATCH_SIZE = 1
EPOCHS = 20            # same as train_lsam_full.py -- from-scratch, not fine-tuning
LR = 1e-5              # same as train_lsam_full.py
BOUNDARY_WEIGHT = 0.3
POINT_PROMPT_PROB = 0.5   # diagram Block 2: mix box and point prompts during training


class LSAMDatasetV2(Dataset):
    """Same as train_lsam_full.py's LSAMDataset, but runs images through
    the Block-1 preprocessing pipeline before resizing/tensorizing, and
    filters to only the given split's files (fixes a bug where earlier
    versions of this script silently trained on val/test cases too)."""

    def __init__(self, image_dir, mask_dir, split_file=None):
        all_images = sorted(glob(os.path.join(image_dir, "*.png")))
        if split_file is not None and os.path.exists(split_file):
            with open(split_file) as f:
                allowed = set(line.strip() for line in f if line.strip())
            self.images = [p for p in all_images if os.path.basename(p) in allowed]
            print(f"Filtered to {len(self.images)}/{len(all_images)} images using {split_file}")
        else:
            if split_file is not None:
                print(f"WARNING: split file {split_file} not found -- using ALL "
                      f"{len(all_images)} images in {image_dir}. This likely includes "
                      f"val/test cases. Run prepare_busi_dataset.py first.")
            self.images = all_images
        self.mask_dir = mask_dir

    def __len__(self):
        return len(self.images)

    def get_box(self, mask):
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return None
        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()
        pad = 5
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(mask.shape[1] - 1, x2 + pad)
        y2 = min(mask.shape[0] - 1, y2 + pad)
        return np.array([x1, y1, x2, y2], dtype=np.float32)

    def get_point(self, mask):
        """Diagram Block 2: point-prompt alternative to the box. Samples a
        random foreground pixel (simulating a user's click anywhere inside
        the lesion, not always the centroid) so the model learns to handle
        point prompts placed off-center too."""
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return None
        idx = np.random.randint(len(xs))
        return np.array([xs[idx], ys[idx]], dtype=np.float32)

    def get_boundary(self, mask):
        mask_uint = (mask * 255).astype(np.uint8)
        edges = cv2.Canny(mask_uint, 50, 150)
        return (edges > 0).astype(np.float32)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        fname = os.path.basename(img_path)
        mask_path = os.path.join(self.mask_dir, fname)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 0).astype(np.float32)

        box = self.get_box(mask)
        if box is None:
            box = np.array([0, 0, 1, 1], dtype=np.float32)

        point = self.get_point(mask)
        if point is None:
            point = np.array([0, 0], dtype=np.float32)

        boundary = self.get_boundary(mask)

        h, w = image.shape[:2]

        # --- Block 1: real preprocessing, applied before resize ---
        image_resized = preprocess_pipeline(image, target_size=IMG_SIZE)

        mask_resized = cv2.resize(mask, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST)
        boundary_resized = cv2.resize(boundary, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST)

        scale_x = IMG_SIZE / w
        scale_y = IMG_SIZE / h
        box[0] *= scale_x
        box[2] *= scale_x
        box[1] *= scale_y
        box[3] *= scale_y
        point[0] *= scale_x
        point[1] *= scale_y

        image_tensor = torch.tensor(image_resized).permute(2, 0, 1).float()
        mask_tensor = torch.tensor(mask_resized).unsqueeze(0).float()
        boundary_tensor = torch.tensor(boundary_resized).unsqueeze(0).float()
        box_tensor = torch.tensor(box).float()
        point_tensor = torch.tensor(point).float()

        return image_tensor, mask_tensor, boundary_tensor, box_tensor, point_tensor


def dice_loss(pred, target, eps=1e-6):
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    return 1 - (2.0 * intersection + eps) / (union + eps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default=DEFAULT_DATA_ROOT,
                         help="Folder containing images/, masks/, train_split.txt "
                              "(e.g. data/LSAM_train_dataset or data/Curated_BUSI_prepared)")
    parser.add_argument("--seed", type=int, default=None,
                         help="Random seed for weight init, data shuffling, etc. "
                              "If omitted, defaults to 42 but does NOT suffix the "
                              "checkpoint filename (preserves the original filename "
                              "for backward compatibility). If explicitly passed, "
                              "the checkpoint filename gets a _seedN suffix so "
                              "multiple seeded runs don't overwrite each other.")
    args = parser.parse_args()

    seed_explicitly_set = args.seed is not None
    seed = args.seed if seed_explicitly_set else 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    print(f"Using seed={seed} (explicitly set: {seed_explicitly_set})")

    image_dir = os.path.join(args.data_root, "images")
    mask_dir = os.path.join(args.data_root, "masks")
    train_split_file = os.path.join(args.data_root, "train_split.txt")
    dataset_tag = os.path.basename(os.path.normpath(args.data_root))
    checkpoint_name = (
        f"lsam_v2_best_{dataset_tag}_seed{seed}.pth" if seed_explicitly_set
        else f"lsam_v2_best_{dataset_tag}.pth"
    )

    print("Device:", DEVICE)
    print("Training images:", image_dir)
    print("Training masks:", mask_dir)

    dataset = LSAMDatasetV2(image_dir, mask_dir, split_file=train_split_file)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    print("Training samples:", len(dataset))

    sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT)
    sam.to(DEVICE)

    for p in sam.image_encoder.parameters():
        p.requires_grad = False
    for p in sam.prompt_encoder.parameters():
        p.requires_grad = False
    for p in sam.mask_decoder.parameters():
        p.requires_grad = True

    adapter = LesionSpecializedAdapterV2().to(DEVICE)      # all 4 blocks randomly initialized
    boundary_head = BoundaryHead().to(DEVICE)
    refinement_head = MaskRefinementHead().to(DEVICE)      # diagram: "SAM Decoder + Refinement"

    optimizer = torch.optim.AdamW(
        list(sam.mask_decoder.parameters()) +
        list(adapter.parameters()) +
        list(boundary_head.parameters()) +
        list(refinement_head.parameters()),
        lr=LR,
        weight_decay=1e-4
    )

    bce = nn.BCEWithLogitsLoss()
    best_loss = 9999

    for epoch in range(EPOCHS):
        sam.train()
        adapter.train()
        boundary_head.train()
        refinement_head.train()
        epoch_loss = 0.0

        for image, mask, boundary, box, point in tqdm(loader):
            image = image.to(DEVICE)
            mask = mask.to(DEVICE)
            boundary = boundary.to(DEVICE)
            box = box.to(DEVICE)
            point = point.to(DEVICE)

            image = sam.preprocess(image)

            # Diagram Block 2: randomly mix box vs. point prompts per batch,
            # so the model doesn't overfit to a single prompt style.
            use_point = np.random.rand() < POINT_PROMPT_PROB
            with torch.no_grad():
                image_embedding = sam.image_encoder(image)
                if use_point:
                    coords = point.unsqueeze(1)                          # (B,1,2)
                    labels = torch.ones(point.shape[0], 1, device=DEVICE)  # 1 = foreground click
                    sparse_embeddings, dense_embeddings = sam.prompt_encoder(
                        points=(coords, labels), boxes=None, masks=None
                    )
                else:
                    sparse_embeddings, dense_embeddings = sam.prompt_encoder(
                        points=None, boxes=box, masks=None
                    )

            adapted_embedding = adapter(image_embedding)

            low_res_masks, _ = sam.mask_decoder(
                image_embeddings=adapted_embedding,
                image_pe=sam.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False
            )
            low_res_masks = refinement_head(low_res_masks)   # diagram: "+ Refinement"

            boundary_pred = boundary_head(adapted_embedding)
            boundary_pred = F.interpolate(
                boundary_pred, size=(MASK_SIZE, MASK_SIZE), mode="bilinear", align_corners=False
            )

            seg_loss = bce(low_res_masks, mask) + dice_loss(low_res_masks, mask)
            # Dynamic pos_weight: Canny-edge boundary GT is extremely sparse
            # (often <1% positive pixels). Plain BCE lets the model collapse
            # to "predict near-zero everywhere" and still get low loss --
            # confirmed via diagnose_boundary_head.py (max confidence 8.3%
            # across the whole map on a real trained checkpoint). Weighting
            # positive pixels by the negative:positive ratio forces the loss
            # to actually penalize missed boundary pixels proportionally.
            n_pos = boundary.sum().clamp(min=1.0)
            n_neg = (boundary.numel() - n_pos)
            pos_weight = (n_neg / n_pos).clamp(max=200.0)  # cap to avoid instability on near-empty masks
            boundary_loss = F.binary_cross_entropy_with_logits(
                boundary_pred, boundary, pos_weight=pos_weight
            )
            loss = seg_loss + BOUNDARY_WEIGHT * boundary_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= len(loader)
        print(f"Epoch {epoch + 1}/{EPOCHS} - Loss: {epoch_loss:.4f}")

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(
                {
                    "sam_mask_decoder": sam.mask_decoder.state_dict(),
                    "adapter": adapter.state_dict(),
                    "boundary_head": boundary_head.state_dict(),
                    "refinement_head": refinement_head.state_dict(),
                    "epoch": epoch + 1,
                    "loss": best_loss,
                    "architecture_version": "v2_4block_with_preprocessing_from_scratch",
                },
                os.path.join(OUT_DIR, checkpoint_name)
            )
            print(f"Saved best v2 model as {checkpoint_name}.")

    print("Training finished. Best loss:", best_loss)
    print(f"Next: run evaluate_lsam_v2_10_runs.py --data_root {args.data_root}")
    print("to get real DSC/HD/HD95/ASD numbers on the held-out test set.")


if __name__ == "__main__":
    main()
