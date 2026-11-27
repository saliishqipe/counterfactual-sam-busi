"""
review_label_conflicts.py

Renders every flagged benign/malignant conflict (the 1 exact duplicate +
5 near-duplicate mixed-class clusters from check_busi_leakage.py /
regroup_leakage_safe_split.py) as a single image grid: original image +
mask, side by side, for each conflicting pair -- so they can be reviewed
visually in one look instead of opening 12 files individually.

NOTE: the exact-duplicate pair (malignant_145.png / benign_433.png) was
already resolved by regroup_leakage_safe_split.py (malignant_145.png was
deleted). This script re-derives it from a hardcoded list below so you
can still review what was decided -- if the deleted file isn't
available, that row will show a placeholder.

Usage:
    python review_label_conflicts.py --data_root data/LSAM_train_dataset --out review_conflicts.png
"""
import argparse
import os

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFLICTS = [
    ("malignant_145.png", "benign_433.png"),   # exact duplicate (malignant_145 may be deleted already)
    ("benign_131.png", "malignant_51.png"),
    ("benign_42.png", "malignant_51.png"),
    ("benign_164.png", "malignant_52.png"),
    ("benign_85.png", "malignant_52.png"),
    ("benign_333.png", "malignant_77.png"),
    ("benign_399.png", "malignant_93.png"),
    ("benign_406.png", "malignant_94.png"),
]


def load_or_blank(path, size=(300, 300)):
    if os.path.exists(path):
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    else:
        blank = (np.ones((*size, 3), dtype="uint8") * 200)
        return blank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--out", default="review_conflicts.png")
    args = parser.parse_args()

    image_dir = os.path.join(args.data_root, "images")
    mask_dir = os.path.join(args.data_root, "masks")

    n = len(CONFLICTS)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3 * n))

    for row, (a, b) in enumerate(CONFLICTS):
        img_a = load_or_blank(os.path.join(image_dir, a))
        mask_a = load_or_blank(os.path.join(mask_dir, a))
        img_b = load_or_blank(os.path.join(image_dir, b))
        mask_b = load_or_blank(os.path.join(mask_dir, b))

        exists_a = os.path.exists(os.path.join(image_dir, a))
        exists_b = os.path.exists(os.path.join(image_dir, b))

        axes[row, 0].imshow(img_a)
        axes[row, 0].set_title(f"{a}" + ("" if exists_a else " (DELETED)"), fontsize=9)
        axes[row, 1].imshow(mask_a, cmap="gray")
        axes[row, 1].set_title("mask", fontsize=9)
        axes[row, 2].imshow(img_b)
        axes[row, 2].set_title(f"{b}" + ("" if exists_b else " (DELETED)"), fontsize=9)
        axes[row, 3].imshow(mask_b, cmap="gray")
        axes[row, 3].set_title("mask", fontsize=9)

        for c in range(4):
            axes[row, c].axis("off")

    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f"Saved: {args.out}")
    print(f"\nReview each row: do the two images/masks show the SAME lesion")
    print(f"(confirming a real label conflict -- decide which label is correct,")
    print(f"or exclude the case if undecidable) or genuinely DIFFERENT lesions")
    print(f"that just happen to look similar (phash false positive -- safe to")
    print(f"leave both, just make sure they ended up in the same split)?")


if __name__ == "__main__":
    main()
