"""
prepare_busi_dataset.py

Converts the official BUSI release layout:

    Dataset_BUSI_with_GT/{benign,malignant,normal}/CLASS (N).png
                                                    CLASS (N)_mask.png
                                                    CLASS (N)_mask_1.png  (multi-lesion cases)

into the flat layout train_lsam_v2_from_scratch.py / evaluate_*.py already
expect:

    LSAM_train_dataset/images/CLASS_N.png
    LSAM_train_dataset/masks/CLASS_N.png

Design decisions made here (both configurable at the top of the file --
change and re-run if you want the other convention):

  1. EXCLUDE_NORMAL = True
     Normal images (no lesion, all-black mask) are dropped, matching the
     majority of published BUSI segmentation work (HoVer-Trans, WDFFU-Mamba,
     etc. -- see search results). Segmentation with a box/point prompt
     doesn't have a well-defined prompt for "no lesion" anyway. Set to
     False to keep them as empty-mask negative examples instead (useful if
     you specifically want to test/report false-positive behavior, as some
     papers do -- but then get_box()/get_point() in the training scripts
     need to handle the empty-mask case explicitly, which they currently
     don't).

  2. MERGE_MULTI_MASKS = True
     Some benign/malignant cases have multiple _mask_N.png files (multiple
     separate lesions in one image). These are merged via logical OR into
     a single binary mask, matching the common convention. Set to False to
     instead emit one training sample per mask file (same image repeated
     with different single-lesion masks) if you want to preserve
     per-lesion boxes for the Multi-Lesion Disambiguation ablation.

Also writes a 70/10/20 train/val/test split (matching the paper draft's
stated protocol), seeded for reproducibility.

Usage:
    python prepare_busi_dataset.py \
        --busi_root /path/to/Dataset_BUSI_with_GT \
        --out_root /home/shqipe/Desktop/sam_phantom_project/SAM_10_runs/LSAM_train_dataset
"""
import os
import re
import argparse
import random
import shutil
from glob import glob
from collections import defaultdict

import cv2
import numpy as np


EXCLUDE_NORMAL = True
MERGE_MULTI_MASKS = True
SPLIT_RATIOS = (0.70, 0.10, 0.20)  # train, val, test -- matches paper draft
SEED = 42


def find_cases(busi_root, class_name):
    """Groups files by case id, e.g. 'benign (12)' -> {image, [masks]}."""
    class_dir = os.path.join(busi_root, class_name)
    all_files = sorted(glob(os.path.join(class_dir, "*.png")))

    cases = defaultdict(lambda: {"image": None, "masks": []})
    pattern = re.compile(rf"{class_name} \((\d+)\)(_mask(_\d+)?)?\.png$")

    for f in all_files:
        fname = os.path.basename(f)
        m = pattern.match(fname)
        if not m:
            print(f"WARNING: unrecognized filename pattern, skipping: {fname}")
            continue
        case_id = m.group(1)
        is_mask = m.group(2) is not None
        key = f"{class_name}_{case_id}"
        if is_mask:
            cases[key]["masks"].append(f)
        else:
            cases[key]["image"] = f

    return cases


def merge_masks(mask_paths):
    merged = None
    for mp in mask_paths:
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        m = (m > 0).astype(np.uint8) * 255
        merged = m if merged is None else cv2.bitwise_or(merged, m)
    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--busi_root", required=True, help="Path to Dataset_BUSI_with_GT")
    parser.add_argument("--out_root", required=True, help="Output root (will create images/, masks/, and split .txt files)")
    args = parser.parse_args()

    random.seed(SEED)

    classes = ["benign", "malignant"] if EXCLUDE_NORMAL else ["benign", "malignant", "normal"]

    out_images = os.path.join(args.out_root, "images")
    out_masks = os.path.join(args.out_root, "masks")
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_masks, exist_ok=True)

    all_keys = []
    skipped_empty = 0

    for class_name in classes:
        cases = find_cases(args.busi_root, class_name)
        print(f"{class_name}: {len(cases)} cases found")

        for key, entry in cases.items():
            if entry["image"] is None:
                print(f"WARNING: no base image for {key}, skipping")
                continue
            if not entry["masks"]:
                print(f"WARNING: no mask files for {key}, skipping")
                continue

            if MERGE_MULTI_MASKS:
                mask = merge_masks(entry["masks"])
            else:
                mask = merge_masks(entry["masks"][:1])  # just the first mask

            if mask.sum() == 0 and class_name != "normal":
                # Shouldn't happen for benign/malignant, but guard anyway --
                # an empty mask breaks get_box()/get_point() downstream.
                print(f"WARNING: {key} has an empty mask despite being {class_name}, skipping")
                skipped_empty += 1
                continue

            out_name = f"{key}.png"
            shutil.copy(entry["image"], os.path.join(out_images, out_name))
            cv2.imwrite(os.path.join(out_masks, out_name), mask)
            all_keys.append(out_name)

    print(f"\nTotal usable cases: {len(all_keys)} (skipped {skipped_empty} with empty masks)")

    # ---- 70/10/20 split ----
    random.shuffle(all_keys)
    n = len(all_keys)
    n_train = int(n * SPLIT_RATIOS[0])
    n_val = int(n * SPLIT_RATIOS[1])
    train_keys = all_keys[:n_train]
    val_keys = all_keys[n_train:n_train + n_val]
    test_keys = all_keys[n_train + n_val:]

    for split_name, keys in [("train", train_keys), ("val", val_keys), ("test", test_keys)]:
        with open(os.path.join(args.out_root, f"{split_name}_split.txt"), "w") as f:
            f.write("\n".join(keys))
        print(f"{split_name}: {len(keys)} cases")

    print(f"\nDone. Images + masks written to:\n  {out_images}\n  {out_masks}")
    print("Split files (filenames only, one per line):")
    print(f"  {args.out_root}/train_split.txt")
    print(f"  {args.out_root}/val_split.txt")
    print(f"  {args.out_root}/test_split.txt")
    print("\nNOTE: train_lsam_v2_from_scratch.py currently loads ALL files in")
    print("images/ unconditionally -- it does not yet respect these split files.")
    print("You'll need to either filter by split_train.txt in the Dataset class,")
    print("or physically separate train/val/test into different folders before")
    print("pointing IMAGE_DIR/MASK_DIR at them.")


if __name__ == "__main__":
    main()
