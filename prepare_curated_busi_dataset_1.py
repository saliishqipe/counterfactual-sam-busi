"""
prepare_curated_busi_dataset.py

Prepares the Curated BUSI dataset (Aumente-Maestro et al., 2025,
https://doi.org/10.5281/zenodo.19047974) for the training/eval pipeline.

Curated BUSI is already deduplicated (330 near/exact-duplicate cases
removed via SSIM-based detection) and already flat (images/, masks/,
one file each, filenames "{class}_id_{n}.png"), so this is much simpler
than prepare_busi_dataset.py -- no multi-mask merging needed, no normal-
class ambiguity to resolve (still excluded by default, consistent with
prior convention), no exact/near-duplicate cleanup needed (already done
upstream by the dataset's own curators).

Reported curated composition: 450 total (64 normal, 222 benign,
164 malignant) -- so this script should produce 386 usable (benign +
malignant) cases. If your actual counts differ meaningfully from this,
something is off (wrong zip, partial download, etc.) -- the script
prints counts at the end so you can check.

Usage:
    python prepare_curated_busi_dataset.py \
        --curated_root "Curated_BUSI/Curated BUSI" \
        --out_root data/Curated_BUSI_prepared
"""
import argparse
import os
import random
import re
import shutil

EXCLUDE_NORMAL = True
SPLIT_RATIOS = (0.70, 0.10, 0.20)
SEED = 42

FILENAME_PATTERN = re.compile(r"^(benign|malignant|normal)_id_(\d+)\.png$")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curated_root", required=True, help='Path to "Curated BUSI" folder (contains images/, masks/)')
    parser.add_argument("--out_root", required=True)
    args = parser.parse_args()
    random.seed(SEED)

    src_images = os.path.join(args.curated_root, "images")
    src_masks = os.path.join(args.curated_root, "masks")
    out_images = os.path.join(args.out_root, "images")
    out_masks = os.path.join(args.out_root, "masks")
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_masks, exist_ok=True)

    all_files = sorted(f for f in os.listdir(src_images) if f.lower().endswith(".png"))
    print(f"Found {len(all_files)} images in {src_images}")

    class_counts = {"benign": 0, "malignant": 0, "normal": 0, "unrecognized": 0}
    usable_files = []
    missing_masks = []

    for fname in all_files:
        m = FILENAME_PATTERN.match(fname)
        if not m:
            class_counts["unrecognized"] += 1
            print(f"WARNING: unrecognized filename pattern: {fname}")
            continue
        cls = m.group(1)
        class_counts[cls] += 1

        if EXCLUDE_NORMAL and cls == "normal":
            continue

        mask_fname = fname.replace(".png", "_mask.png")
        mask_path = os.path.join(src_masks, mask_fname)
        if not os.path.exists(mask_path):
            missing_masks.append(fname)
            continue

        shutil.copy(os.path.join(src_images, fname), os.path.join(out_images, fname))
        shutil.copy(mask_path, os.path.join(out_masks, fname))  # save under the IMAGE filename for consistency with the rest of the pipeline
        usable_files.append(fname)

    print(f"\nClass counts (from filenames): {class_counts}")
    if missing_masks:
        print(f"\nWARNING: {len(missing_masks)} images had no matching mask file, skipped:")
        for f in missing_masks[:10]:
            print(f"  {f}")

    print(f"\nUsable (benign+malignant) cases copied: {len(usable_files)}")
    print("Reported curated composition (from the dataset's own documentation): "
          "222 benign + 164 malignant = 386 usable. Compare against the number above.")

    random.shuffle(usable_files)
    n = len(usable_files)
    n_train = int(n * SPLIT_RATIOS[0])
    n_val = int(n * SPLIT_RATIOS[1])
    train_files = usable_files[:n_train]
    val_files = usable_files[n_train:n_train + n_val]
    test_files = usable_files[n_train + n_val:]

    for split_name, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
        with open(os.path.join(args.out_root, f"{split_name}_split.txt"), "w") as f:
            f.write("\n".join(sorted(files)))
        print(f"{split_name}: {len(files)} cases")

    print(f"\nDone. Prepared dataset at: {args.out_root}")
    print("This is a SEPARATE data_root from your existing prepared BUSI dataset --")
    print("point all downstream scripts (--data_root) at this new folder to use")
    print("Curated BUSI instead, or keep both around for comparison.")


if __name__ == "__main__":
    main()
