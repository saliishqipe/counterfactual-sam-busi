"""
prepare_busbra_dataset.py

Prepares BUS-BRA (Gomez-Flores et al., 2024, Zenodo 10.5281/zenodo.8231412)
as an EXTERNAL VALIDATION set -- this is not used for training. The model
trained on Curated BUSI is evaluated as-is on BUS-BRA to test
generalization to a different population/scanner distribution.

Handles the image/mask filename prefix mismatch directly (Images/bus_XXXX-l.png
<-> Masks/mask_XXXX-l.png) and reads pathology labels from bus_data.csv's
'Pathology' column (benign/malignant, no normal category in this dataset).

Writes the FULL set (all ~1875 cases) as test_split.txt -- matching the
exact filename evaluate_lsam_v2.py and run_counterfactual_batch.py already
expect, so no code changes are needed in either script. Both segmentation
evaluation AND the counterfactual batch run on the full set for maximum
rigor (no subsampling), per an explicit decision to accept the longer
runtime (~6 hours for the counterfactual batch at ~12.5s/case) rather than
subsample for speed.

Usage:
    python prepare_busbra_dataset.py \
        --busbra_root BUS_BRA/BUSBRA \
        --out_root data/BUSBRA_prepared
"""
import argparse
import os
import shutil

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--busbra_root", required=True, help="Path to the BUSBRA folder (contains Images/, Masks/, bus_data.csv)")
    parser.add_argument("--out_root", required=True)
    args = parser.parse_args()

    meta = pd.read_csv(os.path.join(args.busbra_root, "bus_data.csv"))
    print(f"Loaded metadata: {len(meta)} cases")
    print(meta["Pathology"].value_counts())

    src_images = os.path.join(args.busbra_root, "Images")
    src_masks = os.path.join(args.busbra_root, "Masks")
    out_images = os.path.join(args.out_root, "images")
    out_masks = os.path.join(args.out_root, "masks")
    os.makedirs(out_images, exist_ok=True)
    os.makedirs(out_masks, exist_ok=True)

    usable_files = []
    missing = 0
    for _, row in meta.iterrows():
        case_id = row["ID"]
        pathology = row["Pathology"]
        if pathology not in ("benign", "malignant"):
            continue

        img_src = os.path.join(src_images, f"{case_id}.png")
        mask_suffix = case_id.replace("bus_", "", 1)
        mask_src = os.path.join(src_masks, f"mask_{mask_suffix}.png")

        if not os.path.exists(img_src) or not os.path.exists(mask_src):
            missing += 1
            continue

        out_fname = f"{pathology}_{mask_suffix}.png"
        shutil.copy(img_src, os.path.join(out_images, out_fname))
        shutil.copy(mask_src, os.path.join(out_masks, out_fname))
        usable_files.append(out_fname)

    if missing:
        print(f"WARNING: {missing} cases had a missing image or mask file, skipped")

    print(f"\nPrepared {len(usable_files)} usable cases")

    split_path = os.path.join(args.out_root, "test_split.txt")
    with open(split_path, "w") as f:
        f.write("\n".join(sorted(usable_files)))
    print(f"Wrote {split_path} ({len(usable_files)} cases)")

    print("\nBUS-BRA is used ONLY as an external test set -- no training or fine-tuning")
    print("occurs on it. Evaluate the EXISTING Curated-BUSI-trained checkpoint directly:")
    print(f"\n  python evaluate_lsam_v2.py --data_root {args.out_root} "
          f"--checkpoint checkpoints/lsam_v2_best_Curated_BUSI_prepared.pth")
    print(f"\n  python evaluate_sam_baseline_busi.py --data_root {args.out_root}")
    print(f"\n  python compare_sam_vs_lsam_paired.py   # after editing RESULTS_DIR/filenames if needed")
    print(f"\n  python run_counterfactual_batch.py --data_root {args.out_root} "
          f"--checkpoint checkpoints/lsam_v2_best_Curated_BUSI_prepared.pth "
          f"--out_csv results/counterfactual_batch_busbra.csv")
    print("\nNOTE: the full counterfactual batch on 1875 cases will take roughly 6 hours")
    print("given this project's measured ~12.5s/case throughput with multi-directional +")
    print("robust search. Consider running it overnight or in a background/screen session.")


if __name__ == "__main__":
    main()
