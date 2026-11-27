"""
run_counterfactual_batch.py

Runs the search-based minimal-counterfactual analysis (Section IV.B) over
many test cases at once, WITHOUT rendering the full per-case report
figure (that's the slow part -- matplotlib rendering dominates runtime
compared to the search itself). Produces one row per case with each
operator's minimal magnitude / fragility / whether a counterfactual was
found at all, plus a printed summary suitable for pasting into the
paper's Results section.

Also correlates per-operator fragility with benign/malignant class,
using the label already encoded in each BUSI filename (per the paper's
Section I note) -- this was flagged as a planned analysis and now costs
nothing extra to compute, since it's just grouping the same CSV by a
filename prefix.

Usage:
    python run_counterfactual_batch.py --data_root data/LSAM_train_dataset --n_cases 20   # quick pass first
    python run_counterfactual_batch.py --data_root data/LSAM_train_dataset                # full 131-case run
"""
import os
import csv
import argparse
import time

import torch
import torch.nn.functional as F

from counterfactual_explain_lsam import load_lsam, load_case, segment, OPERATORS, IMG_SIZE
from counterfactual_search import search_minimal_counterfactual, search_minimal_counterfactual_multidirectional


def get_class_label(filename: str) -> str:
    """BUSI filenames are '{class}_{id}.png' per prepare_busi_dataset.py."""
    if filename.startswith("benign"):
        return "benign"
    elif filename.startswith("malignant"):
        return "malignant"
    return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--n_cases", type=int, default=None,
                         help="Limit to first N test cases (for a quick sanity pass). Default: all.")
    parser.add_argument("--out_csv", default=None)
    parser.add_argument("--checkpoint", default=None,
                         help="Path to trained checkpoint. Default: checkpoints/lsam_v2_best_{dataset_folder_name}.pth")
    parser.add_argument("--threshold", type=float, default=0.9,
                         help="Validity threshold tau (Dice below this = counterfactual found). Default 0.9.")
    args = parser.parse_args()

    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint
    else:
        import os as _os
        dataset_tag = _os.path.basename(_os.path.normpath(args.data_root))
        checkpoint_path = f"checkpoints/lsam_v2_best_{dataset_tag}.pth"
        if not _os.path.exists(checkpoint_path):
            checkpoint_path = "checkpoints/lsam_v2_best.pth"
    print("Using checkpoint:", checkpoint_path)

    image_dir = os.path.join(args.data_root, "images")
    mask_dir = os.path.join(args.data_root, "masks")
    split_file = os.path.join(args.data_root, "test_split.txt")
    with open(split_file) as f:
        test_files = [line.strip() for line in f if line.strip()]
    if args.n_cases is not None:
        test_files = test_files[: args.n_cases]

    print(f"Running minimal-counterfactual search on {len(test_files)} test cases...")
    print(f"(Estimate: ~5-8s per case x {len(test_files)} = "
          f"~{len(test_files) * 6 // 60} min {len(test_files) * 6 % 60}s)")

    sam, adapter, boundary_head, refinement_head = load_lsam(checkpoint_path)

    def segment_fn(img, bx):
        prob, _ = segment(sam, adapter, boundary_head, refinement_head, img, box_tensor=bx, point=None)
        return F.interpolate(prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)

    rows = []
    t0 = time.time()

    for i, fname in enumerate(test_files):
        img_path = os.path.join(image_dir, fname)
        mask_path = os.path.join(mask_dir, fname)
        if not (os.path.exists(img_path) and os.path.exists(mask_path)):
            print(f"WARNING: missing file for {fname}, skipping")
            continue

        image_tensor, box_tensor, point, gt_mask_1024, image_np_1024 = load_case(img_path, mask_path)

        original_prob, _ = segment(sam, adapter, boundary_head, refinement_head, image_tensor, box_tensor=box_tensor, point=None)
        original_prob_1024 = F.interpolate(original_prob, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        predicted_mask_1024 = (original_prob_1024 > 0.5).float()

        row = {"file": fname, "class": get_class_label(fname)}
        fragilities = {}

        for op_name in OPERATORS:
            if op_name == "prompt_shift":
                sr = search_minimal_counterfactual_multidirectional(
                    image_tensor, box_tensor, predicted_mask_1024, original_prob_1024, segment_fn,
                    validity_threshold=args.threshold
                )
                row["prompt_shift_direction"] = sr.direction
            else:
                sr = search_minimal_counterfactual(
                    op_name, image_tensor, box_tensor, predicted_mask_1024, original_prob_1024, segment_fn,
                    validity_threshold=args.threshold
                )
            row[f"{op_name}_reached"] = sr.reached_validity
            row[f"{op_name}_m_star"] = sr.minimal_magnitude
            row[f"{op_name}_max_range"] = sr.max_range
            row[f"{op_name}_fragility"] = sr.normalized_fragility
            row[f"{op_name}_dice"] = sr.dice_at_minimal
            fragilities[op_name] = sr.normalized_fragility

        row["most_fragile_operator"] = max(fragilities, key=fragilities.get)
        rows.append(row)

        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(test_files) - i - 1)
        print(f"[{i+1}/{len(test_files)}] {fname} -> most fragile: {row['most_fragile_operator']} "
              f"(elapsed {elapsed:.0f}s, ETA {eta:.0f}s)")

    out_csv = args.out_csv or os.path.join(args.data_root, "..", "..", "results", "counterfactual_batch_results.csv")
    out_csv = os.path.normpath(out_csv)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)

    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # ---- summary ----
    print("\n" + "=" * 50)
    print(f"SUMMARY ({len(rows)} cases)")
    print("=" * 50)

    print("\nHow often each operator was the MOST fragile (dominant sensitivity):")
    from collections import Counter
    counts = Counter(r["most_fragile_operator"] for r in rows)
    for op in OPERATORS:
        n = counts.get(op, 0)
        print(f"  {op:22s}: {n:3d} / {len(rows)} cases ({100*n/len(rows):.1f}%)")

    print("\nHow often each operator found a valid counterfactual at all (any magnitude in range):")
    for op in OPERATORS:
        n_reached = sum(1 for r in rows if r[f"{op}_reached"])
        print(f"  {op:22s}: {n_reached:3d} / {len(rows)} cases ({100*n_reached/len(rows):.1f}%)")

    print("\nMean fragility per operator (0=robust, 1=fragile; unreached cases count as 0):")
    for op in OPERATORS:
        vals = [r[f"{op}_fragility"] for r in rows]
        print(f"  {op:22s}: {sum(vals)/len(vals):.3f}")

    print("\nDominant operator by class (benign vs. malignant) -- correlation check:")
    for cls in ["benign", "malignant"]:
        cls_rows = [r for r in rows if r["class"] == cls]
        if not cls_rows:
            continue
        cls_counts = Counter(r["most_fragile_operator"] for r in cls_rows)
        print(f"  {cls} (n={len(cls_rows)}):")
        for op, n in cls_counts.most_common():
            print(f"    {op:22s}: {n} ({100*n/len(cls_rows):.1f}%)")

    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
