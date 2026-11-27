








"""
regroup_leakage_safe_split.py

Fixes the leakage found by check_busi_leakage.py:
  - 1 exact duplicate pair -> drop one copy entirely (true redundant case,
    not just a "keep together" grouping situation)
  - 131 near-duplicate pairs (51 crossing a split boundary) -> group into
    connected components (union-find) and assign each WHOLE component to
    a single split, so no near-duplicate pair is ever split across
    train/val/test again.

Regenerates train_split.txt / val_split.txt / test_split.txt in place
(after backing up the old ones), targeting the same 70/10/20 ratio,
stratified by class (benign/malignant), using a greedy bin-packing
assignment over duplicate-clusters rather than individual images.

Usage:
    python regroup_leakage_safe_split.py --data_root data/LSAM_train_dataset
"""
import argparse
import os
import random
import shutil
from collections import defaultdict
from itertools import combinations

from tqdm import tqdm

try:
    import imagehash
    from PIL import Image
except ImportError:
    os.system("pip install imagehash --break-system-packages --quiet")
    import imagehash
    from PIL import Image


PHASH_THRESHOLD = 5
SPLIT_RATIOS = {"train": 0.70, "val": 0.10, "test": 0.20}
SEED = 42


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def get_class_label(filename):
    if filename.startswith("benign"):
        return "benign"
    elif filename.startswith("malignant"):
        return "malignant"
    return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    args = parser.parse_args()
    random.seed(SEED)

    image_dir = os.path.join(args.data_root, "images")
    mask_dir = os.path.join(args.data_root, "masks")
    files = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(".png"))

    print(f"Computing perceptual hashes for {len(files)} images...")
    phashes = {}
    for fname in tqdm(files):
        img = Image.open(os.path.join(image_dir, fname))
        phashes[fname] = imagehash.phash(img)

    # ---- exact duplicates: drop one copy entirely ----
    import hashlib
    def md5(path):
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()

    seen_md5 = {}
    exact_dupe_to_drop = set()
    for fname in files:
        h = md5(os.path.join(image_dir, fname))
        if h in seen_md5:
            exact_dupe_to_drop.add(fname)  # drop the later one, keep the first
            print(f"Exact duplicate: dropping {fname} (identical to {seen_md5[h]})")
        else:
            seen_md5[h] = fname

    remaining_files = [f for f in files if f not in exact_dupe_to_drop]

    # ---- near duplicates: union-find into clusters ----
    print("Grouping near-duplicates into clusters...")
    uf = UnionFind(remaining_files)
    for a, b in combinations(remaining_files, 2):
        if phashes[a] - phashes[b] <= PHASH_THRESHOLD:
            uf.union(a, b)

    clusters = defaultdict(list)
    for fname in remaining_files:
        clusters[uf.find(fname)].append(fname)
    cluster_list = list(clusters.values())
    print(f"{len(remaining_files)} images grouped into {len(cluster_list)} clusters "
          f"({sum(1 for c in cluster_list if len(c) > 1)} clusters have >1 member)")

    # sanity check: do any clusters mix benign and malignant?
    mixed_class_clusters = []
    for cluster in cluster_list:
        classes = set(get_class_label(f) for f in cluster)
        if len(classes) > 1:
            mixed_class_clusters.append(cluster)
    if mixed_class_clusters:
        print(f"\nWARNING: {len(mixed_class_clusters)} clusters contain BOTH benign and "
              f"malignant images -- these are near-duplicate images with DIFFERENT class "
              f"labels, which is either a labeling error in BUSI or a phash false positive.")
        for cluster in mixed_class_clusters[:5]:
            print(f"  {cluster}")
        print("Review these manually before trusting the class-stratified split below.")

    # ---- greedy bin-packing assignment of whole clusters to splits, stratified by class ----
    def cluster_class(cluster):
        labels = [get_class_label(f) for f in cluster]
        return max(set(labels), key=labels.count)

    clusters_by_class = defaultdict(list)
    for cluster in cluster_list:
        clusters_by_class[cluster_class(cluster)].append(cluster)

    split_assignment = {"train": [], "val": [], "test": []}
    split_counts = {"train": 0, "val": 0, "test": 0}

    for cls, cls_clusters in clusters_by_class.items():
        random.shuffle(cls_clusters)
        cls_total = sum(len(c) for c in cls_clusters)
        targets = {s: cls_total * r for s, r in SPLIT_RATIOS.items()}
        cls_counts = {"train": 0, "val": 0, "test": 0}

        cls_clusters.sort(key=len, reverse=True)
        for cluster in cls_clusters:
            deficits = {s: targets[s] - cls_counts[s] for s in SPLIT_RATIOS}
            best_split = max(deficits, key=deficits.get)
            split_assignment[best_split].extend(cluster)
            cls_counts[best_split] += len(cluster)
            split_counts[best_split] += len(cluster)

    print("\nNew split sizes (leakage-safe, cluster-grouped):")
    for s in ["train", "val", "test"]:
        print(f"  {s}: {split_counts[s]} images")

    for s in ["train", "val", "test"]:
        old_path = os.path.join(args.data_root, f"{s}_split.txt")
        if os.path.exists(old_path):
            shutil.copy(old_path, old_path + ".pre_leakage_fix.bak")

    for s in ["train", "val", "test"]:
        out_path = os.path.join(args.data_root, f"{s}_split.txt")
        with open(out_path, "w") as f:
            f.write("\n".join(sorted(split_assignment[s])))
        print(f"Wrote {out_path}")

    if exact_dupe_to_drop:
        print(f"\nAlso removing {len(exact_dupe_to_drop)} exact-duplicate image(s) from "
              f"images/ and masks/ entirely (not just from the split lists):")
        for fname in exact_dupe_to_drop:
            for d in [image_dir, mask_dir]:
                p = os.path.join(d, fname)
                if os.path.exists(p):
                    os.remove(p)
                    print(f"  removed {p}")

    print("\n=== DONE ===")
    print("Old split files backed up as *_split.txt.pre_leakage_fix.bak")
    print("IMPORTANT: this changes which images are in train vs. test.")
    print("Everything downstream must be re-run on this new split:")
    print("  1. python train_lsam_v2_from_scratch.py")
    print("  2. python evaluate_lsam_v2_10_runs.py --data_root <this data_root>")
    print("  3. python evaluate_sam_baseline_busi.py --data_root <this data_root>")
    print("  4. python compare_sam_vs_lsam_paired.py")
    print("  5. python run_counterfactual_batch.py --data_root <this data_root>")
    print("  6. python analyze_counterfactual_batch.py --csv ... --skip_range_check")
    print("  7. python compute_proximity_diversity.py --csv ... --data_root <this data_root>")


if __name__ == "__main__":
    main()
