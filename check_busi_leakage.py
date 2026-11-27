"""
check_busi_leakage.py

Phase 0 of the full revision roadmap. Checks two things:

1. EXACT duplicates: identical images (byte-for-byte), which could occur
   from download/preparation artifacts.
2. NEAR duplicates: perceptually very similar images (e.g., the same
   lesion captured in adjacent frames of the same scan, or the same
   patient's lesion imaged twice), detected via perceptual hashing.
   BUSI's public release does not include patient IDs, so this is the
   only practical way to catch likely same-patient leakage without
   additional metadata -- if near-duplicates cluster within a single
   class/size range, that's suggestive of same-patient repeats even
   though it can't be proven without the original DICOM metadata.

For any near-duplicate PAIR found, checks whether both images landed in
the same split (fine) or different splits (leakage risk -- flags these
explicitly, since a model could have partially "seen" a test case during
training if a near-duplicate was in the training set).

Usage:
    python check_busi_leakage.py --data_root data/LSAM_train_dataset
"""
import argparse
import hashlib
import os
from itertools import combinations

from tqdm import tqdm

try:
    import imagehash
    from PIL import Image
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False


def exact_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def load_split_membership(data_root):
    membership = {}
    for split in ["train", "val", "test"]:
        split_file = os.path.join(data_root, f"{split}_split.txt")
        if not os.path.exists(split_file):
            continue
        with open(split_file) as f:
            for line in f:
                fname = line.strip()
                if fname:
                    membership[fname] = split
    return membership


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--phash_threshold", type=int, default=5,
                         help="Perceptual hash Hamming distance threshold for 'near duplicate' "
                              "(0 = identical, higher = more different; 5 is a common conservative cutoff)")
    args = parser.parse_args()

    if not HAS_IMAGEHASH:
        print("Installing imagehash for perceptual hashing...")
        os.system("pip install imagehash --break-system-packages --quiet")
        import imagehash as _imagehash
        from PIL import Image as _Image
        globals()["imagehash"] = _imagehash
        globals()["Image"] = _Image

    image_dir = os.path.join(args.data_root, "images")
    membership = load_split_membership(args.data_root)
    files = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(".png"))
    print(f"Checking {len(files)} images for duplicates...")

    # ---- 1. Exact duplicates ----
    print("\n=== Exact duplicate check (MD5) ===")
    hashes = {}
    exact_dupes = []
    for fname in tqdm(files):
        h = exact_hash(os.path.join(image_dir, fname))
        if h in hashes:
            exact_dupes.append((hashes[h], fname))
        else:
            hashes[h] = fname

    if exact_dupes:
        print(f"FOUND {len(exact_dupes)} exact duplicate pairs:")
        for a, b in exact_dupes:
            split_a, split_b = membership.get(a, "?"), membership.get(b, "?")
            flag = " <-- CROSS-SPLIT LEAKAGE" if split_a != split_b else ""
            print(f"  {a} ({split_a}) == {b} ({split_b}){flag}")
    else:
        print("No exact duplicates found.")

    # ---- 2. Near duplicates (perceptual hash) ----
    print(f"\n=== Near-duplicate check (perceptual hash, threshold={args.phash_threshold}) ===")
    phashes = {}
    for fname in tqdm(files):
        img = Image.open(os.path.join(image_dir, fname))
        phashes[fname] = imagehash.phash(img)

    near_dupes = []
    fname_list = list(phashes.keys())
    for i, j in combinations(range(len(fname_list)), 2):
        a, b = fname_list[i], fname_list[j]
        dist = phashes[a] - phashes[b]
        if dist <= args.phash_threshold:
            near_dupes.append((a, b, dist))

    if near_dupes:
        print(f"FOUND {len(near_dupes)} near-duplicate pairs (Hamming distance <= {args.phash_threshold}):")
        cross_split_count = 0
        for a, b, dist in sorted(near_dupes, key=lambda x: x[2]):
            split_a, split_b = membership.get(a, "?"), membership.get(b, "?")
            flag = ""
            if split_a != split_b and split_a != "?" and split_b != "?":
                flag = " <-- CROSS-SPLIT LEAKAGE RISK"
                cross_split_count += 1
            print(f"  {a} ({split_a}) ~ {b} ({split_b})  dist={dist}{flag}")
        print(f"\n{cross_split_count}/{len(near_dupes)} near-duplicate pairs cross a split boundary.")
        if cross_split_count > 0:
            print("ACTION NEEDED: these pairs should be grouped and kept within the same")
            print("split before any further results are treated as final. Re-run")
            print("prepare_busi_dataset.py with a grouping constraint, or manually move")
            print("the flagged test/val files to match their near-duplicate's split.")
    else:
        print("No near-duplicates found within the threshold.")

    print("\n=== Summary ===")
    print(f"Exact duplicates: {len(exact_dupes)} pairs")
    print(f"Near duplicates: {len(near_dupes)} pairs")
    print("\nNOTE: BUSI's public release does not include patient IDs, so this")
    print("perceptual-similarity check is a proxy for patient-level leakage, not")
    print("a guarantee. Document this limitation regardless of the result above.")


if __name__ == "__main__":
    main()

