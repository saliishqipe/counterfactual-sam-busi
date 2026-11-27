"""
analyze_failure_characteristics.py

Answers the actual question: WHAT IMAGE CHARACTERISTICS cause LSAM v2 to
fail, not just which cases fail or how the model's own explanations
behave on them. Computes, directly from the raw image and ground-truth
mask (no model inference needed), for every test case:

  - lesion_area_fraction   : lesion size relative to image
  - lesion_contrast        : lesion-vs-background intensity separation
                              (|mean(lesion) - mean(surrounding tissue)|)
  - lesion_intensity_std   : internal intensity heterogeneity
  - boundary_sharpness     : mean gradient magnitude in a thin band around
                              the GT boundary (higher = crisper margin)
  - noise_level            : local intensity variance in a background
                              patch away from the lesion (speckle proxy)
  - irregularity           : lesion boundary compactness, "isoperimetric"
                              deviation from a circle -- (perimeter^2 /
                              (4*pi*area)); 1.0 = perfect circle, higher =
                              more irregular boundary
  - shadow_index           : intensity drop-off in the posterior
                              (sub-lesion) region relative to the lesion
                              itself -- a proxy for acoustic shadowing

Then, using the CURRENT good/poor classification (frozen validation-
derived Sensitivity/Specificity thresholds, from
derive_thresholds_from_validation.py / good_poor_frozen_threshold_
classification.csv -- NOT the earlier exploratory DSC-Otsu grouping),
tests each characteristic two ways:
  - Mann-Whitney U: poor vs. good group
  - Spearman correlation: characteristic vs. continuous DSC

Reports characteristics ranked by effect size, to directly answer "what
causes failures" with quantitative evidence rather than only the two
qualitative example cases in Figures 11/12.

Usage:
    python analyze_failure_characteristics.py --data_root data/Curated_BUSI_prepared
"""
import os
import argparse
import numpy as np
import pandas as pd
import cv2
from scipy.stats import mannwhitneyu, spearmanr

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
OUT_DIR = f"{PROJECT_DIR}/results"


def lesion_characteristics(image_path, mask_path):
    image = cv2.imread(image_path)
    if image is None:
        return None
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gt = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    gt_b = (gt > 0)
    if gt_b.sum() == 0:
        return None
    h, w = gt.shape

    lesion_area_fraction = gt_b.sum() / (h * w)
    lesion_vals = image_gray[gt_b]
    lesion_mean = float(lesion_vals.mean())
    lesion_intensity_std = float(lesion_vals.std())

    kernel = np.ones((3, 3), np.uint8)
    surround = cv2.dilate(gt, kernel, iterations=15).astype(bool) & ~gt_b
    surround_mean = float(image_gray[surround].mean()) if surround.any() else np.nan
    lesion_contrast = abs(lesion_mean - surround_mean) if not np.isnan(surround_mean) else np.nan

    dilated = cv2.dilate(gt, kernel, iterations=3)
    eroded = cv2.erode(gt, kernel, iterations=3)
    boundary_band = (dilated > 0) & (eroded == 0)
    gx = cv2.Sobel(image_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx ** 2 + gy ** 2)
    boundary_sharpness = float(grad_mag[boundary_band].mean()) if boundary_band.any() else np.nan

    ys, xs = np.where(gt_b)
    y1, y2, x1, x2 = ys.min(), ys.max(), xs.min(), xs.max()
    patch_size = 40
    bg_y1 = max(0, y1 - patch_size - 20)
    bg_y2 = max(patch_size, bg_y1 + patch_size)
    bg_x1 = max(0, min(x1, w - patch_size))
    bg_x2 = min(w, bg_x1 + patch_size)
    if bg_y2 > bg_y1 and bg_x2 > bg_x1:
        bg_patch = image_gray[bg_y1:bg_y2, bg_x1:bg_x2]
        noise_level = float(bg_patch.std())
    else:
        noise_level = np.nan

    contours, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(c, True)
        area = cv2.contourArea(c)
        irregularity = (perimeter ** 2) / (4 * np.pi * area) if area > 0 else np.nan
    else:
        irregularity = np.nan

    sh = y2 - y1
    sy1, sy2 = y2, min(h, y2 + sh)
    if sy2 > sy1:
        posterior_region = image_gray[sy1:sy2, x1:x2]
        posterior_mean = float(posterior_region.mean())
        shadow_index = (lesion_mean - posterior_mean) / (lesion_mean + 1e-6)
    else:
        shadow_index = np.nan

    return {
        "lesion_area_fraction": lesion_area_fraction,
        "lesion_contrast": lesion_contrast,
        "lesion_intensity_std": lesion_intensity_std,
        "boundary_sharpness": boundary_sharpness,
        "noise_level": noise_level,
        "irregularity": irregularity,
        "shadow_index": shadow_index,
    }


def classify_from_filename(fname):
    low = fname.lower()
    if "malignant" in low:
        return "malignant"
    if "benign" in low:
        return "benign"
    return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--good_poor_csv", default=None,
                         help="Default: results/good_poor_frozen_threshold_classification.csv "
                              "(the CURRENT, validation-derived classification -- not the older "
                              "exploratory DSC-Otsu one)")
    args = parser.parse_args()

    gp_csv = args.good_poor_csv or os.path.join(OUT_DIR, "good_poor_frozen_threshold_classification.csv")
    if not os.path.exists(gp_csv):
        raise FileNotFoundError(f"{gp_csv} not found. Run derive_thresholds_from_validation.py first.")
    gp_df = pd.read_csv(gp_csv)[["file", "group", "DSC"]].drop_duplicates(subset="file")

    image_dir = os.path.join(args.data_root, "images")
    mask_dir = os.path.join(args.data_root, "masks")

    rows = []
    for _, row in gp_df.iterrows():
        fname = row["file"]
        img_path = os.path.join(image_dir, fname)
        mask_path = os.path.join(mask_dir, fname)
        if not (os.path.exists(img_path) and os.path.exists(mask_path)):
            continue
        feats = lesion_characteristics(img_path, mask_path)
        if feats is None:
            continue
        feats["file"] = fname
        feats["group"] = row["group"]
        feats["DSC"] = row["DSC"]
        feats["class"] = classify_from_filename(fname)
        rows.append(feats)

    df = pd.DataFrame(rows)
    print(f"Analyzed {len(df)} cases ({(df.group=='poor').sum()} poor, {(df.group=='good').sum()} good)")

    characteristics = ["lesion_contrast", "boundary_sharpness", "noise_level",
                        "irregularity", "shadow_index", "lesion_area_fraction",
                        "lesion_intensity_std"]

    print("\n=== What characteristics distinguish poor from good predictions? ===")
    print("(Mann-Whitney U: poor vs. good; Spearman: characteristic vs. continuous DSC)\n")
    summary_rows = []
    for col in characteristics:
        poor_v = df.loc[df.group == "poor", col].dropna()
        good_v = df.loc[df.group == "good", col].dropna()
        if len(poor_v) < 3 or len(good_v) < 3:
            continue
        stat, p_mwu = mannwhitneyu(poor_v, good_v, alternative="two-sided")
        rho, p_spear = spearmanr(df[col], df["DSC"], nan_policy="omit")
        direction = ">" if poor_v.mean() > good_v.mean() else "<"
        print(f"  {col:22s}: poor={poor_v.mean():.4f} \u00b1 {poor_v.std():.4f}  "
              f"good={good_v.mean():.4f} \u00b1 {good_v.std():.4f}  (poor {direction} good)  "
              f"MWU p={p_mwu:.4f}  |  Spearman rho(DSC)={rho:+.3f}, p={p_spear:.4f}")
        summary_rows.append({
            "characteristic": col, "poor_mean": poor_v.mean(), "good_mean": good_v.mean(),
            "mwu_p": p_mwu, "spearman_rho_dsc": rho, "spearman_p": p_spear,
        })

    summary_df = pd.DataFrame(summary_rows).sort_values("mwu_p")
    print("\n=== Ranked by statistical significance (most to least diagnostic of failure) ===")
    print(summary_df.to_string(index=False))

    out_csv = os.path.join(OUT_DIR, "failure_characteristics_analysis.csv")
    df.to_csv(out_csv, index=False)
    summary_csv = os.path.join(OUT_DIR, "failure_characteristics_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print("\nSaved:", out_csv)
    print("Saved:", summary_csv)


if __name__ == "__main__":
    main()
