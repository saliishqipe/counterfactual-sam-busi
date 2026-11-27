"""
analyze_confound_adjusted.py

Phase 5: tests whether the benign/malignant association with dominant
operator (change_lesion_size vs prompt_shift) survives after controlling
for plausible confounders, rather than reporting only the unadjusted
Fisher's exact test. If malignancy predicts dominant-operator identity
even after adjusting for lesion size, margin irregularity (compactness),
baseline segmentation quality, position in the image, and local contrast,
that is much stronger evidence the association reflects something about
malignancy itself rather than a correlated nuisance variable.

Confounders extracted per case, all from files already on disk (NO model
inference needed -- this script does not touch the GPU):
  - lesion_area_frac: GT mask area as a fraction of image area
  - aspect_ratio: bounding-box width/height (elongation)
  - compactness: 4*pi*Area/Perimeter^2 via cv2 contours (1.0 = perfect
    circle, lower = more irregular/elongated margin -- a direct proxy
    for the "irregular malignant margins" mechanism proposed in the
    paper's clinical interpretation, so this is the single most
    important confounder to control for)
  - dist_to_border_frac: minimum distance from the lesion bounding box
    to the image border, as a fraction of image size (proxy for
    partial-edge visibility)
  - baseline_dsc: the model's own DSC on the unperturbed image (from
    the already-computed evaluate_lsam_v2.py output), a proxy for how
    well-segmented the case was to begin with
  - contrast_proxy: |mean intensity inside lesion - mean intensity in
    surrounding ring| (a simple lesion-vs-background contrast measure)

Fits: dominant_operator (1=change_lesion_size, 0=prompt_shift) ~
      malignant + area + compactness + aspect_ratio + dist_to_border +
      baseline_dsc + contrast_proxy
via multivariable logistic regression (statsmodels), reporting
malignancy's adjusted odds ratio, 95% CI, and p-value, alongside the
unadjusted Fisher's exact result already reported in the paper for
direct comparison.

Usage:
    python analyze_confound_adjusted.py \
        --batch_csv results/counterfactual_batch_results.csv \
        --lsam_csv results/lsam_v2_test_all_results.csv \
        --data_root data/Curated_BUSI_prepared
"""
import argparse

import cv2
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import fisher_exact


def extract_confounders(mask_path, image_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    h, w = mask.shape
    binary = (mask > 127).astype(np.uint8)

    area_px = binary.sum()
    area_frac = area_px / (h * w)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    aspect_ratio = bw / max(bh, 1)

    perimeter = cv2.arcLength(largest, closed=True)
    contour_area = cv2.contourArea(largest)
    compactness = (4 * np.pi * contour_area / (perimeter ** 2)) if perimeter > 0 else np.nan

    dist_to_border_frac = min(x, y, w - (x + bw), h - (y + bh)) / min(h, w)

    lesion_pixels = image[binary == 1]
    kernel = np.ones((15, 15), np.uint8)
    dilated = cv2.dilate(binary, kernel, iterations=1)
    ring_mask = (dilated == 1) & (binary == 0)
    background_pixels = image[ring_mask]
    contrast_proxy = abs(float(lesion_pixels.mean()) - float(background_pixels.mean())) if len(background_pixels) > 0 else np.nan

    return {
        "lesion_area_frac": area_frac,
        "aspect_ratio": aspect_ratio,
        "compactness": compactness,
        "dist_to_border_frac": dist_to_border_frac,
        "contrast_proxy": contrast_proxy,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_csv", required=True)
    parser.add_argument("--lsam_csv", required=True)
    parser.add_argument("--data_root", required=True)
    args = parser.parse_args()

    batch_df = pd.read_csv(args.batch_csv)
    lsam_df = pd.read_csv(args.lsam_csv)[["file", "DSC"]].rename(columns={"DSC": "baseline_dsc"})

    df = pd.merge(batch_df, lsam_df, on="file", how="inner")

    df = df[df["most_fragile_operator"].isin(["change_lesion_size", "prompt_shift"])].copy()
    print(f"Analyzing {len(df)} cases (dominant = change_lesion_size or prompt_shift)")

    print("Extracting geometric/image confounders from mask and image files...")
    confounder_rows = []
    for _, row in df.iterrows():
        fname = row["file"]
        mask_path = f"{args.data_root}/masks/{fname}"
        image_path = f"{args.data_root}/images/{fname}"
        conf = extract_confounders(mask_path, image_path)
        if conf is None:
            print(f"  WARNING: no contour found for {fname}, dropping this case")
            continue
        conf["file"] = fname
        confounder_rows.append(conf)

    confounder_df = pd.DataFrame(confounder_rows)
    df = pd.merge(df, confounder_df, on="file", how="inner")
    print(f"{len(df)} cases with complete confounder data\n")

    df["malignant"] = (df["class"] == "malignant").astype(int)
    df["dominant_is_lesion_size"] = (df["most_fragile_operator"] == "change_lesion_size").astype(int)

    print("=" * 70)
    print("UNADJUSTED (as reported in the paper)")
    print("=" * 70)
    contingency = pd.crosstab(df["class"], df["most_fragile_operator"])
    print(contingency)
    odds_ratio, p_fisher = fisher_exact(contingency)
    print(f"Fisher's exact: odds ratio = {odds_ratio:.4f}, p = {p_fisher:.6f}\n")

    print("=" * 70)
    print("CONFOUND-ADJUSTED: multivariable logistic regression")
    print("=" * 70)
    predictors = ["malignant", "lesion_area_frac", "compactness", "aspect_ratio",
                  "dist_to_border_frac", "baseline_dsc", "contrast_proxy"]

    model_df = df[predictors + ["dominant_is_lesion_size"]].dropna()
    print(f"Cases used in regression (complete data): {len(model_df)}\n")

    X = model_df[predictors].copy()
    for col in predictors:
        if col != "malignant":
            X[col] = (X[col] - X[col].mean()) / X[col].std()
    X = sm.add_constant(X)
    y = model_df["dominant_is_lesion_size"]

    try:
        logit_model = sm.Logit(y, X).fit(disp=0)
        print(logit_model.summary2())

        print("\n=== Malignancy's adjusted odds ratio (FULL model) ===")
        coef = logit_model.params["malignant"]
        ci = logit_model.conf_int().loc["malignant"]
        p = logit_model.pvalues["malignant"]
        print(f"Adjusted OR (malignant vs benign, controlling for ALL confounders) = {np.exp(coef):.3f}")
        print(f"95% CI: [{np.exp(ci[0]):.3f}, {np.exp(ci[1]):.3f}]")
        print(f"p-value: {p:.6f}")

        print("\nIMPORTANT: lesion_area_frac and compactness are very plausibly MEDIATORS,")
        print("not confounders -- the paper's own clinical hypothesis is that malignancy")
        print("CAUSES irregular, larger margins, which in turn causes lesion-size")
        print("sensitivity. Controlling for a mediator in the same regression as the")
        print("exposure removes the very mechanism being tested, which can shrink or null")
        print("the exposure's coefficient even when the total (unadjusted) effect is real.")
        print("The reduced model below excludes the two geometric mediators, keeping only")
        print("variables that are plausibly independent nuisance confounders (not part of")
        print("the malignancy -> geometry -> sensitivity causal chain).")

    except Exception as e:
        print(f"Full model logistic regression failed to converge or errored: {e}")

    # ---- reduced model: only genuine nuisance confounders, no plausible mediators ----
    print("\n" + "=" * 70)
    print("REDUCED MODEL: excludes lesion_area_frac and compactness (likely mediators)")
    print("=" * 70)
    reduced_predictors = ["malignant", "aspect_ratio", "dist_to_border_frac", "baseline_dsc", "contrast_proxy"]
    reduced_model_df = df[reduced_predictors + ["dominant_is_lesion_size"]].dropna()
    print(f"Cases used: {len(reduced_model_df)}\n")

    X_r = reduced_model_df[reduced_predictors].copy()
    for col in reduced_predictors:
        if col != "malignant":
            X_r[col] = (X_r[col] - X_r[col].mean()) / X_r[col].std()
    X_r = sm.add_constant(X_r)
    y_r = reduced_model_df["dominant_is_lesion_size"]

    try:
        reduced_logit = sm.Logit(y_r, X_r).fit(disp=0)
        print(reduced_logit.summary2())

        coef_r = reduced_logit.params["malignant"]
        ci_r = reduced_logit.conf_int().loc["malignant"]
        p_r = reduced_logit.pvalues["malignant"]
        print("\n=== Malignancy's adjusted odds ratio (REDUCED model, nuisance confounders only) ===")
        print(f"Adjusted OR = {np.exp(coef_r):.3f}")
        print(f"95% CI: [{np.exp(ci_r[0]):.3f}, {np.exp(ci_r[1]):.3f}]")
        print(f"p-value: {p_r:.6f}")
        print("\nThis reduced model is the more defensible confound-adjustment: if malignancy")
        print("remains significant here (excluding likely mediators), that is strong evidence")
        print("the association is not explained by image position, baseline segmentation")
        print("quality, or local contrast -- the three variables that plausibly ARE genuine,")
        print("independent nuisance confounders rather than part of the causal mechanism.")

    except Exception as e:
        print(f"Reduced model logistic regression failed to converge or errored: {e}")

    return


if __name__ == "__main__":
    main()

