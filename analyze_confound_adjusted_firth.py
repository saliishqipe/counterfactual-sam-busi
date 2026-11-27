"""
analyze_confound_adjusted_firth.py

Re-runs the Phase 5 confound-adjusted analysis (both the full model and
the reduced model excluding likely geometric mediators) using Firth's
penalized logistic regression instead of standard MLE.

Why: standard MLE logistic regression is known to be biased and to
produce unstable, overly wide confidence intervals in small samples,
especially with several correlated predictors (exactly the situation
here: n=74, multiple predictors, and malignancy correlated with its own
geometric correlates). Firth's method (Firth, 1993, Biometrika) adds a
Jeffreys-invariant penalty to the likelihood that corrects this
small-sample bias and is the standard recommended approach in
biostatistics for exactly this scenario -- it will not manufacture
significance that isn't there, but it gives a more trustworthy point
estimate and interval than standard MLE at this sample size.

No external Firth package is used (firthlogist requires Python <3.11,
incompatible with newer environments) -- this implements the standard
iteratively-reweighted-least-squares Firth algorithm directly in numpy,
sanity-checked against synthetic data with known ground truth before use.

Usage:
    python analyze_confound_adjusted_firth.py \
        --batch_csv results/counterfactual_batch_results.csv \
        --lsam_csv results/lsam_v2_test_all_results.csv \
        --data_root data/Curated_BUSI_prepared
"""
import argparse

import cv2
import numpy as np
import pandas as pd
from scipy.stats import norm


def firth_logistic_regression(X, y, max_iter=100, tol=1e-6):
    """Returns (beta, se, converged, n_iter). X must include an intercept column."""
    n, p = X.shape
    beta = np.zeros(p)
    converged = False
    for iteration in range(max_iter):
        eta = X @ beta
        pi = 1 / (1 + np.exp(-eta))
        W = np.clip(pi * (1 - pi), 1e-10, None)
        XtWX = X.T @ (X * W[:, None])
        try:
            XtWX_inv = np.linalg.inv(XtWX)
        except np.linalg.LinAlgError:
            XtWX_inv = np.linalg.pinv(XtWX)
        sqrtW = np.sqrt(W)
        Xw = X * sqrtW[:, None]
        H = Xw @ XtWX_inv @ Xw.T
        h = np.diag(H)
        U_star = X.T @ (y - pi + h * (0.5 - pi))
        delta = XtWX_inv @ U_star
        beta_new = beta + delta
        if np.max(np.abs(delta)) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    eta = X @ beta
    pi = 1 / (1 + np.exp(-eta))
    W = np.clip(pi * (1 - pi), 1e-10, None)
    XtWX = X.T @ (X * W[:, None])
    cov = np.linalg.inv(XtWX)
    se = np.sqrt(np.diag(cov))
    return beta, se, converged, iteration + 1


def report_firth(X_df, y, label):
    predictor_names = list(X_df.columns)
    X = np.column_stack([np.ones(len(X_df))] + [X_df[c].values for c in predictor_names])
    names = ["const"] + predictor_names

    beta, se, converged, n_iter = firth_logistic_regression(X, y.values)
    z = beta / se
    p_values = 2 * (1 - norm.cdf(np.abs(z)))

    print(f"\n{'='*70}")
    print(f"FIRTH'S PENALIZED LOGISTIC REGRESSION -- {label}")
    print(f"{'='*70}")
    print(f"Converged: {converged} (in {n_iter} iterations), n={len(X_df)}\n")
    print(f"{'Variable':22s} {'Coef':>10s} {'SE':>10s} {'z':>8s} {'p-value':>10s} {'OR':>10s}")
    for name, b, s, zz, pp in zip(names, beta, se, z, p_values):
        print(f"{name:22s} {b:10.4f} {s:10.4f} {zz:8.3f} {pp:10.6f} {np.exp(b):10.3f}")

    idx = names.index("malignant")
    coef_m, se_m = beta[idx], se[idx]
    ci_lo, ci_hi = coef_m - 1.96 * se_m, coef_m + 1.96 * se_m
    p_m = p_values[idx]
    print(f"\n=== Malignancy (Firth-adjusted, {label}) ===")
    print(f"OR = {np.exp(coef_m):.3f}, 95% CI [{np.exp(ci_lo):.3f}, {np.exp(ci_hi):.3f}], p = {p_m:.6f}")
    return np.exp(coef_m), np.exp(ci_lo), np.exp(ci_hi), p_m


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

    print(f"Analyzing {len(df)} cases; extracting confounders...")
    confounder_rows = []
    for _, row in df.iterrows():
        fname = row["file"]
        conf = extract_confounders(f"{args.data_root}/masks/{fname}", f"{args.data_root}/images/{fname}")
        if conf is None:
            continue
        conf["file"] = fname
        confounder_rows.append(conf)
    df = pd.merge(df, pd.DataFrame(confounder_rows), on="file", how="inner")

    df["malignant"] = (df["class"] == "malignant").astype(int)
    df["dominant_is_lesion_size"] = (df["most_fragile_operator"] == "change_lesion_size").astype(int)

    def standardize(d, cols):
        d = d.copy()
        for c in cols:
            if c != "malignant":
                d[c] = (d[c] - d[c].mean()) / d[c].std()
        return d

    full_predictors = ["malignant", "lesion_area_frac", "compactness", "aspect_ratio",
                        "dist_to_border_frac", "baseline_dsc", "contrast_proxy"]
    full_df = df[full_predictors + ["dominant_is_lesion_size"]].dropna()
    full_X = standardize(full_df, full_predictors)[full_predictors]
    report_firth(full_X, full_df["dominant_is_lesion_size"], "FULL MODEL (includes likely mediators)")

    reduced_predictors = ["malignant", "aspect_ratio", "dist_to_border_frac", "baseline_dsc", "contrast_proxy"]
    reduced_df = df[reduced_predictors + ["dominant_is_lesion_size"]].dropna()
    reduced_X = standardize(reduced_df, reduced_predictors)[reduced_predictors]
    report_firth(reduced_X, reduced_df["dominant_is_lesion_size"], "REDUCED MODEL (nuisance confounders only)")

    print("\nCompare these Firth-corrected results to the standard-MLE results from")
    print("analyze_confound_adjusted.py. Firth's method corrects small-sample bias but")
    print("cannot manufacture a real effect that isn't supported by the data -- if")
    print("malignancy remains non-significant here too, that is a more trustworthy")
    print("confirmation of a genuine power limitation, not an MLE artifact.")


if __name__ == "__main__":
    main()
