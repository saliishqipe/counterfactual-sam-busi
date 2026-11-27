"""
analyze_normalized_prompt_shift.py

A 20-pixel prompt shift means something different for a small lesion than
a large one -- absolute-pixel magnitude doesn't account for this. This is
a POST-HOC sensitivity analysis, not a rerun: it reuses the already-
computed prompt_shift_m_star values (raw pixels) and re-expresses them
relative to each case's box diagonal, sqrt(w^2 + h^2), extracted from the
box coordinates already on disk (BBOX column in bus_data.csv for BUS-BRA,
or derived from the mask contour for Curated BUSI). No new model
inference is needed.

m_relative = m_pixels / sqrt(w^2 + h^2)

This is only meaningful for cases where prompt_shift found a valid
counterfactual (m_star is not null); it doesn't change which cases
reached validity, only how the found magnitude is interpreted relative to
lesion/box size.

Usage (Curated BUSI, box size derived from mask contours):
    python analyze_normalized_prompt_shift.py \
        --csv results/counterfactual_batch_results.csv \
        --data_root data/Curated_BUSI_prepared

Usage (BUS-BRA, box size read directly from metadata):
    python analyze_normalized_prompt_shift.py \
        --csv results/counterfactual_batch_busbra.csv \
        --metadata_csv BUS_BRA/BUSBRA/bus_data.csv
"""
import argparse
import ast

import cv2
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr


def get_box_diagonal_from_mask(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    binary = (mask > 127).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    return np.sqrt(w ** 2 + h ** 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--data_root", default=None, help="For Curated BUSI: derive box size from mask contours")
    parser.add_argument("--metadata_csv", default=None, help="For BUS-BRA: read box size directly from bus_data.csv's BBOX column")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    if args.metadata_csv:
        meta = pd.read_csv(args.metadata_csv)

        def parse_bbox_diag(bbox_str):
            vals = ast.literal_eval(bbox_str)
            w, h = vals[2], vals[3]
            return np.sqrt(w ** 2 + h ** 2)

        meta["box_diag"] = meta["BBOX"].apply(parse_bbox_diag)
        meta["suffix"] = meta["ID"].str.replace("bus_", "", regex=False)
        df["suffix"] = df["file"].str.replace(".png", "", regex=False).str.split("_", n=1).str[1]
        df = pd.merge(df, meta[["suffix", "box_diag"]], on="suffix", how="left")
    elif args.data_root:
        print("Deriving box diagonals from mask contours (this reads mask files, no model inference)...")
        diags = []
        for fname in df["file"]:
            mask_path = f"{args.data_root}/masks/{fname}"
            diags.append(get_box_diagonal_from_mask(mask_path))
        df["box_diag"] = diags
    else:
        raise ValueError("Must provide either --metadata_csv (BUS-BRA) or --data_root (Curated BUSI)")

    reached = df[df["prompt_shift_reached"] == True].copy()
    reached = reached.dropna(subset=["box_diag"])
    print(f"Cases with prompt_shift reached and valid box size: {len(reached)}")

    reached["m_relative"] = reached["prompt_shift_m_star"] / reached["box_diag"]

    print("\n=== Absolute-pixel vs. size-relative prompt-shift magnitude ===")
    print(f"Absolute (pixels): mean={reached['prompt_shift_m_star'].mean():.3f}, "
          f"SD={reached['prompt_shift_m_star'].std():.3f}")
    print(f"Relative (m/box_diagonal): mean={reached['m_relative'].mean():.4f}, "
          f"SD={reached['m_relative'].std():.4f}")

    rho, p = spearmanr(reached["prompt_shift_m_star"], reached["box_diag"])
    print(f"\nSpearman correlation between absolute m* and box diagonal: rho={rho:.3f}, p={p:.4e}")
    print("(A significant positive correlation would mean absolute magnitude is confounded")
    print(" by lesion/box size -- larger lesions mechanically permit larger absolute shifts")
    print(" before losing the lesion, independent of any true class-related sensitivity.)")

    if "class" in reached.columns:
        print("\n=== Box diagonal by class (checking for a class-driven confound) ===")
        for cls in reached["class"].unique():
            sub = reached[reached["class"] == cls]
            print(f"  {cls}: box diagonal mean={sub['box_diag'].mean():.1f}, "
                  f"relative m* mean={sub['m_relative'].mean():.4f} (n={len(sub)})")

        print("\n=== Re-deriving dominant operator using size-relative prompt-shift fragility ===")
        df_full = df.copy()
        df_full = pd.merge(df_full, reached[["file", "m_relative"]], on="file", how="left")
        max_relative = reached["m_relative"].max()
        df_full["prompt_shift_fragility_relative"] = np.where(
            df_full["prompt_shift_reached"] == True,
            1 - (df_full["m_relative"] / max_relative),
            0.0
        )

        other_ops = [c for c in df_full.columns if c.endswith("_fragility") and c != "prompt_shift_fragility"]
        frag_cols = other_ops + ["prompt_shift_fragility_relative"]
        df_full["most_fragile_relative"] = df_full[frag_cols].idxmax(axis=1)
        df_full["most_fragile_relative"] = df_full["most_fragile_relative"].str.replace("_fragility_relative", "", regex=False).str.replace("_fragility", "", regex=False)

        agreement = (df_full["most_fragile_operator"] == df_full["most_fragile_relative"]).mean()
        print(f"Agreement with original (absolute-magnitude) dominant operator: {100*agreement:.1f}%")

        two_op = df_full[df_full["most_fragile_relative"].isin(["change_lesion_size", "prompt_shift"])]
        contingency = pd.crosstab(two_op["class"], two_op["most_fragile_relative"])
        print(f"\nContingency table (size-relative prompt-shift):\n{contingency}")
        if contingency.shape == (2, 2):
            odds_ratio, p_fisher = fisher_exact(contingency)
            print(f"\nFisher's exact (size-relative): odds ratio = {odds_ratio:.4f}, p = {p_fisher:.6f}")
            print("Compare to the original, absolute-magnitude odds ratio already reported.")


if __name__ == "__main__":
    main()
