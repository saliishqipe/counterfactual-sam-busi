"""
compute_sensitivity_specificity_curves.py  (v2 -- multi-dataset)

Sweeps the mask-probability threshold across [0.01, 0.99] and reports, for
every case in each requested test split, the resulting Sensitivity (Recall)
and Specificity, for both SAM (baseline) and LSAM v2.

Produces BOTH plot styles from the same underlying calculation, since
either could be what "specificity-versus-sensitivity graphs" means:
  (a) ROC-style: Sensitivity vs. (1 - Specificity)
  (b) Sensitivity and Specificity plotted separately against threshold tau

Supports multiple datasets in one run (e.g. Curated BUSI and BUS-BRA) so
all four curves (SAM/LSAM v2 x Curated-BUSI/BUS-BRA) can be compared on
the same figure.

IMPORTANT -- checkpoint handling: LSAM v2 is trained ONLY on Curated BUSI
(Section III-H) and evaluated on BUS-BRA zero-shot, with NO retraining
(Section IV-D). This script therefore always uses the single Curated-BUSI
-trained checkpoint for LSAM v2, regardless of which dataset is currently
being evaluated -- it does NOT look for a per-dataset checkpoint. Passing
--checkpoint explicitly overrides this for both datasets.

Two curve aggregations are reported per (dataset, model), consistent with
how every other table in this project reports results:
  - PRIMARY: macro-average (per-case Sensitivity/Specificity, averaged
    across cases) -- consistent with Table III/IIIb's per-case mean +/- SD.
  - SECONDARY: pooled/micro (all pixels from all cases combined into one
    confusion matrix per threshold) -- a robustness check.

Usage (single dataset):
    python compute_sensitivity_specificity_curves.py \
        --data_roots data/Curated_BUSI_prepared

Usage (both datasets, as recommended by the mentorship notes):
    python compute_sensitivity_specificity_curves.py \
        --data_roots data/Curated_BUSI_prepared data/BUSBRA_prepared
"""
import os
import argparse
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score

from segment_anything import sam_model_registry
from lesion_adapter_v2 import LesionSpecializedAdapterV2, BoundaryHead, MaskRefinementHead
from preprocessing import preprocess_pipeline

PROJECT_DIR = "/home/shqipe/Desktop/conterfactual_lsam"
SAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/sam_vit_b_01ec64.pth"
# The one and only trained LSAM v2 checkpoint -- trained on Curated BUSI,
# reused zero-shot on every other dataset (never per-dataset).
CURATED_BUSI_LSAM_CHECKPOINT = f"{PROJECT_DIR}/checkpoints/lsam_v2_best_Curated_BUSI_prepared.pth"
OUT_DIR = f"{PROJECT_DIR}/results"
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 1024
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)  # 99 thresholds

# Nice short labels for known dataset folder names; falls back to the raw
# basename for anything else.
DATASET_LABELS = {
    "Curated_BUSI_prepared": "Curated BUSI",
    "BUSBRA_prepared": "BUS-BRA",
    "LSAM_train_dataset": "Uncurated BUSI",
}


def get_box(mask, pad=5):
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    x1, x2 = xs.min(), xs.max()
    y1, y2 = ys.min(), ys.max()
    x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
    x2 = min(mask.shape[1] - 1, x2 + pad)
    y2 = min(mask.shape[0] - 1, y2 + pad)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def load_lsam_v2(checkpoint_path):
    sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT)
    sam.to(DEVICE); sam.eval()
    adapter = LesionSpecializedAdapterV2().to(DEVICE)
    boundary_head = BoundaryHead().to(DEVICE)
    refinement_head = MaskRefinementHead().to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    sam.mask_decoder.load_state_dict(checkpoint["sam_mask_decoder"])
    adapter.load_state_dict(checkpoint["adapter"])
    boundary_head.load_state_dict(checkpoint["boundary_head"])
    refinement_head.load_state_dict(checkpoint["refinement_head"])
    adapter.eval(); boundary_head.eval(); refinement_head.eval()
    return sam, adapter, boundary_head, refinement_head


def load_sam_baseline():
    sam = sam_model_registry["vit_b"](checkpoint=SAM_CHECKPOINT)
    sam.to(DEVICE); sam.eval()
    return sam


def get_prob_map(sam, image_tensor, box_tensor, original_h, original_w,
                  adapter=None, refinement_head=None):
    with torch.no_grad():
        image_prep = sam.preprocess(image_tensor)
        image_embedding = sam.image_encoder(image_prep)
        sparse_embeddings, dense_embeddings = sam.prompt_encoder(
            points=None, boxes=box_tensor, masks=None
        )
        enc = adapter(image_embedding) if adapter is not None else image_embedding
        low_res_masks, _ = sam.mask_decoder(
            image_embeddings=enc,
            image_pe=sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        if refinement_head is not None:
            low_res_masks = refinement_head(low_res_masks)
        prob = torch.sigmoid(low_res_masks).squeeze().cpu().numpy()
    return cv2.resize(prob, (original_w, original_h), interpolation=cv2.INTER_LINEAR)


def collect_prob_maps(model_name, data_root, lsam_checkpoint_path):
    image_dir = os.path.join(data_root, "images")
    mask_dir = os.path.join(data_root, "masks")
    split_file = os.path.join(data_root, "test_split.txt")
    with open(split_file) as f:
        test_files = [line.strip() for line in f if line.strip()]

    if model_name == "lsam":
        sam, adapter, boundary_head, refinement_head = load_lsam_v2(lsam_checkpoint_path)
    else:
        sam = load_sam_baseline()
        adapter, refinement_head = None, None

    pairs = []
    desc = f"Inference ({model_name}, {os.path.basename(os.path.normpath(data_root))})"
    for fname in tqdm(test_files, desc=desc):
        img_path = os.path.join(image_dir, fname)
        mask_path = os.path.join(mask_dir, fname)
        if not (os.path.exists(img_path) and os.path.exists(mask_path)):
            continue
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        gt = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        gt = (gt > 0).astype(np.uint8)
        if gt.sum() == 0:
            continue
        box = get_box(gt)
        if box is None:
            continue

        original_h, original_w = image.shape[:2]
        image_resized = preprocess_pipeline(image, target_size=IMG_SIZE)
        scale_x, scale_y = IMG_SIZE / original_w, IMG_SIZE / original_h
        box_scaled = box.copy()
        box_scaled[0] *= scale_x; box_scaled[2] *= scale_x
        box_scaled[1] *= scale_y; box_scaled[3] *= scale_y

        image_tensor = torch.tensor(image_resized).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)
        box_tensor = torch.tensor(box_scaled).unsqueeze(0).float().to(DEVICE)

        prob_map = get_prob_map(sam, image_tensor, box_tensor, original_h, original_w,
                                 adapter=adapter, refinement_head=refinement_head)
        pairs.append((fname, prob_map, gt))

    del sam
    if model_name == "lsam":
        del adapter, boundary_head, refinement_head
    torch.cuda.empty_cache()
    return pairs


def sens_spec_at_threshold(prob, gt, tau):
    pred = (prob > tau)
    gt_b = (gt > 0)
    tp = np.logical_and(pred, gt_b).sum()
    fn = np.logical_and(~pred, gt_b).sum()
    tn = np.logical_and(~pred, ~gt_b).sum()
    fp = np.logical_and(pred, ~gt_b).sum()
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    return sens, spec, tp, fp, fn, tn


def build_curve(pairs):
    n = len(pairs)
    macro_sens = np.zeros(len(THRESHOLDS))
    macro_spec = np.zeros(len(THRESHOLDS))
    pooled_tp = np.zeros(len(THRESHOLDS), dtype=np.int64)
    pooled_fp = np.zeros(len(THRESHOLDS), dtype=np.int64)
    pooled_fn = np.zeros(len(THRESHOLDS), dtype=np.int64)
    pooled_tn = np.zeros(len(THRESHOLDS), dtype=np.int64)

    for _, prob, gt in tqdm(pairs, desc="Sweeping thresholds"):
        for i, tau in enumerate(THRESHOLDS):
            sens, spec, tp, fp, fn, tn = sens_spec_at_threshold(prob, gt, tau)
            macro_sens[i] += (sens if np.isfinite(sens) else 0.0)
            macro_spec[i] += (spec if np.isfinite(spec) else 0.0)
            pooled_tp[i] += tp; pooled_fp[i] += fp
            pooled_fn[i] += fn; pooled_tn[i] += tn

    macro_sens /= n
    macro_spec /= n
    pooled_sens = pooled_tp / np.clip(pooled_tp + pooled_fn, 1, None)
    pooled_spec = pooled_tn / np.clip(pooled_tn + pooled_fp, 1, None)

    return pd.DataFrame({
        "threshold": THRESHOLDS,
        "macro_sensitivity": macro_sens, "macro_specificity": macro_spec,
        "pooled_sensitivity": pooled_sens, "pooled_specificity": pooled_spec,
    })


def compute_exact_auc(pairs):
    """Exact per-pixel ROC AUC, computed directly from the cached probability
    maps -- NOT approximated from the [0.01, 0.99] threshold grid used for
    the Sensitivity/Specificity-vs-threshold curve. That grid is coarse and,
    if the model's outputs are strongly saturated (most background pixels
    well below 0.01 probability), never observes FPR anywhere near 1, which
    would make any AUC estimated by integrating only over that grid's
    observed range badly wrong (too low). sklearn's roc_auc_score instead
    uses every unique probability value as an implicit threshold, giving
    the mathematically exact AUC regardless of how saturated the outputs are.

    Returns (macro_auc, pooled_auc, per_case_aucs).
      macro_auc:  mean of per-case AUCs (each case's pixels form one ROC).
      pooled_auc: a single AUC computed on all cases' pixels pooled together.
    """
    case_aucs = []
    all_probs, all_gts = [], []
    for _, prob, gt in pairs:
        gt_b = (gt > 0).astype(np.uint8).ravel()
        p = prob.astype(np.float32).ravel()
        if gt_b.min() == gt_b.max():
            continue  # AUC undefined for a case with only one class present
        case_aucs.append(roc_auc_score(gt_b, p))
        all_probs.append(p)
        all_gts.append(gt_b)

    macro_auc = float(np.mean(case_aucs)) if case_aucs else float("nan")
    if all_gts:
        pooled_auc = float(roc_auc_score(np.concatenate(all_gts), np.concatenate(all_probs)))
    else:
        pooled_auc = float("nan")
    return macro_auc, pooled_auc, case_aucs


def youden_optimal(df, sens_col="macro_sensitivity", spec_col="macro_specificity"):
    j = df[sens_col].to_numpy() + df[spec_col].to_numpy() - 1
    idx = int(np.argmax(j))
    return df["threshold"].iloc[idx], df[sens_col].iloc[idx], df[spec_col].iloc[idx], j[idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_roots", required=True, nargs="+",
                         help="One or more prepared dataset folders, e.g. "
                              "data/Curated_BUSI_prepared data/BUSBRA_prepared")
    parser.add_argument("--model", choices=["lsam", "sam", "both"], default="both")
    parser.add_argument("--checkpoint", default=None,
                         help="Override the LSAM v2 checkpoint for ALL datasets. "
                              "Default: the single Curated-BUSI-trained checkpoint, "
                              "used zero-shot everywhere, matching Section IV-D.")
    args = parser.parse_args()

    lsam_checkpoint_path = args.checkpoint or CURATED_BUSI_LSAM_CHECKPOINT
    print("Device:", DEVICE)
    print("LSAM v2 checkpoint (used for ALL datasets, zero-shot where applicable):",
          lsam_checkpoint_path)
    if not os.path.exists(lsam_checkpoint_path):
        raise FileNotFoundError(
            f"{lsam_checkpoint_path} not found. Pass --checkpoint explicitly if your "
            f"Curated-BUSI checkpoint lives somewhere else."
        )

    models_to_run = ["lsam", "sam"] if args.model == "both" else [args.model]

    all_results = {}  # (dataset_label, model_name) -> (df, n_cases, macro_auc, yj_tau, yj_sens, yj_spec)
    summary_rows = []

    for data_root in args.data_roots:
        tag = os.path.basename(os.path.normpath(data_root))
        dataset_label = DATASET_LABELS.get(tag, tag)

        for model_name in models_to_run:
            pairs = collect_prob_maps(model_name, data_root, lsam_checkpoint_path)
            df = build_curve(pairs)
            n_cases = len(pairs)

            macro_auc, pooled_auc, case_aucs = compute_exact_auc(pairs)
            yj_tau, yj_sens, yj_spec, yj_j = youden_optimal(df)
            sens_at_05 = df.loc[df.threshold == 0.50, "macro_sensitivity"].values[0]
            spec_at_05 = df.loc[df.threshold == 0.50, "macro_specificity"].values[0]

            case_auc_arr = np.array(case_aucs)
            print(f"\n=== {dataset_label} | {model_name.upper()} (n={n_cases} cases) ===")
            print(f"  Macro-average pixel-level ROC AUC: {macro_auc:.4f} +/- {case_auc_arr.std():.4f} "
                  f"(n={len(case_aucs)} cases with both classes present)")
            print(f"  Pooled/micro pixel-level ROC AUC:  {pooled_auc:.4f}")
            print(f"  Youden's-J-optimal threshold: tau={yj_tau:.2f}  "
                  f"Sensitivity={yj_sens:.4f}  Specificity={yj_spec:.4f}  J={yj_j:.4f}")
            print(f"  (for reference) at tau=0.50: Sensitivity={sens_at_05:.4f}  "
                  f"Specificity={spec_at_05:.4f}")

            out_csv = os.path.join(OUT_DIR, f"sens_spec_curve_{tag}_{model_name}.csv")
            df.to_csv(out_csv, index=False)
            print("  Saved:", out_csv)

            all_results[(dataset_label, model_name)] = (df, n_cases, macro_auc, yj_tau, yj_sens, yj_spec)
            summary_rows.append({
                "dataset": dataset_label, "model": model_name, "n_cases": n_cases,
                "macro_auc": macro_auc, "macro_auc_sd": float(case_auc_arr.std()),
                "n_cases_with_auc": len(case_aucs), "pooled_auc": pooled_auc,
                "youden_threshold": yj_tau, "youden_sensitivity": yj_sens,
                "youden_specificity": yj_spec,
                "sensitivity_at_0.50": sens_at_05, "specificity_at_0.50": spec_at_05,
            })

    summary_csv = os.path.join(OUT_DIR, "sens_spec_summary_all_datasets.csv")
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    print("\nSaved cross-dataset summary:", summary_csv)

    # ---- Combined plot: all (dataset, model) curves together ----
    model_colors = {"lsam": "#d62728", "sam": "#1f77b4"}
    model_labels = {"lsam": "LSAM v2", "sam": "SAM (baseline)"}
    dataset_linestyles = ["-", "--", "-.", ":"]
    dataset_order = list(dict.fromkeys(
        DATASET_LABELS.get(os.path.basename(os.path.normpath(d)), os.path.basename(os.path.normpath(d)))
        for d in args.data_roots
    ))
    ls_for_dataset = {d: dataset_linestyles[i % len(dataset_linestyles)] for i, d in enumerate(dataset_order)}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for (dataset_label, model_name), (df, n_cases, macro_auc, yj_tau, yj_sens, yj_spec) in all_results.items():
        c = model_colors[model_name]
        ls = ls_for_dataset[dataset_label]
        label = f"{model_labels[model_name]}, {dataset_label} (AUC={macro_auc:.3f})"

        axes[0].plot(1 - df["macro_specificity"], df["macro_sensitivity"],
                     color=c, linestyle=ls, label=label)
        axes[0].scatter([1 - yj_spec], [yj_sens], color=c, marker="o", zorder=5, s=25)

        axes[1].plot(df["threshold"], df["macro_sensitivity"], color=c, linestyle=ls,
                     label=f"{model_labels[model_name]}, {dataset_label}: Sensitivity", alpha=0.9)
        axes[1].plot(df["threshold"], df["macro_specificity"], color=c, linestyle=ls,
                     alpha=0.45, label=f"{model_labels[model_name]}, {dataset_label}: Specificity")

    axes[0].plot([0, 1], [0, 1], color="gray", linestyle=":", linewidth=1)
    axes[0].set_xlabel("1 - Specificity (FPR)")
    axes[0].set_ylabel("Sensitivity (TPR)")
    axes[0].set_title("ROC-style: Sensitivity vs. (1 - Specificity)\n(macro-averaged per case; dots = Youden-J-optimal)")
    axes[0].legend(loc="lower right", fontsize=7)
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1)

    axes[1].axvline(0.5, color="black", alpha=0.15, linewidth=1)
    axes[1].set_xlabel("Probability threshold \u03c4")
    axes[1].set_ylabel("Metric value")
    axes[1].set_title("Sensitivity (solid/bold) & Specificity (faint) vs. threshold")
    axes[1].legend(loc="lower left", fontsize=6)
    axes[1].set_xlim(0, 1); axes[1].set_ylim(0, 1)

    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "sensitivity_specificity_curves_all_datasets.png")
    plt.savefig(out_png, dpi=150)
    print("Saved combined plot:", out_png)


if __name__ == "__main__":
    main()
