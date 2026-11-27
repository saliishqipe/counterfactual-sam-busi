"""
confusion_metrics.py

Pixel-level confusion-matrix metrics for binary segmentation masks.
Drop this file into conterfactual_lsam/ alongside compute_iou.py.

Definitions (pred and gt are binary masks, same shape):
    TP = pred & gt
    FP = pred & ~gt
    FN = ~pred & gt
    TN = ~pred & ~gt

    Precision            = TP / (TP + FP)
    Recall / Sensitivity  = TP / (TP + FN)
    Specificity           = TN / (TN + FP)

    FPR_pixelwise  = FP / (FP + TN)         # = 1 - Specificity. Near 0 for
                                             # lesion segmentation since the
                                             # background dominates the image.
                                             # Rarely the "FP ratio" meant in
                                             # segmentation papers.
    FP_ratio       = FP / (TP + FN)         # over-segmentation relative to
                                             # lesion size -- RECOMMENDED as
                                             # the "FP ratio" for the paper.
    FN_ratio       = FN / (TP + FN)         # under-segmentation relative to
                                             # lesion size. Note this is
                                             # algebraically = 1 - Recall,
                                             # so it's not independent info,
                                             # but it's conventional to report
                                             # both in this literature.

All ratios return np.nan if their denominator is 0 (e.g. an empty
ground-truth mask), matching the existing evaluate_*.py convention of
excluding non-finite cases from the aggregate.
"""
import numpy as np


def compute_confusion_metrics(pred, gt):
    """
    pred, gt: 2D numpy arrays (any nonzero value = positive class).
    Returns a dict of ints (TP/FP/FN/TN) and floats (the ratios).
    """
    pred = (pred > 0)
    gt = (gt > 0)

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())
    tn = int(np.logical_and(~pred, ~gt).sum())

    def safe_div(a, b):
        return float(a) / b if b > 0 else np.nan

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)          # sensitivity
    specificity = safe_div(tn, tn + fp)
    fpr_pixelwise = safe_div(fp, fp + tn)
    fp_ratio = safe_div(fp, tp + fn)         # lesion-relative, recommended
    fn_ratio = safe_div(fn, tp + fn)         # lesion-relative, = 1 - recall

    return {
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "FPR_pixelwise": fpr_pixelwise,
        "FP_ratio": fp_ratio,
        "FN_ratio": fn_ratio,
    }
