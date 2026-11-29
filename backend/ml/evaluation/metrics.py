"""AudioTruth - Comprehensive Evaluation Metrics Module.

Computes:
  1. Equal Error Rate (EER) with threshold interpolation.
  2. ROC-AUC (Area Under Receiver Operating Characteristic Curve).
  3. Minimum Detection Cost Function (minDCF) under ASVspoof / NIST SRE protocols.
  4. Accuracy at fixed operating threshold and EER threshold.
  5. Expected Calibration Error (ECE) with reliability diagram binning.
  6. Brier Score Loss.
"""

from typing import Any, Dict, Optional, Tuple
import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score, brier_score_loss, accuracy_score


def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> Tuple[float, float]:
    """
    Computes Equal Error Rate (EER) where False Acceptance Rate (FAR) == False Rejection Rate (FRR).
    Returns (eer, eer_threshold).
    """
    if len(np.unique(y_true)) < 2:
        return 0.5, 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr
    diffs = np.abs(fpr - fnr)
    idx = int(np.nanargmin(diffs))

    # Linear interpolation around the crossing point for precision
    if idx < len(fpr) - 1 and (fpr[idx + 1] - fpr[idx]) > 0:
        x1, x2 = fpr[idx], fpr[idx + 1]
        y1, y2 = fnr[idx], fnr[idx + 1]
        t1, t2 = thresholds[idx], thresholds[idx + 1]
        # Intersection of line segment (x1, y1)-(x2, y2) with y = x
        denom = (x2 - x1) - (y2 - y1)
        if abs(denom) > 1e-12:
            alpha = (y1 - x1) / denom
            alpha = np.clip(alpha, 0.0, 1.0)
            eer = float(x1 + alpha * (x2 - x1))
            eer_threshold = float(t1 + alpha * (t2 - t1))
        else:
            eer = float((fpr[idx] + fnr[idx]) / 2.0)
            eer_threshold = float(thresholds[idx])
    else:
        eer = float((fpr[idx] + fnr[idx]) / 2.0)
        eer_threshold = float(thresholds[idx])

    return float(np.clip(eer, 0.0, 1.0)), float(eer_threshold)


def compute_min_dcf(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    p_target: float = 0.05,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> Tuple[float, float]:
    """
    Computes Normalized Minimum Detection Cost Function (minDCF).
    Standard ASVspoof / NIST SRE evaluation metric.
    
    DCF(theta) = c_miss * p_target * P_miss(theta) + c_fa * (1 - p_target) * P_fa(theta)
    DCF_default = min(c_miss * p_target, c_fa * (1 - p_target))
    minDCF = min_theta DCF(theta) / DCF_default
    """
    if len(np.unique(y_true)) < 2:
        return 1.0, 0.5

    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr

    dcf_costs = c_miss * p_target * fnr + c_fa * (1.0 - p_target) * fpr
    dcf_default = min(c_miss * p_target, c_fa * (1.0 - p_target))

    if dcf_default <= 0:
        return 1.0, 0.5

    norm_dcf = dcf_costs / dcf_default
    min_idx = int(np.nanargmin(norm_dcf))
    return float(norm_dcf[min_idx]), float(thresholds[min_idx])


def compute_ece(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    n_bins: int = 10,
) -> float:
    """
    Computes Expected Calibration Error (ECE) across uniform confidence bins.
    Measures the alignment between predicted probabilities and actual empirical accuracy.
    """
    if len(y_true) == 0:
        return 0.0

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)

    # For binary classification, confidence is max(p, 1-p), and accuracy is whether prediction matched
    confidences = np.maximum(y_probs, 1.0 - y_probs)
    predictions = (y_probs >= 0.5).astype(int)
    accuracies = (predictions == y_true).astype(float)

    for i in range(n_bins):
        bin_mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        bin_size = np.sum(bin_mask)
        if bin_size > 0:
            bin_acc = np.mean(accuracies[bin_mask])
            bin_conf = np.mean(confidences[bin_mask])
            ece += (bin_size / total_samples) * abs(bin_acc - bin_conf)

    return float(ece)


def compute_all_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    fixed_threshold: float = 0.50,
    p_target: float = 0.05,
) -> Dict[str, Any]:
    """
    Evaluates complete suite of classification, calibration, and cost metrics.
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_probs = np.asarray(y_probs, dtype=np.float64)

    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        return {
            "sample_count": len(y_true),
            "eer": 0.5,
            "eer_threshold": 0.5,
            "roc_auc": 0.5,
            "min_dcf": 1.0,
            "min_dcf_threshold": 0.5,
            "fixed_threshold": fixed_threshold,
            "accuracy_at_fixed": 0.5,
            "accuracy_at_eer": 0.5,
            "brier_score": 0.25,
            "ece": 0.0,
        }

    eer, eer_thresh = compute_eer(y_true, y_probs)
    min_dcf, dcf_thresh = compute_min_dcf(y_true, y_probs, p_target=p_target)
    
    try:
        auc = float(roc_auc_score(y_true, y_probs))
    except Exception:
        auc = 0.5

    brier = float(brier_score_loss(y_true, y_probs))
    ece = compute_ece(y_true, y_probs, n_bins=10)

    # Accuracies
    preds_fixed = (y_probs >= fixed_threshold).astype(int)
    acc_fixed = float(accuracy_score(y_true, preds_fixed))

    preds_eer = (y_probs >= eer_thresh).astype(int)
    acc_eer = float(accuracy_score(y_true, preds_eer))

    return {
        "sample_count": int(len(y_true)),
        "eer": float(round(eer, 4)),
        "eer_threshold": float(round(eer_thresh, 4)),
        "roc_auc": float(round(auc, 4)),
        "min_dcf": float(round(min_dcf, 4)),
        "min_dcf_threshold": float(round(dcf_thresh, 4)),
        "fixed_threshold": float(fixed_threshold),
        "accuracy_at_fixed": float(round(acc_fixed, 4)),
        "accuracy_at_eer": float(round(acc_eer, 4)),
        "brier_score": float(round(brier, 4)),
        "ece": float(round(ece, 4)),
    }
