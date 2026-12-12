from __future__ import annotations

from typing import Literal

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score

METRICS: tuple[str, ...] = ("f1", "precision", "recall", "fpr", "roc_auc", "mcc")
ThresholdRule = Literal["ge", "gt"]


def binarize(prob: np.ndarray, threshold: float = 0.5, rule: ThresholdRule = "ge") -> np.ndarray:
    prob = np.asarray(prob, dtype=float)
    return (prob >= threshold if rule == "ge" else prob > threshold).astype(np.int8)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, *, threshold: float = 0.5,
                    rule: ThresholdRule = "ge") -> dict[str, float]:
    y_true = np.asarray(y_true).astype(np.int8)
    y_pred = binarize(y_prob, threshold, rule)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        auc = float("nan")
    return {
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "roc_auc": auc,
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


EXTRA_METRICS: tuple[str, ...] = ("pr_auc", "tpr_at_fpr_1pct")


def tpr_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01) -> float:
    from sklearn.metrics import roc_curve

    y_true = np.asarray(y_true).astype(np.int8)
    if y_true.min() == y_true.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, np.asarray(y_prob, dtype=float))
    ok = fpr <= max_fpr + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def compute_metrics_ext(y_true: np.ndarray, y_prob: np.ndarray, *, threshold: float = 0.5,
                        rule: ThresholdRule = "ge") -> dict[str, float]:
    from sklearn.metrics import average_precision_score

    out = compute_metrics(y_true, y_prob, threshold=threshold, rule=rule)
    y = np.asarray(y_true).astype(np.int8)
    two_classes = y.min() != y.max()
    out["pr_auc"] = float(average_precision_score(y, y_prob)) if two_classes else float("nan")
    out["tpr_at_fpr_1pct"] = tpr_at_fpr(y, y_prob, 0.01)
    return out
