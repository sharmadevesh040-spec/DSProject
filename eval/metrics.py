"""Shared classification metrics, calibration diagnostics, and plotting helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins.

    Args:
        y_true: Binary ground-truth labels (0 or 1).
        y_prob: Predicted probabilities for class 1 in ``[0, 1]``.
        n_bins: Number of equal-width probability bins.

    Returns:
        Scalar Expected Calibration Error in ``[0, 1]``.
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute full binary evaluation metrics required across project phases.

    Args:
        y_true: Binary ground-truth array (0 = authentic, 1 = synthetic/manipulated).
        y_prob: Predicted positive-class probabilities in ``[0, 1]``.
        threshold: Decision boundary applied to ``y_prob``.

    Returns:
        Dictionary with accuracy, precision, recall, F1, ROC-AUC, ECE,
        and confusion matrix counts.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    has_both_classes = len(np.unique(y_true)) == 2
    auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else None

    return {
        "n_samples": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "roc_auc": round(auc, 6) if auc is not None else None,
        "ece": round(compute_ece(y_true, y_prob, n_bins=10), 6),
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def save_confusion_matrix_plot(
    cm_matrix: list[list[int]] | np.ndarray,
    output_path: str | Path,
    class_names: tuple[str, str] = ("Authentic (0)", "Synthetic (1)"),
    title: str = "Confusion Matrix",
) -> Path:
    """Save a readable heatmap plot of a 2x2 confusion matrix."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(cm_matrix)

    fig, ax = plt.subplots(figsize=(5, 4), dpi=140)
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks([0, 1], labels=class_names)
    ax.set_yticks([0, 1], labels=class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            color = "white" if arr[i, j] > thresh else "black"
            ax.text(j, i, f"{arr[i, j]}", ha="center", va="center", color=color, fontsize=11)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def save_roc_and_calibration_plot(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: str | Path,
    title_prefix: str = "CLIP Baseline (CIFAKE)",
) -> Path:
    """Save side-by-side ROC curve and reliability (calibration) plot."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=140)

    # Left: ROC curve
    ax_roc = axes[0]
    if len(np.unique(y_true)) == 2:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"ROC (AUC = {auc:.4f})")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"{title_prefix} — ROC Curve")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.25)

    # Right: Reliability diagram (calibration)
    ax_cal = axes[1]
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    ece = compute_ece(y_true, y_prob, n_bins=10)
    ax_cal.plot(prob_pred, prob_true, marker="o", linewidth=2, label=f"Model (ECE = {ece:.4f})")
    ax_cal.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfectly calibrated")
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Fraction of Positives")
    ax_cal.set_title(f"{title_prefix} — Calibration")
    ax_cal.legend(loc="upper left")
    ax_cal.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def save_metrics_json(metrics: dict[str, Any], output_path: str | Path) -> Path:
    """Write evaluation metrics dictionary to formatted JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    return out
