"""Two-class classification metrics (Real=0, Fake=1) and diagnostic plot generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _to_two_class_logits(logits: torch.Tensor | np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(logits) if isinstance(logits, np.ndarray) else logits.detach().cpu()
    tensor = tensor.to(torch.float32)
    if tensor.ndim != 2 or tensor.shape[1] != 2:
        raise ValueError(
            f"Expected two-class logits of shape (N, 2) for Real=0/Fake=1, got {tuple(tensor.shape)}"
        )
    return tensor


def logits_to_probabilities(logits: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert raw two-class logits ``(N, 2)`` into softmax P(Fake=1) probabilities."""
    tensor = _to_two_class_logits(logits)
    probs = torch.softmax(tensor, dim=-1)[:, 1]
    return probs.numpy()


def logits_to_predictions(logits: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert raw two-class logits ``(N, 2)`` into class predictions via argmax."""
    tensor = _to_two_class_logits(logits)
    preds = torch.argmax(tensor, dim=-1)
    return preds.to(torch.int64).numpy()


def compute_binary_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob_fake: Sequence[float] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, and confusion matrix for Real=0/Fake=1."""
    y_true_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_prob_arr = np.asarray(y_prob_fake, dtype=np.float64).reshape(-1)

    if len(y_true_arr) == 0:
        raise ValueError("Cannot compute metrics on an empty sample array.")
    if len(y_true_arr) != len(y_prob_arr):
        raise ValueError(
            f"Length mismatch: y_true ({len(y_true_arr)}) != y_prob_fake ({len(y_prob_arr)})"
        )
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")

    if y_pred is not None:
        y_pred_arr = np.asarray(y_pred, dtype=np.int64).reshape(-1)
        if len(y_pred_arr) != len(y_true_arr):
            raise ValueError(
                f"Length mismatch: y_true ({len(y_true_arr)}) != y_pred ({len(y_pred_arr)})"
            )
    else:
        y_pred_arr = (y_prob_arr >= threshold).astype(np.int64)

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    unique_classes = np.unique(y_true_arr)
    if len(unique_classes) == 2:
        roc_auc: float | None = float(roc_auc_score(y_true_arr, y_prob_arr))
    else:
        roc_auc = None

    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    return {
        "num_samples": int(len(y_true_arr)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "roc_auc": roc_auc,
        "specificity": specificity,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": cm.tolist(),
    }


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]] | np.ndarray,
    output_path: str | Path,
    class_names: tuple[str, str] = ("Real (0)", "Fake (1)"),
    title: str = "Confusion Matrix",
) -> Path:
    """Save an annotated 2x2 confusion matrix figure."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0.0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                f"{cm_arr[i, j]}",
                ha="center",
                va="center",
                color="white" if cm_arr[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def plot_roc_curve(
    y_true: Sequence[int] | np.ndarray,
    y_prob_fake: Sequence[float] | np.ndarray,
    output_path: str | Path,
    roc_auc: float | None = None,
    title: str = "Receiver Operating Characteristic (ROC)",
) -> Path:
    """Save ROC curve PNG; gracefully annotates if only one class is present."""
    y_true_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_prob_arr = np.asarray(y_prob_fake, dtype=np.float64).reshape(-1)
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    if len(np.unique(y_true_arr)) == 2:
        fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr, pos_label=1)
        auc_val = float(roc_auc_score(y_true_arr, y_prob_arr)) if roc_auc is None else float(roc_auc)
        ax.plot(fpr, tpr, linewidth=2.0, label=f"ROC Curve (AUC = {auc_val:.4f})")
        ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.0, color="gray", label="Random")
        ax.legend(loc="lower right")
    else:
        ax.text(
            0.5,
            0.5,
            "ROC curve undefined: only one class present in evaluation batch.",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target


def plot_training_curves(
    history: Sequence[Mapping[str, Any]],
    output_path: str | Path,
) -> Path:
    """Plot training/validation loss and validation performance curves across epochs."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]
    train_acc = [float(row["train_accuracy"]) for row in history]
    val_acc = [float(row["val_accuracy"]) for row in history]
    val_auc = [row.get("val_roc_auc") for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_acc, marker="o", label="Train Accuracy")
    axes[1].plot(epochs, val_acc, marker="s", label="Val Accuracy")
    valid_auc_pts = [(ep, val) for ep, val in zip(epochs, val_auc) if val is not None]
    if valid_auc_pts:
        axes[1].plot(
            [p[0] for p in valid_auc_pts],
            [float(p[1]) for p in valid_auc_pts],
            marker="^",
            label="Val ROC-AUC",
        )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Accuracy & ROC-AUC")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(target, dpi=150)
    plt.close(fig)
    return target
