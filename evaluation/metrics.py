from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

SHORT_CLASSES = ["LUAD", "LSCC", "Non-M"]
DISPLAY_CLASSES = ["Adenocarcinoma", "Squamous Cell", "Non-Malignant"]
CLASS_COLORS = ["#E63946", "#1E88E5", "#2E7D32"]

@torch.no_grad()
def run_inference(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    model.to(device)

    labels_list, preds_list, probs_list, logits_list = [], [], [], []
    for images, labels in dataloader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        labels_list.append(labels.cpu().numpy())
        preds_list.append(preds.cpu().numpy())
        probs_list.append(probs.cpu().numpy())
        logits_list.append(logits.cpu().numpy())

    return (
        np.concatenate(labels_list, axis=0),
        np.concatenate(preds_list, axis=0),
        np.concatenate(probs_list, axis=0),
        np.concatenate(logits_list, axis=0),
    )

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    num_classes: int = 3,
) -> Dict:
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_cls, r_cls, f1_cls, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(num_classes)), zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    specificities = []
    total = cm.sum()
    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        specificities.append(float(tn / max(tn + fp, 1)))

    auc_per_class = [
        float(roc_auc_score((y_true == i).astype(int), y_probs[:, i]))
        for i in range(num_classes)
    ]
    auc_macro = float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro"))

    return {
        "accuracy": acc,
        "auc_macro": auc_macro,
        "auc_per_class": auc_per_class,
        "f1_macro": float(f1_macro),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "specificity_macro": float(np.mean(specificities)),
        "specificity_per_class": specificities,
        "precision_per_class": p_cls.tolist(),
        "recall_per_class": r_cls.tolist(),
        "f1_per_class": f1_cls.tolist(),
        "support_per_class": support.tolist(),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "confusion_matrix": cm.tolist(),
    }

def compute_calibration_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    confidences = y_probs.max(axis=1)
    predictions = y_probs.argmax(axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n = len(y_true)

    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            bin_acc = float(accuracies[mask].mean())
            bin_conf = float(confidences[mask].mean())
            gap = abs(bin_acc - bin_conf)
            ece += (np.sum(mask) / max(n, 1)) * gap
            mce = max(mce, gap)

    num_classes = y_probs.shape[1]
    one_hot = np.eye(num_classes)[y_true]
    brier = float(np.mean(np.sum((y_probs - one_hot) ** 2, axis=1)))

    return {"ece": float(ece), "mce": float(mce), "brier_score": brier}

def fit_temperature_scaling(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    temp, _ = fit_temperature_scaling_with_status(val_logits, val_labels)
    return temp

def fit_temperature_scaling_with_status(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    max_iter: int = 100,
) -> Tuple[float, bool]:
    """Fit a strictly positive temperature T > 0 on validation logits (Guo et al., 2017).

    Returns (temperature, converged). If LBFGS diverges or produces a non-finite
    or degenerate temperature, returns converged=False.
    """
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.long)
    log_temp = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.LBFGS([log_temp], lr=0.01, max_iter=max_iter)

    init_loss = float(F.cross_entropy(logits_t, labels_t).item())

    def closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp.clamp(-5.0, 5.0))
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    raw_log_t = float(log_temp.detach().item())
    if not np.isfinite(raw_log_t):
        return 1.0, False

    temp = float(torch.exp(log_temp.detach().clamp(-5.0, 5.0)).item())
    final_loss = float(F.cross_entropy(logits_t / temp, labels_t).item())
    converged = bool(np.isfinite(final_loss) and final_loss <= init_loss + 1e-6 and 0.01 <= temp <= 100.0)
    return temp, converged

def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = torch.tensor(logits / max(temperature, 1e-6), dtype=torch.float32)
    return F.softmax(scaled, dim=1).numpy()

def plot_confusion_matrix(cm: np.ndarray, save_path: Path, title: str):
    cm_norm = cm.astype(np.float64) / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]:,}\n({100.0 * cm_norm[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=SHORT_CLASSES,
        yticklabels=SHORT_CLASSES,
        vmin=0.0,
        vmax=1.0,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_roc_curves(y_true: np.ndarray, y_probs: np.ndarray, save_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, (cls_name, color) in enumerate(zip(SHORT_CLASSES, CLASS_COLORS)):
        fpr, tpr, _ = roc_curve((y_true == i).astype(int), y_probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{cls_name} (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_pr_curves(y_true: np.ndarray, y_probs: np.ndarray, save_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, (cls_name, color) in enumerate(zip(SHORT_CLASSES, CLASS_COLORS)):
        y_bin = (y_true == i).astype(int)
        prec, rec, _ = precision_recall_curve(y_bin, y_probs[:, i])
        ap = average_precision_score(y_bin, y_probs[:, i])
        ax.plot(rec, prec, color=color, lw=2, label=f"{cls_name} (AP = {ap:.4f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_confidence_distribution(y_true: np.ndarray, y_probs: np.ndarray, save_path: Path, title: str):
    confidences = y_probs.max(axis=1)
    preds = y_probs.argmax(axis=1)
    correct = preds == y_true

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.linspace(0.0, 1.0, 21)

    axes[0].hist(confidences[correct], bins=bins, alpha=0.75, color="#2A9D8F", label=f"Correct (n={correct.sum()})")
    axes[0].hist(confidences[~correct], bins=bins, alpha=0.75, color="#E63946", label=f"Incorrect (n={(~correct).sum()})")
    axes[0].axvline(confidences.mean(), color="black", linestyle="--", label=f"Mean conf = {confidences.mean():.3f}")
    axes[0].set_title("Correct vs Incorrect")
    axes[0].set_xlabel("Predicted Confidence")
    axes[0].set_ylabel("Sample Count")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for i, (cls_name, color) in enumerate(zip(DISPLAY_CLASSES, CLASS_COLORS)):
        mask = preds == i
        axes[1].hist(confidences[mask], bins=bins, alpha=0.6, color=color, label=f"{cls_name} (n={mask.sum()})")
    axes[1].set_title("Per-Class Breakdown")
    axes[1].set_xlabel("Predicted Confidence")
    axes[1].set_ylabel("Sample Count")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(title, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def plot_reliability_diagram(y_true: np.ndarray, y_probs: np.ndarray, save_path: Path, title: str, n_bins: int = 10):
    confidences = y_probs.max(axis=1)
    preds = y_probs.argmax(axis=1)
    accuracies = (preds == y_true).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    bin_accs = np.zeros(n_bins)

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        mask = (confidences >= low) & (confidences <= high) if i == 0 else (confidences > low) & (confidences <= high)
        if np.any(mask):
            bin_accs[i] = accuracies[mask].mean()

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.bar(bin_centers, bin_accs, width=1.0 / n_bins, edgecolor="black", alpha=0.7, color="#457B9D", label="Model")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
