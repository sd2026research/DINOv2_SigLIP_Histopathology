import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def safe_auc(labels: np.ndarray, probs: np.ndarray) -> float:

    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / np.clip(probs.sum(axis=1, keepdims=True), 1e-12, None)
    try:
        return float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except ValueError:
        return 0.0

class WarmupCosineScheduler:

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_epochs: int, total_epochs: int, min_lr: float = 1e-7):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]

    def step(self, epoch: int):
        if epoch < self.warmup_epochs:
            scale = (epoch + 1) / max(self.warmup_epochs, 1)
        else:
            progress = (epoch - self.warmup_epochs) / max(self.total_epochs - self.warmup_epochs, 1)
            scale = 0.5 * (1.0 + np.cos(np.pi * progress))

        for g, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            g["lr"] = max(self.min_lr, base_lr * scale)

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scaler: Optional[torch.cuda.amp.GradScaler],
    device: str,
    grad_clip: float = 1.0,
    use_amp: bool = True,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        amp_enabled = use_amp and device.startswith("cuda")

        with torch.amp.autocast("cuda", enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += float(loss.item()) * images.size(0)
        preds = logits.argmax(dim=1)
        all_preds.extend(preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())

    avg_loss = total_loss / max(len(all_labels), 1)
    acc = float(accuracy_score(all_labels, all_preds))
    return avg_loss, acc

@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    all_labels, all_preds, all_probs = [], [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)

        total_loss += float(loss.item()) * images.size(0)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    y_true = np.asarray(all_labels)
    y_pred = np.asarray(all_preds)
    y_probs = np.asarray(all_probs)

    return {
        "loss": total_loss / max(len(y_true), 1),
        "acc": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "auc": safe_auc(y_true, y_probs),
    }

def plot_training_curves(history: Dict[str, List[float]], best_epoch: int, save_path: Path, title: str):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train", color="#1f77b4")
    axes[0].plot(epochs, history["val_loss"], label="Val", color="#d62728")
    axes[0].axvline(best_epoch, linestyle="--", color="#2ca02c", label=f"Best (epoch {best_epoch})")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train", color="#1f77b4")
    axes[1].plot(epochs, history["val_acc"], label="Val", color="#d62728")
    axes[1].axvline(best_epoch, linestyle="--", color="#2ca02c", label=f"Best (epoch {best_epoch})")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history["val_auc"], label="Val AUC", color="#d62728")
    axes[2].axvline(best_epoch, linestyle="--", color="#2ca02c", label=f"Best (epoch {best_epoch})")
    axes[2].set_title("Validation Macro AUC")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.suptitle(title, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def fit_model(
    model: nn.Module,
    loaders: Dict[str, DataLoader],
    epochs: int = 20,
    backbone_lr: float = 4.62e-5,
    head_lr: float = 2.66e-4,
    weight_decay: float = 3.51e-4,
    label_smoothing: float = 0.129,
    warmup_epochs: int = 3,
    patience: int = 12,
    grad_clip: float = 1.0,
    use_amp: bool = True,
    device: str = "cuda",
    checkpoint_path: Optional[Path] = None,
    curves_path: Optional[Path] = None,
    title: str = "Training Curves",
) -> Tuple[nn.Module, Dict[str, List[float]], int]:
    model.to(device)
    param_groups = model.get_parameter_groups(backbone_lr=backbone_lr, head_lr=head_lr)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=warmup_epochs, total_epochs=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.startswith("cuda")) else None

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_f1": [],
        "val_auc": [],
    }

    best_auc = -1.0
    best_epoch = 1
    best_state = None
    no_improve = 0
    t_start = time.perf_counter()

    for epoch in range(epochs):
        scheduler.step(epoch)
        tr_loss, tr_acc = train_one_epoch(
            model, loaders["train"], optimizer, criterion, scaler, device, grad_clip=grad_clip, use_amp=use_amp
        )
        val_metrics = validate_one_epoch(model, loaders["val"], criterion, device)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["acc"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auc"].append(val_metrics["auc"])

        print(
            f"Epoch {epoch + 1:02d}/{epochs:02d} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} | "
            f"Val Loss: {val_metrics['loss']:.4f} Acc: {val_metrics['acc']:.4f} "
            f"F1: {val_metrics['f1']:.4f} AUC: {val_metrics['auc']:.5f}"
        )

        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "epoch": best_epoch,
                    "val_auc": best_auc,
                    "model_state_dict": best_state,
                    "history": history,
                }, checkpoint_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch + 1} (best epoch: {best_epoch}, val_auc: {best_auc:.5f})")
                break

    training_time_min = float((time.perf_counter() - t_start) / 60.0)
    model._last_training_time_min = training_time_min

    if best_state is not None:
        model.load_state_dict(best_state)

    if curves_path is not None:
        plot_training_curves(history, best_epoch, curves_path, title=title)
        hist_json = curves_path.with_suffix(".json")
        with open(hist_json, "w", encoding="utf-8") as f:
            json.dump({
                "best_epoch": best_epoch,
                "best_val_auc": best_auc,
                "training_time_min": round(training_time_min, 2),
                "history": history,
            }, f, indent=2)

    return model, history, best_epoch
