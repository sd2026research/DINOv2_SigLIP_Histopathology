"""Train and evaluate CNN / pathology foundation model baselines (ResNet-50, Phikon, UNI).

Follows Section 3.7 (Table 11): identical WSI-level split, preprocessing,
shared ClassificationHead, AdamW, cosine LR schedule, and early stopping.
"""

import argparse
import json
from pathlib import Path

import torch

from config import cfg
from data.dataset import get_dataloaders
from evaluation.metrics import (
    compute_calibration_metrics,
    compute_classification_metrics,
    run_inference,
)
from models.benchmark_models import BENCHMARK_SPECS, BenchmarkClassifier
from utils.trainer import fit_model, set_seed


def parse_args():
    p = argparse.ArgumentParser(description="Train benchmark baseline (ResNet-50, Phikon, UNI)")
    p.add_argument("--model", required=True, choices=list(BENCHMARK_SPECS.keys()))
    p.add_argument("--data_dir", required=True, help="Root dataset directory with train/val/test")
    p.add_argument("--finetune_strategy", default="partial", choices=["frozen", "partial", "full"])
    p.add_argument("--n_blocks", type=int, default=-1, help="-1 uses paper default for the model")
    p.add_argument("--epochs", type=int, default=cfg.training.epochs)
    p.add_argument("--batch_size", type=int, default=cfg.training.batch_size)
    p.add_argument("--backbone_lr", type=float, default=cfg.training.backbone_lr)
    p.add_argument("--head_lr", type=float, default=cfg.training.head_lr)
    p.add_argument("--weight_decay", type=float, default=cfg.training.weight_decay)
    p.add_argument("--dropout_rate", type=float, default=cfg.training.dropout_rate)
    p.add_argument("--label_smoothing", type=float, default=cfg.training.label_smoothing)
    p.add_argument("--patience", type=int, default=cfg.training.early_stopping_patience)
    p.add_argument("--warmup", type=int, default=cfg.training.warmup_epochs)
    p.add_argument("--num_workers", type=int, default=cfg.data.num_workers)
    p.add_argument("--seed", type=int, default=cfg.training.seed)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint_dir", default="checkpoints/benchmarks")
    p.add_argument("--results_dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.results_dir or f"results/benchmarks/{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint_dir) / f"{args.model}_best.pth"
    curves_path = out_dir / f"{args.model}_training_curves.png"

    # Use ImageNet normalization (matching DINOv2) for ResNet-50, Phikon, and UNI.
    loaders = get_dataloaders(
        data_dir=args.data_dir,
        model_family="dinov2",
        image_size=cfg.data.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = BenchmarkClassifier(
        model_name=args.model,
        num_classes=cfg.data.num_classes,
        hidden_dim=cfg.model.hidden_dim,
        dropout_rate=args.dropout_rate,
        finetune_strategy=args.finetune_strategy,
        unfreeze_last_n_blocks=args.n_blocks,
        pretrained=True,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[{args.model}] Total params: {total_params / 1e6:.2f}M | Trainable: {trainable_params / 1e6:.2f}M")

    fit_model(
        model=model,
        loaders=loaders,
        epochs=args.epochs,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        warmup_epochs=args.warmup,
        patience=args.patience,
        grad_clip=cfg.training.grad_clip,
        use_amp=cfg.training.use_amp,
        device=args.device,
        checkpoint_path=ckpt_path,
        curves_path=curves_path,
        title=f"{args.model.upper()} Training Curves",
    )

    y_true, y_pred, y_probs, _ = run_inference(model, loaders["test"], device=args.device)
    cls_m = compute_classification_metrics(y_true, y_pred, y_probs, num_classes=cfg.data.num_classes)
    cal_m = compute_calibration_metrics(y_true, y_probs, n_bins=cfg.evaluation.n_calibration_bins)

    summary = {
        "model": args.model,
        "total_params_m": total_params / 1e6,
        "trainable_params_m": trainable_params / 1e6,
        "training_time_min": round(float(getattr(model, "_last_training_time_min", 0.0)), 2),
        "classification": cls_m,
        "calibration": cal_m,
    }
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"\n{args.model.upper()} | Acc: {100 * cls_m['accuracy']:.2f}% | "
        f"Macro-AUC: {100 * cls_m['auc_macro']:.2f}% | "
        f"Macro-F1: {100 * cls_m['f1_macro']:.2f}%"
    )
    print(f"Saved results to: {out_dir}")


if __name__ == "__main__":
    main()
