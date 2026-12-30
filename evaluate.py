import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import cfg
from data.dataset import get_dataloaders
from evaluation.metrics import (
    apply_temperature,
    compute_calibration_metrics,
    compute_classification_metrics,
    fit_temperature_scaling_with_status,
    plot_confidence_distribution,
    plot_confusion_matrix,
    plot_pr_curves,
    plot_reliability_diagram,
    plot_roc_curves,
    run_inference,
)
from models import build_baseline_model

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate baseline DINOv2 or SigLIP model")
    p.add_argument("--model", required=True, choices=["dinov2", "siglip"])
    p.add_argument("--checkpoint", required=True, help="Path to trained model checkpoint")
    p.add_argument("--data_dir", required=True, help="Root dataset directory")
    p.add_argument("--n_blocks", type=int, default=cfg.model.unfreeze_last_n_blocks)
    p.add_argument("--batch_size", type=int, default=cfg.training.batch_size)
    p.add_argument("--num_workers", type=int, default=cfg.data.num_workers)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results_dir", default=None)
    p.add_argument("--temp_scale", action="store_true", help="Fit temperature scaling on val set")
    return p.parse_args()

def main():
    args = parse_args()
    out_dir = Path(args.results_dir or f"results/baseline/{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)

    loaders = get_dataloaders(
        data_dir=args.data_dir,
        model_family=args.model,
        image_size=cfg.data.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_weighted_sampler=False,
    )

    model = build_baseline_model(
        model_family=args.model,
        num_classes=cfg.data.num_classes,
        hidden_dim=cfg.model.hidden_dim,
        dropout_rate=cfg.model.dropout_rate,
        finetune_strategy="partial",
        unfreeze_last_n_blocks=args.n_blocks,
        pretrained=False,
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)

    y_true, y_pred, y_probs, y_logits = run_inference(model, loaders["test"], device=args.device)
    cls_metrics = compute_classification_metrics(y_true, y_pred, y_probs, num_classes=cfg.data.num_classes)
    cal_metrics = compute_calibration_metrics(y_true, y_probs, n_bins=cfg.evaluation.n_calibration_bins)

    temperature = 1.0
    temp_converged = False
    cal_scaled = None
    if args.temp_scale:
        val_true, _, _, val_logits = run_inference(model, loaders["val"], device=args.device)
        temperature, temp_converged = fit_temperature_scaling_with_status(val_logits, val_true)
        probs_scaled = apply_temperature(y_logits, temperature)
        cal_scaled = compute_calibration_metrics(y_true, probs_scaled, n_bins=cfg.evaluation.n_calibration_bins)
        plot_reliability_diagram(
            y_true, probs_scaled, out_dir / "reliability_temp_scaled.png",
            title=f"{args.model.upper()} Reliability (Temp Scaled T={temperature:.3f})",
        )

    summary = {
        "model": args.model,
        "classification": cls_metrics,
        "calibration": cal_metrics,
        "temperature": temperature,
        "temperature_converged": temp_converged,
        "calibration_temp_scaled": cal_scaled,
    }
    with open(out_dir / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    np.savez(
        out_dir / "test_predictions.npz",
        y_true=y_true,
        y_pred=y_pred,
        y_probs=y_probs,
        y_logits=y_logits,
    )

    cm = np.array(cls_metrics["confusion_matrix"])
    plot_confusion_matrix(cm, out_dir / "confusion_matrix.png", f"{args.model.upper()} Baseline Confusion Matrix")
    plot_roc_curves(y_true, y_probs, out_dir / "roc_curves.png", f"{args.model.upper()} Baseline ROC Curves")
    plot_pr_curves(y_true, y_probs, out_dir / "pr_curves.png", f"{args.model.upper()} Baseline PR Curves")
    plot_confidence_distribution(y_true, y_probs, out_dir / "confidence_distribution.png", f"{args.model.upper()} Confidence Distribution")
    plot_reliability_diagram(y_true, y_probs, out_dir / "reliability_diagram.png", f"{args.model.upper()} Reliability Diagram")

    print("\n" + "=" * 60)
    print(f"Test Evaluation Complete ({args.model.upper()})")
    print(f"Accuracy    : {100 * cls_metrics['accuracy']:.2f}%")
    print(f"Macro AUC   : {100 * cls_metrics['auc_macro']:.2f}%")
    print(f"Macro F1    : {100 * cls_metrics['f1_macro']:.2f}%")
    print(f"Precision   : {100 * cls_metrics['precision_macro']:.2f}%")
    print(f"Recall      : {100 * cls_metrics['recall_macro']:.2f}%")
    print(f"Specificity : {100 * cls_metrics['specificity_macro']:.2f}%")
    print(f"ECE / MCE / Brier : {cal_metrics['ece']:.3f} / {cal_metrics['mce']:.3f} / {cal_metrics['brier_score']:.3f}")
    print(f"Saved results to  : {out_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
