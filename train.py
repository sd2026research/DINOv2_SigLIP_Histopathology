import argparse
import json
from pathlib import Path

import torch

from config import cfg
from data.dataset import get_dataloaders, verify_dataset_split
from models import build_baseline_model
from utils.trainer import fit_model, set_seed

def parse_args():
    p = argparse.ArgumentParser(description="Train baseline DINOv2 or SigLIP model")
    p.add_argument("--model", required=True, choices=["dinov2", "siglip"])
    p.add_argument("--data_dir", required=True, help="Root dataset directory with train/val/test")
    p.add_argument("--params", default=None, help="Optional path to Optuna best_params.json")
    p.add_argument("--epochs", type=int, default=cfg.training.epochs)
    p.add_argument("--batch_size", type=int, default=cfg.training.batch_size)
    p.add_argument("--n_blocks", type=int, default=cfg.model.unfreeze_last_n_blocks)
    p.add_argument("--patience", type=int, default=cfg.training.early_stopping_patience)
    p.add_argument("--warmup", type=int, default=cfg.training.warmup_epochs)
    p.add_argument("--num_workers", type=int, default=cfg.data.num_workers)
    p.add_argument("--seed", type=int, default=cfg.training.seed)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint_dir", default="checkpoints")
    p.add_argument("--results_dir", default="results/baseline")
    p.add_argument("--verify_split", action="store_true", help="Verify counts against the expected dataset split")
    return p.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)

    if args.verify_split:
        verify_dataset_split(args.data_dir, strict=False)

    backbone_lr = cfg.training.backbone_lr
    head_lr = cfg.training.head_lr
    weight_decay = cfg.training.weight_decay
    dropout_rate = cfg.training.dropout_rate
    label_smoothing = cfg.training.label_smoothing

    if args.params:
        with open(args.params, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        backbone_lr = loaded.get("backbone_lr", backbone_lr)
        head_lr = loaded.get("head_lr", head_lr)
        weight_decay = loaded.get("weight_decay", weight_decay)
        dropout_rate = loaded.get("dropout_rate", dropout_rate)
        label_smoothing = loaded.get("label_smoothing", label_smoothing)

    loaders = get_dataloaders(
        data_dir=args.data_dir,
        model_family=args.model,
        image_size=cfg.data.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = build_baseline_model(
        model_family=args.model,
        num_classes=cfg.data.num_classes,
        hidden_dim=cfg.model.hidden_dim,
        dropout_rate=dropout_rate,
        finetune_strategy="partial",
        unfreeze_last_n_blocks=args.n_blocks,
        pretrained=True,
    )

    ckpt_path = Path(args.checkpoint_dir) / f"{args.model}_baseline_best.pth"
    curves_path = Path(args.results_dir) / args.model / f"{args.model}_training_curves.png"

    _, _, best_epoch = fit_model(
        model=model,
        loaders=loaders,
        epochs=args.epochs,
        backbone_lr=backbone_lr,
        head_lr=head_lr,
        weight_decay=weight_decay,
        label_smoothing=label_smoothing,
        warmup_epochs=args.warmup,
        patience=args.patience,
        grad_clip=cfg.training.grad_clip,
        use_amp=cfg.training.use_amp,
        device=args.device,
        checkpoint_path=ckpt_path,
        curves_path=curves_path,
        title=f"{args.model.upper()} Baseline Training Dynamics",
    )

    print(f"\nBaseline training complete for {args.model.upper()} (best epoch: {best_epoch}).")
    print(f"Checkpoint saved to: {ckpt_path}")
    print(f"Run evaluation with: python evaluate.py --model {args.model} --checkpoint {ckpt_path} --data_dir \"{args.data_dir}\"")

if __name__ == "__main__":
    main()
