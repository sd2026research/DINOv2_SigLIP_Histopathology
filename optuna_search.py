import argparse
import json
from pathlib import Path

import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import pandas as pd
import torch
import torch.nn as nn

from config import cfg
from data.dataset import get_dataloaders
from models import build_baseline_model
from utils.trainer import WarmupCosineScheduler, set_seed, train_one_epoch, validate_one_epoch

def parse_args():
    p = argparse.ArgumentParser(description="Optuna hyperparameter search for DINOv2 / SigLIP")
    p.add_argument("--model", required=True, choices=["dinov2", "siglip"])
    p.add_argument("--data_dir", required=True, help="Root dataset directory with train/val/test")
    p.add_argument("--n_trials", type=int, default=10)
    p.add_argument("--trial_epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=cfg.training.batch_size)
    p.add_argument("--num_workers", type=int, default=cfg.data.num_workers)
    p.add_argument("--n_blocks", type=int, default=cfg.model.unfreeze_last_n_blocks)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results_dir", default=None)
    return p.parse_args()

def main():
    args = parse_args()
    set_seed(args.seed)

    results_dir = Path(args.results_dir or f"results/optuna/{args.model}")
    results_dir.mkdir(parents=True, exist_ok=True)

    def objective(trial: optuna.Trial) -> float:
        trial_seed = args.seed + trial.number
        set_seed(trial_seed)

        # Keep this order: it determines the values sampled for a given seed.
        backbone_lr = trial.suggest_float("backbone_lr", 1e-6, 1e-4, log=True)
        head_lr = trial.suggest_float("head_lr", 1e-4, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-4, 1e-1, log=True)
        dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
        warmup_epochs = trial.suggest_int("warmup_epochs", 3, 10)
        label_smoothing = trial.suggest_float("label_smoothing", 0.05, 0.2)

        loaders = get_dataloaders(
            data_dir=args.data_dir,
            model_family=args.model,
            image_size=cfg.data.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=trial_seed,
        )

        model = build_baseline_model(
            model_family=args.model,
            num_classes=cfg.data.num_classes,
            hidden_dim=cfg.model.hidden_dim,
            dropout_rate=dropout_rate,
            finetune_strategy="partial",
            unfreeze_last_n_blocks=args.n_blocks,
            pretrained=True,
        ).to(args.device)

        optimizer = torch.optim.AdamW(
            model.get_parameter_groups(backbone_lr=backbone_lr, head_lr=head_lr),
            weight_decay=weight_decay,
        )
        scheduler = WarmupCosineScheduler(
            optimizer, warmup_epochs=warmup_epochs, total_epochs=args.trial_epochs
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        scaler = torch.amp.GradScaler("cuda") if args.device.startswith("cuda") else None

        best_val_auc = 0.0
        for epoch in range(args.trial_epochs):
            scheduler.step(epoch)
            train_one_epoch(
                model, loaders["train"], optimizer, criterion, scaler, args.device,
                grad_clip=cfg.training.grad_clip, use_amp=cfg.training.use_amp,
            )
            val_metrics = validate_one_epoch(model, loaders["val"], criterion, args.device)
            best_val_auc = max(best_val_auc, val_metrics["auc"])

            trial.report(val_metrics["auc"], step=epoch + 1)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return best_val_auc

    study = optuna.create_study(
        study_name=f"{args.model}_lung_histopathology",
        direction="maximize",
        sampler=TPESampler(seed=args.seed),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5),
    )
    study.optimize(objective, n_trials=args.n_trials)

    best_params = dict(study.best_params)
    best_params["best_val_auc"] = float(study.best_value)
    best_params["best_trial"] = int(study.best_trial.number)

    with open(results_dir / "best_params.json", "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    df = study.trials_dataframe()
    df.to_csv(results_dir / "trials_summary.csv", index=False)

    print("\n" + "=" * 60)
    print(f"Optuna Search Complete ({args.model.upper()})")
    print(f"Best Trial : #{study.best_trial.number} | Val AUC = {study.best_value:.5f}")
    print(f"Best Params: {json.dumps(best_params, indent=2)}")
    print(f"Saved to   : {results_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()