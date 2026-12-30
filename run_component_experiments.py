import argparse
import json
from pathlib import Path
from typing import Dict

import pandas as pd
import torch

from config import cfg
from data.dataset import get_dataloaders
from evaluation.metrics import (
    apply_temperature,
    compute_calibration_metrics,
    compute_classification_metrics,
    fit_temperature_scaling_with_status,
    run_inference,
)
from models import (
    COMPONENT_PAIRS,
    DINOV2_COMPONENT_CONFIGS,
    SIGLIP_COMPONENT_CONFIGS,
    build_baseline_model,
    build_component_variant,
)
from utils.trainer import fit_model, set_seed

ALL_CONFIG_CHOICES = ["A1", "A2", "B1", "B2", "C1", "C2", "D0", "D3", "D6", "D9", "D12"]
DEPTH_MAP: Dict[str, int] = {"D0": 0, "D3": 3, "D6": 6, "D9": 9, "D12": 12}


def parse_args():
    p = argparse.ArgumentParser(
        description="Run A/B/C component ablations and 0/3/6/9/12-block depth sweep (Tables 7-9)"
    )
    p.add_argument("--model", required=True, choices=["dinov2", "siglip"])
    p.add_argument("--data_dir", required=True, help="Root dataset directory")
    p.add_argument(
        "--configs",
        nargs="+",
        default=["A1", "A2", "B1", "B2", "C1", "C2"],
        choices=ALL_CONFIG_CHOICES,
        help="Component configs (A1-C2) and optional depth configs (D0, D3, D6, D9, D12)",
    )
    p.add_argument("--params", default=None, help="Optional Optuna best_params.json")
    p.add_argument("--epochs", type=int, default=cfg.training.epochs)
    p.add_argument("--batch_size", type=int, default=cfg.training.batch_size)
    p.add_argument("--patience", type=int, default=cfg.training.early_stopping_patience)
    p.add_argument("--warmup", type=int, default=cfg.training.warmup_epochs)
    p.add_argument("--num_workers", type=int, default=cfg.data.num_workers)
    p.add_argument("--seed", type=int, default=cfg.training.seed)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results_dir", default=None)
    p.add_argument("--no_temp_scale", action="store_true", help="Disable post-hoc temperature scaling")
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def _build_variant_or_depth(model_family: str, config_id: str, dropout_rate: float):
    if config_id in DEPTH_MAP:
        n_blocks = DEPTH_MAP[config_id]
        strategy = "frozen" if n_blocks == 0 else "partial"
        return build_baseline_model(
            model_family=model_family,
            num_classes=cfg.data.num_classes,
            hidden_dim=cfg.model.hidden_dim,
            dropout_rate=dropout_rate,
            finetune_strategy=strategy,
            unfreeze_last_n_blocks=n_blocks,
            pretrained=True,
        )
    return build_component_variant(
        model_family=model_family,
        config_id=config_id,
        num_classes=cfg.data.num_classes,
        hidden_dim=cfg.model.hidden_dim,
        dropout_rate=dropout_rate,
        pretrained=True,
    )


def main():
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.results_dir or f"results/component_experiments/{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path("checkpoints/component_experiments") / args.model
    ckpt_dir.mkdir(parents=True, exist_ok=True)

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

    config_map = DINOV2_COMPONENT_CONFIGS if args.model == "dinov2" else SIGLIP_COMPONENT_CONFIGS
    loaders = get_dataloaders(
        data_dir=args.data_dir,
        model_family=args.model,
        image_size=cfg.data.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    records = {}
    for cid in args.configs:
        res_json = out_dir / f"{cid}_results.json"
        if args.skip_existing and res_json.exists():
            with open(res_json, "r", encoding="utf-8") as f:
                records[cid] = json.load(f)
            print(f"[{cid}] Loaded existing results from {res_json}")
            continue

        if cid in DEPTH_MAP:
            comp_name = "C_finetune_depth_sweep"
            desc = f"{args.model.upper()} {cid}: {DEPTH_MAP[cid]} trainable transformer blocks"
        else:
            comp_name = config_map[cid]["component"]
            desc = config_map[cid]["description"]

        print(f"\n{'=' * 70}\nRunning {desc}\n{'=' * 70}")
        set_seed(args.seed)
        model = _build_variant_or_depth(args.model, cid, dropout_rate)

        ckpt_path = ckpt_dir / f"{cid}_best.pth"
        curves_path = out_dir / "curves" / f"{cid}_curves.png"

        fit_model(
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
            title=f"{args.model.upper()} {cid} Training Curves",
        )

        y_true, y_pred, y_probs, y_logits = run_inference(model, loaders["test"], device=args.device)
        cls_m = compute_classification_metrics(y_true, y_pred, y_probs, num_classes=cfg.data.num_classes)
        cal_before = compute_calibration_metrics(y_true, y_probs, n_bins=cfg.evaluation.n_calibration_bins)

        temperature = 1.0
        temp_converged = False
        cal_after = None
        if not args.no_temp_scale:
            val_true, _, _, val_logits = run_inference(model, loaders["val"], device=args.device)
            temperature, temp_converged = fit_temperature_scaling_with_status(val_logits, val_true)
            probs_scaled = apply_temperature(y_logits, temperature)
            cal_after = compute_calibration_metrics(
                y_true, probs_scaled, n_bins=cfg.evaluation.n_calibration_bins
            )

        row = {
            "config_id": cid,
            "component": comp_name,
            "description": desc,
            "accuracy_pct": 100.0 * cls_m["accuracy"],
            "auc_pct": 100.0 * cls_m["auc_macro"],
            "f1_pct": 100.0 * cls_m["f1_macro"],
            "precision_pct": 100.0 * cls_m["precision_macro"],
            "recall_pct": 100.0 * cls_m["recall_macro"],
            "specificity_pct": 100.0 * cls_m["specificity_macro"],
            "ece": cal_before["ece"],
            "mce": cal_before["mce"],
            "brier_score": cal_before["brier_score"],
            "temperature": temperature,
            "temperature_converged": temp_converged,
            "ece_after_ts": cal_after["ece"] if cal_after else None,
            "mce_after_ts": cal_after["mce"] if cal_after else None,
            "brier_after_ts": cal_after["brier_score"] if cal_after else None,
            "training_time_min": round(float(getattr(model, "_last_training_time_min", 0.0)), 2),
        }
        records[cid] = row
        with open(res_json, "w", encoding="utf-8") as f:
            json.dump(row, f, indent=2)

    df = pd.DataFrame(list(records.values()))
    df.to_csv(out_dir / "component_metrics_table.csv", index=False)

    delta_rows = []
    for orig_id, alt_id, label in COMPONENT_PAIRS:
        if orig_id in records and alt_id in records:
            o, a = records[orig_id], records[alt_id]
            delta_rows.append({
                "component": label,
                "pair": f"{orig_id} -> {alt_id}",
                "delta_acc_pp": a["accuracy_pct"] - o["accuracy_pct"],
                "delta_auc_pp": a["auc_pct"] - o["auc_pct"],
                "delta_f1_pp": a["f1_pct"] - o["f1_pct"],
                "delta_ece": a["ece"] - o["ece"],
                "delta_mce": a["mce"] - o["mce"],
                "delta_brier": a["brier_score"] - o["brier_score"],
            })
    if delta_rows:
        pd.DataFrame(delta_rows).to_csv(out_dir / "component_deltas.csv", index=False)

    print(f"\nComponent experiments saved to: {out_dir}")


if __name__ == "__main__":
    main()
