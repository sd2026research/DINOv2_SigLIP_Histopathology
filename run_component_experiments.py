import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from config import cfg
from data.dataset import get_dataloaders
from evaluation.metrics import (
    compute_calibration_metrics,
    compute_classification_metrics,
    run_inference,
)
from models import (
    COMPONENT_PAIRS,
    DINOV2_COMPONENT_CONFIGS,
    SIGLIP_COMPONENT_CONFIGS,
    build_component_variant,
)
from utils.trainer import fit_model, set_seed

def parse_args():
    p = argparse.ArgumentParser(description="Run A/B/C component-level ablation experiments")
    p.add_argument("--model", required=True, choices=["dinov2", "siglip"])
    p.add_argument("--data_dir", required=True, help="Root dataset directory")
    p.add_argument("--configs", nargs="+", default=["A1", "A2", "B1", "B2", "C1", "C2"],
                   choices=["A1", "A2", "B1", "B2", "C1", "C2"])
    p.add_argument("--params", default=None, help="Optional Optuna best_params.json")
    p.add_argument("--epochs", type=int, default=cfg.training.epochs)
    p.add_argument("--batch_size", type=int, default=cfg.training.batch_size)
    p.add_argument("--patience", type=int, default=cfg.training.early_stopping_patience)
    p.add_argument("--warmup", type=int, default=cfg.training.warmup_epochs)
    p.add_argument("--num_workers", type=int, default=cfg.data.num_workers)
    p.add_argument("--seed", type=int, default=cfg.training.seed)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results_dir", default=None)
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()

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

        print(f"\n{'=' * 70}\nRunning {args.model.upper()} [{cid}]: {config_map[cid]['description']}\n{'=' * 70}")
        set_seed(args.seed)
        model = build_component_variant(
            model_family=args.model,
            config_id=cid,
            num_classes=cfg.data.num_classes,
            hidden_dim=cfg.model.hidden_dim,
            dropout_rate=dropout_rate,
            pretrained=True,
        )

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

        y_true, y_pred, y_probs, _ = run_inference(model, loaders["test"], device=args.device)
        cls_m = compute_classification_metrics(y_true, y_pred, y_probs, num_classes=cfg.data.num_classes)
        cal_m = compute_calibration_metrics(y_true, y_probs, n_bins=cfg.evaluation.n_calibration_bins)

        row = {
            "config_id": cid,
            "component": config_map[cid]["component"],
            "description": config_map[cid]["description"],
            "accuracy_pct": 100.0 * cls_m["accuracy"],
            "auc_pct": 100.0 * cls_m["auc_macro"],
            "f1_pct": 100.0 * cls_m["f1_macro"],
            "precision_pct": 100.0 * cls_m["precision_macro"],
            "recall_pct": 100.0 * cls_m["recall_macro"],
            "specificity_pct": 100.0 * cls_m["specificity_macro"],
            "ece": cal_m["ece"],
            "mce": cal_m["mce"],
            "brier_score": cal_m["brier_score"],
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
