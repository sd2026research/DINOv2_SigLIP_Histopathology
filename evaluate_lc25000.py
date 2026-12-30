import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from config import cfg
from data.dataset import VALID_EXTENSIONS, get_eval_transforms
from evaluation.metrics import (
    compute_calibration_metrics,
    compute_classification_metrics,
    run_inference,
)
from models import build_baseline_model

FOLDER_TO_CLASS_IDX: Dict[str, int] = {
    "lung_aca": 0,
    "adenocarcinoma": 0,
    "lung_scc": 1,
    "squamous_cell": 1,
    "lung_n": 2,
    "non_malignant": 2,
}


class LC25000Dataset(Dataset):
    def __init__(self, root_dir: str, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.samples: List[Tuple[Path, int]] = []

        if not self.root_dir.exists():
            raise FileNotFoundError(f"LC25000 directory not found: {self.root_dir}")

        for subdir in sorted(p for p in self.root_dir.iterdir() if p.is_dir()):
            key = subdir.name.lower()
            if key not in FOLDER_TO_CLASS_IDX:
                continue
            label = FOLDER_TO_CLASS_IDX[key]
            for img_path in sorted(subdir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in VALID_EXTENSIONS:
                    self.samples.append((img_path, label))

        if not self.samples:
            raise RuntimeError(
                f"No LC25000 lung images found in {self.root_dir}. "
                f"Expected subfolders from {sorted(FOLDER_TO_CLASS_IDX.keys())}."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def parse_args():
    p = argparse.ArgumentParser(description="Zero-shot external validation on LC25000 lung dataset")
    p.add_argument("--model", required=True, choices=["dinov2", "siglip"])
    p.add_argument("--checkpoint", required=True, help="Trained CPTAC baseline checkpoint")
    p.add_argument("--lc25000_dir", required=True, help="Folder containing lung_aca/lung_scc/lung_n")
    p.add_argument("--n_blocks", type=int, default=cfg.model.unfreeze_last_n_blocks)
    p.add_argument("--batch_size", type=int, default=cfg.training.batch_size)
    p.add_argument("--num_workers", type=int, default=cfg.data.num_workers)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--results_dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.results_dir or f"results/external_lc25000/{args.model}")
    out_dir.mkdir(parents=True, exist_ok=True)

    transform = get_eval_transforms(image_size=cfg.data.image_size, model_family=args.model)
    dataset = LC25000Dataset(args.lc25000_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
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
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=True)

    y_true, y_pred, y_probs, _ = run_inference(model, loader, device=args.device)
    cls_m = compute_classification_metrics(y_true, y_pred, y_probs, num_classes=cfg.data.num_classes)
    cal_m = compute_calibration_metrics(y_true, y_probs, n_bins=cfg.evaluation.n_calibration_bins)

    summary = {
        "model": args.model,
        "dataset": "LC25000",
        "num_images": len(dataset),
        "classification": cls_m,
        "calibration": cal_m,
    }
    with open(out_dir / "lc25000_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 60)
    print(f"LC25000 External Validation ({args.model.upper()}, n={len(dataset)})")
    print(f"Accuracy    : {100 * cls_m['accuracy']:.2f}%")
    print(f"Macro AUC   : {100 * cls_m['auc_macro']:.2f}%")
    print(f"Macro F1    : {100 * cls_m['f1_macro']:.2f}%")
    print(f"Precision   : {100 * cls_m['precision_macro']:.2f}%")
    print(f"Recall      : {100 * cls_m['recall_macro']:.2f}%")
    print(f"Specificity : {100 * cls_m['specificity_macro']:.2f}%")
    print(f"Saved to    : {out_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
