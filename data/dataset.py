import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.transforms as T

from config import DATASET_SPLIT, cfg

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

def _make_worker_init_fn(seed: int):
    def worker_init_fn(worker_id: int):
        np.random.seed(seed + worker_id)
        random.seed(seed + worker_id)
    return worker_init_fn

def get_normalization_stats(model_family: str = "dinov2") -> Tuple[List[float], List[float]]:
    family = model_family.lower()
    if family == "siglip":
        return list(cfg.augmentation.siglip_mean), list(cfg.augmentation.siglip_std)
    return list(cfg.augmentation.dinov2_mean), list(cfg.augmentation.dinov2_std)

class StainAugmentation:

    def __init__(self, sigma1: float = 0.2, sigma2: float = 0.2, prob: float = 0.4):
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.prob = prob

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.prob:
            return img
        img_np = np.array(img.convert("RGB"), dtype=np.float32)
        alpha = np.random.uniform(1.0 - self.sigma1, 1.0 + self.sigma1, (1, 1, 3))
        beta = np.random.uniform(-self.sigma2, self.sigma2, (1, 1, 3))
        img_aug = np.clip(img_np * alpha + beta * 255.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(img_aug)

def get_train_transforms(
    image_size: int = 224,
    model_family: str = "dinov2",
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> T.Compose:
    default_mean, default_std = get_normalization_stats(model_family)
    mean = mean or default_mean
    std = std or default_std
    aug = cfg.augmentation

    return T.Compose([
        StainAugmentation(
            sigma1=aug.stain_augment_sigma1,
            sigma2=aug.stain_augment_sigma2,
            prob=aug.stain_augment_prob,
        ),
        T.Resize((image_size + 32, image_size + 32)),
        T.RandomCrop(image_size),
        T.RandomHorizontalFlip(p=aug.random_horizontal_flip),
        T.RandomVerticalFlip(p=aug.random_vertical_flip),
        T.RandomRotation(degrees=aug.random_rotation),
        T.ColorJitter(
            brightness=aug.color_jitter_brightness,
            contrast=aug.color_jitter_contrast,
            saturation=aug.color_jitter_saturation,
            hue=aug.color_jitter_hue,
        ),
        T.RandomApply([T.GaussianBlur(kernel_size=3)], p=aug.gaussian_blur_prob),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])

def get_eval_transforms(
    image_size: int = 224,
    model_family: str = "dinov2",
    mean: Optional[List[float]] = None,
    std: Optional[List[float]] = None,
) -> T.Compose:
    default_mean, default_std = get_normalization_stats(model_family)
    mean = mean or default_mean
    std = std or default_std

    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])

class LungHistopathologyDataset(Dataset):

    def __init__(
        self,
        root_dir: str,
        class_names: Optional[List[str]] = None,
        transform=None,
    ):
        self.root_dir = Path(root_dir)
        self.class_names = class_names or list(cfg.data.class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.transform = transform

        self.samples: List[Tuple[Path, int]] = []
        self.class_counts: Dict[str, int] = {name: 0 for name in self.class_names}

        if not self.root_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {self.root_dir}")

        for cls_name in self.class_names:
            cls_dir = self.root_dir / cls_name
            if not cls_dir.exists():
                raise FileNotFoundError(f"Class directory not found: {cls_dir}")

            files = sorted(
                p for p in cls_dir.iterdir()
                if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
            )
            label = self.class_to_idx[cls_name]
            for f in files:
                self.samples.append((f, label))
            self.class_counts[cls_name] = len(files)

        if not self.samples:
            raise RuntimeError(f"No valid image files found under {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label

    def get_sample_weights(self) -> List[float]:
        counts = np.array([self.class_counts[c] for c in self.class_names], dtype=np.float64)
        class_weights = 1.0 / np.maximum(counts, 1.0)
        return [float(class_weights[label]) for _, label in self.samples]

def verify_dataset_split(data_dir: str, strict: bool = False) -> Dict[str, Dict[str, int]]:
    root = Path(data_dir)
    observed: Dict[str, Dict[str, int]] = {}
    all_match = True

    print("\n" + "=" * 84)
    print("Dataset Split Verification (WSI-level Reference & Patch-level Counts)")
    print("=" * 84)
    print(f"{'Dataset characteristics':<38} {'Train':>10} {'Val':>10} {'Test':>10} {'Total':>10}")
    print("-" * 84)
    wsi_rows = [
        ("WSI-level distribution", "wsi_pct", True),
        ("CPTAC-LUAD WSIs", "luad_wsis", False),
        ("CPTAC-LSCC WSIs", "lscc_wsis", False),
        ("Total WSIs", "wsis", False),
        ("Annotated LUAD WSIs", "annotated_luad_wsis", False),
        ("Annotated LSCC WSIs", "annotated_lscc_wsis", False),
        ("Total annotated WSIs", "annotated_wsis", False),
    ]
    for label, key, is_pct in wsi_rows:
        if is_pct:
            print(
                f"{label:<38} "
                f"{DATASET_SPLIT['train'][key]:>9.0f}% "
                f"{DATASET_SPLIT['val'][key]:>9.0f}% "
                f"{DATASET_SPLIT['test'][key]:>9.0f}% "
                f"{'':>10}"
            )
        else:
            print(
                f"{label:<38} "
                f"{DATASET_SPLIT['train'][key]:>10,} "
                f"{DATASET_SPLIT['val'][key]:>10,} "
                f"{DATASET_SPLIT['test'][key]:>10,} "
                f"{DATASET_SPLIT['total'][key]:>10,}"
            )

    print("-" * 84)
    print(f"{'Partition':<12} {'LUAD':>8} {'NM':>8} {'LSCC':>8} {'Total':>8} {'Patch %':>9}  {'Expected':>16}")
    print("-" * 84)

    split_totals: Dict[str, int] = {}
    for split in ("train", "val", "test"):
        ds = LungHistopathologyDataset(root / split)
        counts = dict(ds.class_counts)
        counts["total"] = len(ds)
        observed[split] = counts
        split_totals[split] = counts["total"]

    grand_total = sum(split_totals.values())

    for split in ("train", "val", "test"):
        counts = observed[split]
        exp = DATASET_SPLIT[split]
        matches = (
            counts["adenocarcinoma"] == exp["adenocarcinoma"]
            and counts["non_malignant"] == exp["non_malignant"]
            and counts["squamous_cell"] == exp["squamous_cell"]
        )
        all_match = all_match and matches
        pct = (100.0 * counts["total"] / grand_total) if grand_total else 0.0
        status = "OK" if matches else f"DIFF (exp {int(exp['total']):,})"
        print(
            f"{split:<12} "
            f"{counts['adenocarcinoma']:>8,} "
            f"{counts['non_malignant']:>8,} "
            f"{counts['squamous_cell']:>8,} "
            f"{counts['total']:>8,} "
            f"{pct:>8.1f}%  {status:>16}"
        )

    total_luad = sum(observed[s]["adenocarcinoma"] for s in ("train", "val", "test"))
    total_nm = sum(observed[s]["non_malignant"] for s in ("train", "val", "test"))
    total_lscc = sum(observed[s]["squamous_cell"] for s in ("train", "val", "test"))
    exp_total = int(DATASET_SPLIT["total"]["total"])
    observed["total"] = {
        "adenocarcinoma": total_luad,
        "squamous_cell": total_lscc,
        "non_malignant": total_nm,
        "total": grand_total,
    }
    print("-" * 84)
    print(
        f"{'total':<12} {total_luad:>8,} {total_nm:>8,} {total_lscc:>8,} "
        f"{grand_total:>8,} {100.0 if grand_total else 0.0:>8.1f}%  {f'exp {exp_total:,}':>16}"
    )
    print("=" * 84 + "\n")

    if strict and not all_match:
        raise ValueError(f"Observed dataset counts do not match the expected {exp_total:,}-patch split.")

    return observed

def get_dataloaders(
    data_dir: str,
    model_family: str = "dinov2",
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    seed: int = 42,
    use_weighted_sampler: bool = True,
) -> Dict[str, DataLoader]:
    root = Path(data_dir)
    train_tf = get_train_transforms(image_size=image_size, model_family=model_family)
    eval_tf = get_eval_transforms(image_size=image_size, model_family=model_family)

    train_ds = LungHistopathologyDataset(root / "train", transform=train_tf)
    val_ds = LungHistopathologyDataset(root / "val", transform=eval_tf)
    test_ds = LungHistopathologyDataset(root / "test", transform=eval_tf)

    generator = torch.Generator()
    generator.manual_seed(seed)
    worker_init = _make_worker_init_fn(seed)

    if use_weighted_sampler:
        sample_weights = train_ds.get_sample_weights()
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=worker_init,
            drop_last=False,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=worker_init,
            generator=generator,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
