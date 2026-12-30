from dataclasses import dataclass, field
from typing import Dict, List, Optional, Union

DATASET_SPLIT: Dict[str, Dict[str, Union[int, float]]] = {
    "train": {
        "wsi_pct": 70.0,
        "luad_wsis": 105,
        "lscc_wsis": 105,
        "wsis": 210,
        "annotated_luad_wsis": 51,
        "annotated_lscc_wsis": 56,
        "annotated_wsis": 107,
        "patch_pct": 64.2,
        "adenocarcinoma": 4814,
        "non_malignant": 2246,
        "squamous_cell": 4493,
        "total": 11553,
    },
    "val": {
        "wsi_pct": 15.0,
        "luad_wsis": 23,
        "lscc_wsis": 22,
        "wsis": 45,
        "annotated_luad_wsis": 11,
        "annotated_lscc_wsis": 12,
        "annotated_wsis": 23,
        "patch_pct": 13.8,
        "adenocarcinoma": 1032,
        "non_malignant": 481,
        "squamous_cell": 963,
        "total": 2476,
    },
    "test": {
        "wsi_pct": 15.0,
        "luad_wsis": 22,
        "lscc_wsis": 23,
        "wsis": 45,
        "annotated_luad_wsis": 11,
        "annotated_lscc_wsis": 12,
        "annotated_wsis": 23,
        "patch_pct": 22.1,
        "adenocarcinoma": 2110,
        "non_malignant": 740,
        "squamous_cell": 1121,
        "total": 3971,
    },
    "total": {
        "wsi_pct": 100.0,
        "luad_wsis": 150,
        "lscc_wsis": 150,
        "wsis": 300,
        "annotated_luad_wsis": 73,
        "annotated_lscc_wsis": 80,
        "annotated_wsis": 153,
        "patch_pct": 100.0,
        "adenocarcinoma": 7956,
        "non_malignant": 3467,
        "squamous_cell": 6577,
        "total": 18000,
    },
}

@dataclass
class DataConfig:
    data_dir: str = "dataset"
    image_size: int = 224
    num_workers: int = 4
    pin_memory: bool = True
    class_names: List[str] = field(default_factory=lambda: [
        "adenocarcinoma",
        "squamous_cell",
        "non_malignant",
    ])
    short_names: List[str] = field(default_factory=lambda: ["LUAD", "LSCC", "NM"])
    display_names: List[str] = field(default_factory=lambda: [
        "Adenocarcinoma",
        "Squamous Cell",
        "Non-Malignant",
    ])
    num_classes: int = 3

@dataclass
class ModelConfig:

    model_family: str = "dinov2"
    dinov2_backbone: str = "vit_base_patch14_dinov2"
    siglip_backbone: str = "google/siglip-base-patch16-224"
    embed_dim: int = 768

    finetune_strategy: str = "partial"
    unfreeze_last_n_blocks: int = 6

    hidden_dim: int = 256
    dropout_rate: float = 0.173
    use_layer_norm: bool = True

@dataclass
class TrainingConfig:
    epochs: int = 20
    batch_size: int = 32
    num_classes: int = 3

    backbone_lr: float = 4.62e-5
    head_lr: float = 2.66e-4
    weight_decay: float = 3.51e-4
    label_smoothing: float = 0.129
    dropout_rate: float = 0.173

    optimizer: str = "adamw"
    scheduler: str = "cosine"
    warmup_epochs: int = 3
    min_lr: float = 1e-7

    use_class_weights: bool = False

    early_stopping_patience: int = 12
    early_stopping_metric: str = "val_auc"

    checkpoint_dir: str = "checkpoints"
    use_amp: bool = True
    grad_clip: float = 1.0
    seed: int = 42

@dataclass
class AugmentationConfig:
    random_horizontal_flip: float = 0.5
    random_vertical_flip: float = 0.5
    random_rotation: int = 90

    color_jitter_brightness: float = 0.15
    color_jitter_contrast: float = 0.15
    color_jitter_saturation: float = 0.05
    color_jitter_hue: float = 0.0

    gaussian_blur_prob: float = 0.2

    stain_augment_prob: float = 0.4
    stain_augment_sigma1: float = 0.2
    stain_augment_sigma2: float = 0.2

    dinov2_mean: List[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    dinov2_std: List[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])
    siglip_mean: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])
    siglip_std: List[float] = field(default_factory=lambda: [0.5, 0.5, 0.5])

@dataclass
class EvaluationConfig:
    results_dir: str = "results"
    n_calibration_bins: int = 10
    n_bootstrap: int = 2000
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.1
    umap_grid: List[tuple] = field(default_factory=lambda: [(10, 0.05), (15, 0.1), (30, 0.3)])
    umap_seeds: List[int] = field(default_factory=lambda: [42, 123, 999])
    tsne_perplexity: int = 30
    tsne_perplexities: List[int] = field(default_factory=lambda: [15, 30, 50])
    trustworthiness_n_neighbors: int = 15

@dataclass
class ExplainabilityConfig:
    discard_ratio: float = 0.9
    head_fusion: str = "mean"
    num_viz_samples: int = 12

@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)
    device: str = "cuda"

cfg = Config()
