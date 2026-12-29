from typing import List, Tuple
import torch.nn as nn

from models.common import ClassificationHead, MultiheadAttentionPooler
from models.dinov2_models import DINOV2_COMPONENT_CONFIGS, DINOv2Classifier, build_dinov2_variant
from models.siglip_models import SIGLIP_COMPONENT_CONFIGS, SigLIPClassifier, build_siglip_variant

COMPONENT_PAIRS: List[Tuple[str, str, str]] = [
    ("A1", "A2", "A. Patch Size"),
    ("B1", "B2", "B. Token/Feature Aggregation"),
    ("C1", "C2", "C. Fine-Tuning Depth"),
]

def build_baseline_model(
    model_family: str = "dinov2",
    num_classes: int = 3,
    hidden_dim: int = 256,
    dropout_rate: float = 0.173,
    finetune_strategy: str = "partial",
    unfreeze_last_n_blocks: int = 6,
    pretrained: bool = True,
) -> nn.Module:
    family = model_family.lower()
    if family == "dinov2":
        return DINOv2Classifier(
            timm_model_name="vit_base_patch14_dinov2",
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            finetune_strategy=finetune_strategy,
            unfreeze_last_n_blocks=unfreeze_last_n_blocks,
            aggregation="cls",
            img_size=224,
            pretrained=pretrained,
        )
    if family == "siglip":
        return SigLIPClassifier(
            model_id="google/siglip-base-patch16-224",
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            finetune_strategy=finetune_strategy,
            unfreeze_last_n_blocks=unfreeze_last_n_blocks,
            aggregation="map",
            img_size=224,
            pretrained=pretrained,
        )
    raise ValueError(f"Unsupported model_family '{model_family}'. Choose 'dinov2' or 'siglip'.")

def build_component_variant(
    model_family: str,
    config_id: str,
    num_classes: int = 3,
    hidden_dim: int = 256,
    dropout_rate: float = 0.173,
    pretrained: bool = True,
) -> nn.Module:
    family = model_family.lower()
    if family == "dinov2":
        return build_dinov2_variant(
            config_id=config_id,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            pretrained=pretrained,
        )
    if family == "siglip":
        return build_siglip_variant(
            config_id=config_id,
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout_rate=dropout_rate,
            pretrained=pretrained,
        )
    raise ValueError(f"Unsupported model_family '{model_family}'. Choose 'dinov2' or 'siglip'.")

__all__ = [
    "ClassificationHead",
    "MultiheadAttentionPooler",
    "DINOv2Classifier",
    "SigLIPClassifier",
    "DINOV2_COMPONENT_CONFIGS",
    "SIGLIP_COMPONENT_CONFIGS",
    "COMPONENT_PAIRS",
    "build_baseline_model",
    "build_component_variant",
    "build_dinov2_variant",
    "build_siglip_variant",
]
