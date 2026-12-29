from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SiglipVisionConfig, SiglipVisionModel

from models.common import ClassificationHead

SIGLIP_COMPONENT_CONFIGS: Dict[str, Dict] = {
    "A1": {
        "component": "A_patch_size",
        "variant": "original",
        "model_id": "google/siglip-base-patch16-224",
        "aggregation": "map",
        "n_blocks": 6,
        "embed_dim": 768,
        "img_size": 224,
        "description": "SigLIP A1: Patch Size 16x16 (siglip-base-patch16-224, MAP, 6 blocks)",
    },
    "A2": {
        "component": "A_patch_size",
        "variant": "alternative",
        "model_id": "google/siglip-so400m-patch14-224",
        "aggregation": "map",
        "n_blocks": 6,
        "embed_dim": 1152,
        "img_size": 224,
        "description": "SigLIP A2: Patch Size 14x14 (siglip-so400m-patch14-224, MAP, 6 blocks)",
    },
    "B1": {
        "component": "B_token_aggregation",
        "variant": "original",
        "model_id": "google/siglip-base-patch16-224",
        "aggregation": "map",
        "n_blocks": 6,
        "embed_dim": 768,
        "img_size": 224,
        "description": "SigLIP B1: Token Aggregation MAP (Multihead Attention Pooling, 6 blocks)",
    },
    "B2": {
        "component": "B_token_aggregation",
        "variant": "alternative",
        "model_id": "google/siglip-base-patch16-224",
        "aggregation": "mean_pool",
        "n_blocks": 6,
        "embed_dim": 768,
        "img_size": 224,
        "description": "SigLIP B2: Token Aggregation Mean Pooling (patch tokens average, 6 blocks)",
    },
    "C1": {
        "component": "C_finetune_depth",
        "variant": "original",
        "model_id": "google/siglip-base-patch16-224",
        "aggregation": "map",
        "n_blocks": 6,
        "embed_dim": 768,
        "img_size": 224,
        "description": "SigLIP C1: Fine-Tuning Depth 6 blocks (last 6 of 12 blocks unfrozen)",
    },
    "C2": {
        "component": "C_finetune_depth",
        "variant": "alternative",
        "model_id": "google/siglip-base-patch16-224",
        "aggregation": "map",
        "n_blocks": 12,
        "embed_dim": 768,
        "img_size": 224,
        "description": "SigLIP C2: Fine-Tuning Depth 12 blocks (all 12 blocks unfrozen)",
    },
}

class SigLIPClassifier(nn.Module):

    def __init__(
        self,
        model_id: str = "google/siglip-base-patch16-224",
        num_classes: int = 3,
        hidden_dim: int = 256,
        dropout_rate: float = 0.173,
        finetune_strategy: str = "partial",
        unfreeze_last_n_blocks: int = 6,
        aggregation: str = "map",
        use_layer_norm: bool = True,
        img_size: int = 224,
        pretrained: bool = True,
    ):
        super().__init__()
        self.model_id = model_id
        self.num_classes = num_classes
        self.finetune_strategy = finetune_strategy
        self.aggregation = aggregation
        self.img_size = img_size

        if pretrained:
            self.backbone = SiglipVisionModel.from_pretrained(model_id)
        else:
            self.backbone = SiglipVisionModel(SiglipVisionConfig.from_pretrained(model_id))

        self.embed_dim = self.backbone.config.hidden_size
        self._apply_finetune_strategy(finetune_strategy, unfreeze_last_n_blocks)

        self.classifier = ClassificationHead(
            embed_dim=self.embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            use_layer_norm=use_layer_norm,
        )

    def _get_encoder_layers(self):
        vit = getattr(self.backbone, "vision_model", None)
        if vit is not None and hasattr(vit, "encoder"):
            return vit.encoder.layers, getattr(vit, "post_layernorm", None)
        if hasattr(self.backbone, "encoder"):
            return self.backbone.encoder.layers, getattr(self.backbone, "post_layernorm", None)
        raise RuntimeError("Cannot locate encoder layers in SigLIP backbone.")

    def _apply_finetune_strategy(self, strategy: str, n_blocks: int):
        if strategy == "frozen":
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif strategy == "partial":
            for p in self.backbone.parameters():
                p.requires_grad = False
            layers, post_norm = self._get_encoder_layers()
            total = len(layers)
            for layer in layers[max(0, total - n_blocks):]:
                for p in layer.parameters():
                    p.requires_grad = True
            if post_norm is not None:
                for p in post_norm.parameters():
                    p.requires_grad = True
            head_mod = getattr(getattr(self.backbone, "vision_model", self.backbone), "head", None)
            if head_mod is not None:
                for p in head_mod.parameters():
                    p.requires_grad = True
        elif strategy == "full":
            for p in self.backbone.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown finetune_strategy: {strategy}")

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] != self.img_size or x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bicubic", align_corners=False)

        outputs = self.backbone(pixel_values=x)
        if self.aggregation == "map" and getattr(outputs, "pooler_output", None) is not None:
            return outputs.pooler_output
        return outputs.last_hidden_state.mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.classifier(features)

    def get_parameter_groups(self, backbone_lr: float = 4.62e-5, head_lr: float = 2.66e-4) -> List[Dict]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = list(self.classifier.parameters())
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        groups.append({"params": head_params, "lr": head_lr})
        return groups

def build_siglip_variant(
    config_id: str,
    num_classes: int = 3,
    hidden_dim: int = 256,
    dropout_rate: float = 0.173,
    pretrained: bool = True,
) -> SigLIPClassifier:
    if config_id not in SIGLIP_COMPONENT_CONFIGS:
        raise ValueError(f"Unknown SigLIP config_id '{config_id}'. Valid: {list(SIGLIP_COMPONENT_CONFIGS.keys())}")
    c = SIGLIP_COMPONENT_CONFIGS[config_id]
    return SigLIPClassifier(
        model_id=c["model_id"],
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        dropout_rate=dropout_rate,
        finetune_strategy="partial",
        unfreeze_last_n_blocks=c["n_blocks"],
        aggregation=c["aggregation"],
        img_size=c["img_size"],
        pretrained=pretrained,
    )
