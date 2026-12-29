from typing import Dict, List
import timm
import torch
import torch.nn as nn

from models.common import ClassificationHead, MultiheadAttentionPooler

DINOV2_COMPONENT_CONFIGS: Dict[str, Dict] = {
    "A1": {
        "component": "A_patch_size",
        "variant": "original",
        "timm_name": "vit_base_patch14_dinov2",
        "aggregation": "cls",
        "n_blocks": 6,
        "img_size": 224,
        "description": "DINOv2 A1: Patch Size 14x14 (vit_base_patch14_dinov2, CLS, 6 blocks)",
    },
    "A2": {
        "component": "A_patch_size",
        "variant": "alternative",
        "timm_name": "vit_base_patch16_dinov3",
        "aggregation": "cls",
        "n_blocks": 6,
        "img_size": 224,
        "description": "DINOv2 A2: Patch Size 16x16 (vit_base_patch16_dinov3, CLS, 6 blocks)",
    },
    "B1": {
        "component": "B_token_aggregation",
        "variant": "original",
        "timm_name": "vit_base_patch14_dinov2",
        "aggregation": "map",
        "n_blocks": 6,
        "img_size": 224,
        "description": "DINOv2 B1: Token Aggregation MAP (Multihead Attention Pooling, 6 blocks)",
    },
    "B2": {
        "component": "B_token_aggregation",
        "variant": "alternative",
        "timm_name": "vit_base_patch14_dinov2",
        "aggregation": "mean_pool",
        "n_blocks": 6,
        "img_size": 224,
        "description": "DINOv2 B2: Token Aggregation Mean Pooling (patch tokens average, 6 blocks)",
    },
    "C1": {
        "component": "C_finetune_depth",
        "variant": "original",
        "timm_name": "vit_base_patch14_dinov2",
        "aggregation": "cls",
        "n_blocks": 6,
        "img_size": 224,
        "description": "DINOv2 C1: Fine-Tuning Depth 6 blocks (last 6 of 12 blocks unfrozen)",
    },
    "C2": {
        "component": "C_finetune_depth",
        "variant": "alternative",
        "timm_name": "vit_base_patch14_dinov2",
        "aggregation": "cls",
        "n_blocks": 12,
        "img_size": 224,
        "description": "DINOv2 C2: Fine-Tuning Depth 12 blocks (all 12 blocks unfrozen)",
    },
}

class DINOv2Classifier(nn.Module):

    def __init__(
        self,
        timm_model_name: str = "vit_base_patch14_dinov2",
        num_classes: int = 3,
        hidden_dim: int = 256,
        dropout_rate: float = 0.173,
        finetune_strategy: str = "partial",
        unfreeze_last_n_blocks: int = 6,
        aggregation: str = "cls",
        use_layer_norm: bool = True,
        img_size: int = 224,
        pretrained: bool = True,
    ):
        super().__init__()
        self.timm_model_name = timm_model_name
        self.num_classes = num_classes
        self.finetune_strategy = finetune_strategy
        self.aggregation = aggregation

        self.backbone = timm.create_model(
            timm_model_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=img_size,
        )
        self.embed_dim = self.backbone.embed_dim

        self._apply_finetune_strategy(finetune_strategy, unfreeze_last_n_blocks)

        self.map_pooler = (
            MultiheadAttentionPooler(embed_dim=self.embed_dim, num_heads=12)
            if aggregation == "map"
            else None
        )

        self.classifier = ClassificationHead(
            embed_dim=self.embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            use_layer_norm=use_layer_norm,
        )

    def _apply_finetune_strategy(self, strategy: str, n_blocks: int):
        if strategy == "frozen":
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif strategy == "partial":
            for p in self.backbone.parameters():
                p.requires_grad = False
            if hasattr(self.backbone, "blocks"):
                total = len(self.backbone.blocks)
                start = max(0, total - n_blocks)
                for block in self.backbone.blocks[start:]:
                    for p in block.parameters():
                        p.requires_grad = True
            if hasattr(self.backbone, "norm"):
                for p in self.backbone.norm.parameters():
                    p.requires_grad = True
        elif strategy == "full":
            for p in self.backbone.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unknown finetune_strategy: {strategy}")

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.aggregation == "cls":
            return self.backbone(x)

        token_features = self.backbone.forward_features(x)
        if isinstance(token_features, torch.Tensor) and token_features.ndim == 3:
            num_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
            patch_tokens = token_features[:, num_prefix:, :]
            if hasattr(self.backbone, "norm") and callable(self.backbone.norm):
                patch_tokens = self.backbone.norm(patch_tokens)
            if self.aggregation == "map" and self.map_pooler is not None:
                return self.map_pooler(patch_tokens)
            return patch_tokens.mean(dim=1)
        return token_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.extract_features(x)
        return self.classifier(features)

    def get_parameter_groups(self, backbone_lr: float = 4.62e-5, head_lr: float = 2.66e-4) -> List[Dict]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = list(self.classifier.parameters())
        if self.map_pooler is not None:
            head_params.extend(list(self.map_pooler.parameters()))
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        groups.append({"params": head_params, "lr": head_lr})
        return groups

def build_dinov2_variant(
    config_id: str,
    num_classes: int = 3,
    hidden_dim: int = 256,
    dropout_rate: float = 0.173,
    pretrained: bool = True,
) -> DINOv2Classifier:
    if config_id not in DINOV2_COMPONENT_CONFIGS:
        raise ValueError(f"Unknown DINOv2 config_id '{config_id}'. Valid: {list(DINOV2_COMPONENT_CONFIGS.keys())}")
    c = DINOV2_COMPONENT_CONFIGS[config_id]
    return DINOv2Classifier(
        timm_model_name=c["timm_name"],
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        dropout_rate=dropout_rate,
        finetune_strategy="partial",
        unfreeze_last_n_blocks=c["n_blocks"],
        aggregation=c["aggregation"],
        img_size=c["img_size"],
        pretrained=pretrained,
    )
