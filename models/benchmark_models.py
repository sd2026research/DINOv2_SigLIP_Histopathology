"""Benchmark baseline models (ResNet-50, Phikon, UNI) using the shared head (Section 3.7, Table 11)."""

from typing import Dict, List

import timm
import torch
import torch.nn as nn

from models.common import ClassificationHead

BENCHMARK_SPECS: Dict[str, Dict] = {
    "resnet50": {
        "source": "timm",
        "model_id": "resnet50",
        "default_unfreeze_stages": 3,  # layer2+layer3+layer4 for partial fine-tuning
        "description": "ResNet-50 CNN baseline",
    },
    "phikon": {
        "source": "hf_vit",
        "model_id": "owkin/phikon",
        "default_unfreeze_blocks": 6,  # last 6 of 12 transformer blocks
        "description": "Phikon pathology foundation model (ViT-B/16)",
    },
    "uni": {
        "source": "timm",
        "model_id": "hf-hub:MahmoodLab/UNI",
        "default_unfreeze_blocks": 12,  # last 12 of 24 transformer blocks
        "description": "UNI pathology foundation model (ViT-L/16, gated HF access)",
    },
}


class BenchmarkClassifier(nn.Module):
    """Unified wrapper for ResNet-50, Phikon, and UNI with the shared ClassificationHead."""

    def __init__(
        self,
        model_name: str,
        num_classes: int = 3,
        hidden_dim: int = 256,
        dropout_rate: float = 0.173,
        finetune_strategy: str = "partial",
        unfreeze_last_n_blocks: int = -1,
        use_layer_norm: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        self.model_name = model_name.lower()
        if self.model_name not in BENCHMARK_SPECS:
            raise ValueError(
                f"Unsupported benchmark '{model_name}'. Valid: {list(BENCHMARK_SPECS.keys())}"
            )
        spec = BENCHMARK_SPECS[self.model_name]
        self.source = spec["source"]
        self.finetune_strategy = finetune_strategy

        if self.source == "hf_vit":
            from transformers import ViTConfig, ViTModel

            if pretrained:
                self.backbone = ViTModel.from_pretrained(spec["model_id"], add_pooling_layer=False)
            else:
                self.backbone = ViTModel(ViTConfig.from_pretrained(spec["model_id"]), add_pooling_layer=False)
            self.embed_dim = self.backbone.config.hidden_size
        elif self.model_name == "uni":
            self.backbone = timm.create_model(
                spec["model_id"],
                pretrained=pretrained,
                num_classes=0,
                init_values=1e-5,
                dynamic_img_size=True,
            )
            self.embed_dim = self.backbone.num_features
        else:
            self.backbone = timm.create_model(
                spec["model_id"],
                pretrained=pretrained,
                num_classes=0,
            )
            self.embed_dim = self.backbone.num_features

        if unfreeze_last_n_blocks < 0:
            unfreeze_last_n_blocks = spec.get(
                "default_unfreeze_blocks", spec.get("default_unfreeze_stages", 6)
            )
        self._apply_finetune_strategy(finetune_strategy, unfreeze_last_n_blocks)

        self.classifier = ClassificationHead(
            embed_dim=self.embed_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            use_layer_norm=use_layer_norm,
        )

    def _apply_finetune_strategy(self, strategy: str, n_units: int):
        if strategy == "frozen":
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif strategy == "full":
            for p in self.backbone.parameters():
                p.requires_grad = True
        elif strategy == "partial":
            for p in self.backbone.parameters():
                p.requires_grad = False
            if self.model_name == "resnet50":
                stages = [self.backbone.layer1, self.backbone.layer2, self.backbone.layer3, self.backbone.layer4]
                for stage in stages[max(0, len(stages) - n_units):]:
                    for p in stage.parameters():
                        p.requires_grad = True
            elif self.source == "hf_vit":
                layers = self.backbone.encoder.layer
                for layer in layers[max(0, len(layers) - n_units):]:
                    for p in layer.parameters():
                        p.requires_grad = True
                if hasattr(self.backbone, "layernorm") and self.backbone.layernorm is not None:
                    for p in self.backbone.layernorm.parameters():
                        p.requires_grad = True
            else:
                blocks = self.backbone.blocks
                for block in blocks[max(0, len(blocks) - n_units):]:
                    for p in block.parameters():
                        p.requires_grad = True
                if hasattr(self.backbone, "norm") and self.backbone.norm is not None:
                    for p in self.backbone.norm.parameters():
                        p.requires_grad = True
        else:
            raise ValueError(f"Unknown finetune_strategy: {strategy}")

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        if self.source == "hf_vit":
            outputs = self.backbone(pixel_values=x)
            return outputs.last_hidden_state[:, 0, :]
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.extract_features(x))

    def get_parameter_groups(self, backbone_lr: float = 4.62e-5, head_lr: float = 2.66e-4) -> List[Dict]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = list(self.classifier.parameters())
        groups = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        groups.append({"params": head_params, "lr": head_lr})
        return groups
