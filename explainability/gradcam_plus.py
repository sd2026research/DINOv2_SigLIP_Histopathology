from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

def get_gradcam_target_layer(model: nn.Module, model_family: str) -> nn.Module:
    if model_family.lower() == "dinov2":
        return model.backbone.blocks[-1].norm1
    vit = getattr(model.backbone, "vision_model", model.backbone)
    return vit.encoder.layers[-1].layer_norm1

class GradCAMPlusPlus:

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._handles = [
            self.target_layer.register_forward_hook(self._forward_hook),
            self.target_layer.register_full_backward_hook(self._backward_hook),
        ]

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
        image_size: Tuple[int, int] = (224, 224),
    ) -> np.ndarray:
        self.model.eval()
        inp = input_tensor.clone().detach().requires_grad_(True)
        output = self.model(inp)
        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())

        self.model.zero_grad()
        output[0, class_idx].backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            return np.zeros(image_size, dtype=np.float32)

        grads = self.gradients
        acts = self.activations
        if grads.ndim == 3:
            n_tokens = grads.shape[1]

            if int(np.sqrt(max(n_tokens - 1, 0))) ** 2 == (n_tokens - 1):
                grads = grads[:, 1:, :]
                acts = acts[:, 1:, :]

        g2 = grads ** 2
        g3 = grads ** 3
        sum_ag3 = (acts * g3).sum(dim=1, keepdim=True)
        alpha = g2 / (2.0 * g2 + sum_ag3 + 1e-8)
        weights = (alpha * torch.relu(grads)).sum(dim=-1)

        n_patches = weights.shape[1]
        grid = int(np.sqrt(n_patches))
        cam = weights[0, : grid * grid].reshape(grid, grid).cpu().numpy()
        cam = np.maximum(cam, 0.0)
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cv2.resize(cam, image_size, interpolation=cv2.INTER_CUBIC)

class AttentionRollout:

    def __init__(self, model: nn.Module, model_family: str = "dinov2", discard_ratio: float = 0.9, head_fusion: str = "mean"):
        self.model = model
        self.model_family = model_family.lower()
        self.discard_ratio = discard_ratio
        self.head_fusion = head_fusion
        self.attention_maps: List[torch.Tensor] = []
        self._handles = []

    def _register_hooks(self):
        self._handles = []
        self.attention_maps = []

        def hook_fn(module, inputs, output):

            if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
                self.attention_maps.append(output[1].detach().cpu())
            elif isinstance(output, torch.Tensor) and output.ndim == 4:
                self.attention_maps.append(output.detach().cpu())

        if self.model_family == "dinov2":
            for block in self.model.backbone.blocks:
                if hasattr(block, "attn"):
                    self._handles.append(block.attn.register_forward_hook(hook_fn))
        else:
            vit = getattr(self.model.backbone, "vision_model", self.model.backbone)
            for layer in vit.encoder.layers:
                if hasattr(layer, "self_attn"):
                    self._handles.append(layer.self_attn.register_forward_hook(hook_fn))

    def _remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def generate(self, input_tensor: torch.Tensor, image_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        self._register_hooks()
        with torch.no_grad():
            if self.model_family == "siglip":
                outputs = self.model.backbone(pixel_values=input_tensor, output_attentions=True)
                if getattr(outputs, "attentions", None):
                    self.attention_maps = [a.detach().cpu() for a in outputs.attentions]
            else:
                self.model(input_tensor)
        self._remove_hooks()

        if not self.attention_maps:
            return np.zeros(image_size, dtype=np.float32)

        result = torch.eye(self.attention_maps[0].shape[-1])
        for attn in self.attention_maps:
            attn = attn[0]
            if self.head_fusion == "max":
                fused = attn.max(dim=0).values
            elif self.head_fusion == "min":
                fused = attn.min(dim=0).values
            else:
                fused = attn.mean(dim=0)

            flat = fused.flatten()
            k = max(1, int(self.discard_ratio * flat.numel()))
            thresh = flat.kthvalue(k).values
            fused = torch.where(fused > thresh, fused, torch.zeros_like(fused))
            fused = fused + torch.eye(fused.shape[0])
            fused = fused / (fused.sum(dim=-1, keepdim=True) + 1e-8)
            result = torch.matmul(fused, result)

        n_tokens = result.shape[-1]
        if int(np.sqrt(max(n_tokens - 1, 0))) ** 2 == (n_tokens - 1):
            mask = result[0, 1:]
        else:
            mask = result.mean(dim=0)

        grid = int(np.sqrt(mask.shape[0]))
        mask_np = mask[: grid * grid].reshape(grid, grid).numpy()
        mask_np = (mask_np - mask_np.min()) / (mask_np.max() - mask_np.min() + 1e-8)
        return cv2.resize(mask_np, image_size, interpolation=cv2.INTER_CUBIC)

def save_explainability_figure(
    original_image: np.ndarray,
    gradcam_heatmap: np.ndarray,
    rollout_mask: np.ndarray,
    pred_label: str,
    confidence: float,
    save_path: Path,
):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original_image)
    axes[0].set_title("Original")
    axes[0].axis("off")

    axes[1].imshow(original_image)
    axes[1].imshow(gradcam_heatmap, cmap="jet", alpha=0.45)
    axes[1].set_title(f"Grad-CAM++\nPred: {pred_label} ({100 * confidence:.1f}%)")
    axes[1].axis("off")

    axes[2].imshow(original_image)
    axes[2].imshow(rollout_mask, cmap="jet", alpha=0.45)
    axes[2].set_title("Attention Rollout")
    axes[2].axis("off")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
