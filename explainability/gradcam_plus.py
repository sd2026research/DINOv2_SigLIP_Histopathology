from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_gradcam_target_layer(model: nn.Module, model_family: str) -> nn.Module:
    """Return the first LayerNorm of the final transformer block (Section 3.10)."""
    if model_family.lower() == "dinov2":
        return model.backbone.blocks[-1].norm1
    vit = getattr(model.backbone, "vision_model", model.backbone)
    return vit.encoder.layers[-1].layer_norm1


class GradCAMPlusPlus:
    """Token-level Grad-CAM++ for Vision Transformers following Equations (10)-(11).

    Given patch-token activations A (B, N, C) and gradients g = d(y^c)/dA (B, N, C)
    from the target layer (excluding the [CLS] token when present):
      alpha = g^2 / (2 * g^2 + sum_{tokens}(A * g^3) + eps)
      w_k^c = sum_{tokens}(alpha * ReLU(g))                     (Eq. 11)
      L_{ij}^c = ReLU(sum_k w_k^c * A_{ij}^k)                   (Eq. 10)
    """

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
        self.gradients = None
        self.activations = None

        inp = input_tensor.clone().detach().requires_grad_(True)
        output = self.model(inp)
        if class_idx is None:
            class_idx = int(output.argmax(dim=1).item())

        self.model.zero_grad()
        output[0, class_idx].backward()

        if self.gradients is None or self.activations is None:
            raise RuntimeError(
                "Grad-CAM++ hooks did not capture activations/gradients at the target layer."
            )

        grads = self.gradients  # (B, N_tokens, C)
        acts = self.activations  # (B, N_tokens, C)
        if grads.ndim == 3:
            n_tokens = grads.shape[1]
            # Exclude [CLS] (and any additional prefix tokens if present) when patch count is square.
            num_prefix = getattr(getattr(self.model, "backbone", None), "num_prefix_tokens", 1)
            if num_prefix > 0 and int(np.sqrt(max(n_tokens - num_prefix, 0))) ** 2 == (n_tokens - num_prefix):
                grads = grads[:, num_prefix:, :]
                acts = acts[:, num_prefix:, :]
            elif int(np.sqrt(max(n_tokens - 1, 0))) ** 2 == (n_tokens - 1):
                grads = grads[:, 1:, :]
                acts = acts[:, 1:, :]

        # Eq. (11): channel-wise weights w_k^c summed over spatial patch tokens (dim=1).
        g2 = grads ** 2
        g3 = grads ** 3
        sum_ag3 = (acts * g3).sum(dim=1, keepdim=True)
        denom = 2.0 * g2 + sum_ag3
        alpha = torch.where(denom != 0, g2 / (denom + 1e-8), torch.zeros_like(g2))
        weights = (alpha * F.relu(grads)).sum(dim=1, keepdim=True)  # (B, 1, C)

        # Eq. (10): weighted combination of activations summed over channels (dim=-1).
        cam_tokens = F.relu((weights * acts).sum(dim=-1))  # (B, N_patches)

        n_patches = cam_tokens.shape[1]
        grid = int(np.sqrt(n_patches))
        cam = cam_tokens[0, : grid * grid].reshape(grid, grid).detach().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        return np.clip(cv2.resize(cam, image_size, interpolation=cv2.INTER_CUBIC), 0.0, 1.0)


class AttentionRollout:
    """Attention Rollout (Abnar & Zuidema, 2020) for DINOv2 and SigLIP (Section 3.10).

    For each transformer block:
      1. Average attention matrices across heads (or max/min).
      2. Discard the lowest ``discard_ratio`` (default 90%) of attention values.
      3. Add the identity matrix to account for residual connections.
      4. Row-normalize and multiply across all blocks.

    For DINOv2 (with [CLS] token), extracts rollout from [CLS] to patch tokens.
    For SigLIP (no [CLS] token), averages rollout over all patch tokens.
    """

    def __init__(
        self,
        model: nn.Module,
        model_family: str = "dinov2",
        discard_ratio: float = 0.9,
        head_fusion: str = "mean",
    ):
        self.model = model
        self.model_family = model_family.lower()
        self.discard_ratio = discard_ratio
        self.head_fusion = head_fusion
        self.attention_maps: List[torch.Tensor] = []
        self._handles = []

    def _compute_timm_attn_weights(self, attn_module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Compute explicit (B, H, N, N) attention weights from a timm Attention block.

        Works regardless of whether timm uses fused SDPA or standard attention.
        """
        bsz, n_tokens, channels = x.shape
        qkv = attn_module.qkv(x).reshape(
            bsz, n_tokens, 3, attn_module.num_heads, channels // attn_module.num_heads
        )
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]
        if hasattr(attn_module, "q_norm"):
            q = attn_module.q_norm(q)
        if hasattr(attn_module, "k_norm"):
            k = attn_module.k_norm(k)
        scale = getattr(attn_module, "scale", (channels // attn_module.num_heads) ** -0.5)
        attn = (q @ k.transpose(-2, -1)) * scale
        return attn.softmax(dim=-1)

    def _compute_siglip_attn_weights(self, attn_module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Compute explicit (B, H, N, N) attention weights from a HF SiglipAttention block.

        Works across transformers 4.x and 5.x regardless of sdpa/eager/flash attention.
        """
        bsz, n_tokens, channels = x.shape
        num_heads = getattr(attn_module, "num_heads", None)
        if num_heads is None:
            num_heads = attn_module.config.num_attention_heads
        head_dim = getattr(attn_module, "head_dim", channels // num_heads)
        scale = getattr(attn_module, "scale", getattr(attn_module, "scaling", head_dim ** -0.5))

        q = attn_module.q_proj(x).view(bsz, n_tokens, num_heads, head_dim).transpose(1, 2)
        k = attn_module.k_proj(x).view(bsz, n_tokens, num_heads, head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * scale
        return attn.softmax(dim=-1)

    def _register_hooks(self):
        self._handles = []
        self.attention_maps = []

        if self.model_family == "dinov2":
            def dinov2_hook(module, inputs, output):
                if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
                    self.attention_maps.append(output[1].detach().cpu())
                elif isinstance(output, torch.Tensor) and output.ndim == 4:
                    self.attention_maps.append(output.detach().cpu())
                elif inputs and isinstance(inputs[0], torch.Tensor) and hasattr(module, "qkv"):
                    attn = self._compute_timm_attn_weights(module, inputs[0])
                    self.attention_maps.append(attn.detach().cpu())

            for block in self.model.backbone.blocks:
                if hasattr(block, "attn"):
                    self._handles.append(block.attn.register_forward_hook(dinov2_hook))
        else:
            def siglip_hook(module, inputs, kwargs, output):
                if isinstance(output, tuple) and len(output) >= 2 and output[1] is not None:
                    self.attention_maps.append(output[1].detach().cpu())
                elif isinstance(output, torch.Tensor) and output.ndim == 4:
                    self.attention_maps.append(output.detach().cpu())
                else:
                    hidden = inputs[0] if (inputs and isinstance(inputs[0], torch.Tensor)) else kwargs.get("hidden_states")
                    if isinstance(hidden, torch.Tensor) and hasattr(module, "q_proj") and hasattr(module, "k_proj"):
                        attn = self._compute_siglip_attn_weights(module, hidden)
                        self.attention_maps.append(attn.detach().cpu())

            vit = getattr(self.model.backbone, "vision_model", self.model.backbone)
            for layer in vit.encoder.layers:
                if hasattr(layer, "self_attn"):
                    self._handles.append(layer.self_attn.register_forward_hook(siglip_hook, with_kwargs=True))

    def _remove_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def generate(self, input_tensor: torch.Tensor, image_size: Tuple[int, int] = (224, 224)) -> np.ndarray:
        self._register_hooks()
        try:
            with torch.no_grad():
                if self.model_family == "siglip":
                    self.model.backbone(pixel_values=input_tensor)
                else:
                    self.model(input_tensor)
        finally:
            self._remove_hooks()

        if not self.attention_maps:
            raise RuntimeError(
                f"AttentionRollout captured no attention maps for model_family='{self.model_family}'."
            )

        result = torch.eye(self.attention_maps[0].shape[-1], dtype=torch.float32)
        for attn in self.attention_maps:
            attn = attn[0].float()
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
            fused = fused + torch.eye(fused.shape[0], dtype=fused.dtype)
            fused = fused / (fused.sum(dim=-1, keepdim=True) + 1e-8)
            result = torch.matmul(fused, result)

        n_tokens = result.shape[-1]
        num_prefix = getattr(getattr(self.model, "backbone", None), "num_prefix_tokens", 1)
        if self.model_family == "dinov2" and int(np.sqrt(max(n_tokens - num_prefix, 0))) ** 2 == (n_tokens - num_prefix):
            mask = result[0, num_prefix:]
        elif int(np.sqrt(max(n_tokens - 1, 0))) ** 2 == (n_tokens - 1):
            mask = result[0, 1:]
        else:
            # SigLIP has no [CLS] token: average rollout over all patch tokens.
            mask = result.mean(dim=0)

        grid = int(np.sqrt(mask.shape[0]))
        mask_np = mask[: grid * grid].reshape(grid, grid).numpy().astype(np.float32)
        mask_min, mask_max = float(mask_np.min()), float(mask_np.max())
        if mask_max > mask_min:
            mask_np = (mask_np - mask_min) / (mask_max - mask_min)
        else:
            mask_np = np.zeros_like(mask_np)
        return np.clip(cv2.resize(mask_np, image_size, interpolation=cv2.INTER_CUBIC), 0.0, 1.0)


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
