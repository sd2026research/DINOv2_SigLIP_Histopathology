import torch
import torch.nn as nn

class ClassificationHead(nn.Module):

    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 256,
        num_classes: int = 3,
        dropout_rate: float = 0.173,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        layers = []
        if use_layer_norm:
            layers.append(nn.LayerNorm(embed_dim))

        layers.extend([
            nn.Dropout(dropout_rate),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate / 2.0),
            nn.Linear(hidden_dim, num_classes),
        ])
        self.head = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)

class MultiheadAttentionPooler(nn.Module):

    def __init__(self, embed_dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.probe = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        bsz = patch_tokens.shape[0]
        query = self.probe.expand(bsz, -1, -1)
        attn_out, _ = self.attention(query, patch_tokens, patch_tokens, need_weights=False)
        x = query + attn_out
        x = x + self.mlp(self.norm(x))
        return x.squeeze(1)
