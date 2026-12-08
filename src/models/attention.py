from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.embeddings import RotaryEmbedding2D


class MultiheadSelfAttention(nn.Module):
    """基于 PyTorch SDPA (FlashAttention) 的高效多头自注意力，可选 2D Axial RoPE。"""

    def __init__(
        self,
        hidden_size: int,
        n_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        if hidden_size % n_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by n_heads ({n_heads})"
            )
        self.n_heads = n_heads
        self.head_dim = hidden_size // n_heads
        self.attn_drop = attn_drop

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=qkv_bias)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = RotaryEmbedding2D(self.head_dim) if use_rope else None

    def forward(
        self,
        x: torch.Tensor,
        hp: Optional[int] = None,
        wp: Optional[int] = None,
    ) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # [B, n_heads, N, head_dim]

        if self.rope is not None and hp is not None and wp is not None:
            q, k = self.rope(q, k, hp, wp)

        drop_p = self.attn_drop if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        out = out.transpose(1, 2).reshape(b, n, c)
        out = self.proj(out)
        return self.proj_drop(out)


def _num_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class SpatialSelfAttention2d(nn.Module):
    """用于 UNet 特征图 [B, C, H, W] 的残差二维空间自注意力模块。"""

    def __init__(self, channels: int, n_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        if channels % n_heads != 0:
            n_heads = _num_groups(channels, max_groups=n_heads)
        self.norm = nn.GroupNorm(_num_groups(channels), channels)
        self.attn = MultiheadSelfAttention(
            hidden_size=channels,
            n_heads=n_heads,
            attn_drop=dropout,
            proj_drop=dropout,
            use_rope=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = self.norm(x).flatten(2).transpose(1, 2)  # [B, H*W, C]
        tokens = self.attn(tokens, h, w)
        return x + tokens.transpose(1, 2).reshape(b, c, h, w)
