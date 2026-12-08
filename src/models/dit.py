from typing import Optional, Tuple

import torch
import torch.nn as nn

from src.models.attention import MultiheadSelfAttention
from src.models.embeddings import (
    LabelEmbedder,
    TimestepEmbedder,
    build_2d_sincos_pos_embed,
)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class PatchEmbed(nn.Module):
    """将图像 [B, C, H, W] 切分为 Patch 序列 [B, Hp * Wp, D]。"""

    def __init__(self, in_channels: int, patch_size: int = 2, hidden_size: int = 384) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, hidden_size, kernel_size=patch_size, stride=patch_size, bias=True
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        _, _, h, w = x.shape
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError(
                f"Input spatial size ({h}, {w}) must be divisible by patch_size={self.patch_size}"
            )
        x = self.proj(x)
        _, _, hp, wp = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, Hp * Wp, D]
        return x, hp, wp


class FeedForward(nn.Module):
    """标准 Transformer 前馈网络 (MLP)。"""

    def __init__(
        self, hidden_size: int, mlp_ratio: float = 4.0, dropout: float = 0.0
    ) -> None:
        super().__init__()
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden, bias=True),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, hidden_size, bias=True),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DiTBlock(nn.Module):
    """带 AdaLN-Zero 条件调制的标准 DiT Transformer Block。"""

    def __init__(
        self,
        hidden_size: int,
        n_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = MultiheadSelfAttention(
            hidden_size=hidden_size,
            n_heads=n_heads,
            attn_drop=dropout,
            proj_drop=dropout,
            use_rope=use_rope,
        )
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.mlp = FeedForward(hidden_size=hidden_size, mlp_ratio=mlp_ratio, dropout=dropout)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa), hp, wp
        )
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return x


class FinalLayer(nn.Module):
    """DiT 末端输出层：无仿射 LayerNorm + AdaLN 调制 + 零初始化线性投影 + Unpatchify。"""

    def __init__(self, hidden_size: int, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.out_channels = out_channels
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels, bias=True
        )

    def unpatchify(self, x: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
        b = x.shape[0]
        p = self.patch_size
        c = self.out_channels
        x = x.reshape(b, hp, wp, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()
        return x.reshape(b, c, hp * p, wp * p)

    def forward(self, x: torch.Tensor, c: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return self.unpatchify(x, hp, wp)


class DiT(nn.Module):
    """Diffusion / Flow-Matching Transformer (DiT)。

    支持类别条件（带 CFG 可学习空类别 token）与无条件建模，
    集成 2D Sin-Cos 位置编码 + 2D Axial RoPE + FlashAttention (SDPA) + 标准 AdaLN-Zero 初始化。
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: Optional[int] = None,
        num_classes: Optional[int] = 10,
        patch_size: int = 2,
        hidden_size: int = 384,
        num_encoder: int = 12,
        n_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        time_scale: float = 1000.0,
        use_rope: bool = True,
        use_pos_embed: bool = True,
        # 以下参数仅为兼容旧版 Notebook 调用签名而保留
        T: Optional[int] = None,
        steps: Optional[Tuple[int, ...]] = None,
        has_residual: bool = True,
        is_debug: bool = False,
    ) -> None:
        super().__init__()
        out_channels = out_channels if out_channels is not None else in_channels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.use_pos_embed = use_pos_embed and (hidden_size % 4 == 0)

        self.patch_emb = PatchEmbed(
            in_channels=in_channels, patch_size=patch_size, hidden_size=hidden_size
        )
        self.time_embedding = TimestepEmbedder(
            hidden_size=hidden_size, time_scale=time_scale
        )
        self.label_embedding = (
            LabelEmbedder(num_classes=num_classes, hidden_size=hidden_size)
            if num_classes is not None and num_classes > 0
            else None
        )

        self.blocks = nn.ModuleList([
            DiTBlock(
                hidden_size=hidden_size,
                n_heads=n_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                use_rope=use_rope,
            )
            for _ in range(num_encoder)
        ])
        self.final_layer = FinalLayer(
            hidden_size=hidden_size, patch_size=patch_size, out_channels=out_channels
        )

        self.initialize_weights()

    def initialize_weights(self) -> None:
        def _basic_init(module: nn.Module) -> None:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(_basic_init)

        # PatchEmbed 卷积层按 Linear 方式做 Xavier 初始化
        w = self.patch_emb.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        if self.patch_emb.proj.bias is not None:
            nn.init.zeros_(self.patch_emb.proj.bias)

        # 时间步与类别嵌入正态初始化
        nn.init.normal_(self.time_embedding.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embedding.mlp[2].weight, std=0.02)
        if self.label_embedding is not None:
            nn.init.normal_(self.label_embedding.embedding_table.weight, std=0.02)

        # AdaLN-Zero 与 FinalLayer 零初始化
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)

        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        conds: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = x.shape[0]
        tokens, hp, wp = self.patch_emb(x)
        if self.use_pos_embed:
            tokens = tokens + build_2d_sincos_pos_embed(
                self.hidden_size, hp, wp, device=tokens.device, dtype=tokens.dtype
            )

        c = self.time_embedding(t)
        if self.label_embedding is not None:
            y = self.label_embedding(conds, mask=mask, batch_size=b, device=x.device)
            c = c + y

        for block in self.blocks:
            tokens = block(tokens, c, hp, wp)

        return self.final_layer(tokens, c, hp, wp)
