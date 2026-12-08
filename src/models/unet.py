from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from src.models.attention import SpatialSelfAttention2d, _num_groups
from src.models.embeddings import LabelEmbedder, TimestepEmbedder


class ResnetBlock(nn.Module):
    """带时间/条件嵌入调制的二维残差卷积块。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        dropout: float = 0.0,
        is_residual: bool = True,
    ) -> None:
        super().__init__()
        self.is_residual = is_residual
        self.conv_1 = nn.Sequential(
            nn.GroupNorm(_num_groups(in_channels), in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, out_channels),
        )
        self.conv_2 = nn.Sequential(
            nn.GroupNorm(_num_groups(out_channels), out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        )
        self.skip_proj = (
            nn.Conv2d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor]) -> torch.Tensor:
        h = self.conv_1(x)
        if cond is not None:
            h = h + self.cond_proj(cond)[:, :, None, None]
        h = self.conv_2(h)
        if self.is_residual:
            return self.skip_proj(x) + h
        return h


class DownStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        res_num: int = 2,
        use_attn: bool = False,
        downsample: bool = True,
        dropout: float = 0.0,
        is_residual: bool = True,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        self.attns = nn.ModuleList()
        for i in range(res_num):
            ch_in = in_channels if i == 0 else out_channels
            self.blocks.append(
                ResnetBlock(
                    ch_in, out_channels, cond_dim, dropout=dropout, is_residual=is_residual
                )
            )
            self.attns.append(
                SpatialSelfAttention2d(out_channels, dropout=dropout)
                if use_attn
                else nn.Identity()
            )
        self.downsample = (
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
            if downsample
            else None
        )

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        for res_block, attn_block in zip(self.blocks, self.attns):
            x = res_block(x, cond)
            x = attn_block(x)
        skip = x
        if self.downsample is not None:
            x = self.downsample(x)
        return x, skip


class UpStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        res_num: int = 2,
        use_attn: bool = False,
        upsample: bool = True,
        dropout: float = 0.0,
        is_residual: bool = True,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList()
        self.attns = nn.ModuleList()
        for i in range(res_num):
            ch_in = in_channels if i == 0 else out_channels
            self.blocks.append(
                ResnetBlock(
                    ch_in, out_channels, cond_dim, dropout=dropout, is_residual=is_residual
                )
            )
            self.attns.append(
                SpatialSelfAttention2d(out_channels, dropout=dropout)
                if use_attn
                else nn.Identity()
            )
        self.upsample = (
            nn.ConvTranspose2d(out_channels, out_channels, kernel_size=2, stride=2)
            if upsample
            else None
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        for res_block, attn_block in zip(self.blocks, self.attns):
            x = res_block(x, cond)
            x = attn_block(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x


class Bottleneck(nn.Module):
    def __init__(
        self,
        channels: int,
        cond_dim: int,
        use_attn: bool = True,
        dropout: float = 0.0,
        is_residual: bool = True,
    ) -> None:
        super().__init__()
        self.res1 = ResnetBlock(
            channels, channels, cond_dim, dropout=dropout, is_residual=is_residual
        )
        self.attn = (
            SpatialSelfAttention2d(channels, dropout=dropout) if use_attn else nn.Identity()
        )
        self.res2 = ResnetBlock(
            channels, channels, cond_dim, dropout=dropout, is_residual=is_residual
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x = self.res1(x, cond)
        x = self.attn(x)
        return self.res2(x, cond)


class UNet(nn.Module):
    """统一的 UNet 主干网络，同时支持无条件/类别条件、离散 DDPM/连续 Flow Matching。"""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: Optional[int] = None,
        num_classes: Optional[int] = None,
        T: Optional[int] = 1000,
        steps: Sequence[int] = (1, 2, 4),
        hidden_size: int = 128,
        attn_step: Iterable[int] = (2, 4),
        has_residual: bool = True,
        num_resolution_blocks: int = 2,
        continuous_time: bool = True,
        time_scale: Optional[float] = None,
        dropout: float = 0.0,
        is_debug: bool = False,
    ) -> None:
        super().__init__()
        out_channels = out_channels if out_channels is not None else in_channels
        cond_dim = hidden_size * 4
        if time_scale is None:
            time_scale = 1000.0 if continuous_time else 1.0

        attn_set = set(attn_step)
        steps = tuple(steps)

        self.time_embedding = TimestepEmbedder(
            hidden_size=cond_dim, time_scale=time_scale
        )
        self.label_embedding = (
            LabelEmbedder(num_classes=num_classes, hidden_size=cond_dim)
            if num_classes is not None and num_classes > 0
            else None
        )

        self.first_conv = nn.Conv2d(
            in_channels, steps[0] * hidden_size, kernel_size=3, padding=1
        )

        self.down_stages = nn.ModuleList()
        for idx, step in enumerate(steps):
            ch_in = steps[idx - 1] * hidden_size if idx > 0 else steps[0] * hidden_size
            ch_out = step * hidden_size
            self.down_stages.append(
                DownStage(
                    in_channels=ch_in,
                    out_channels=ch_out,
                    cond_dim=cond_dim,
                    res_num=num_resolution_blocks,
                    use_attn=(step in attn_set),
                    downsample=(idx != len(steps) - 1),
                    dropout=dropout,
                    is_residual=has_residual,
                )
            )

        self.bottleneck = Bottleneck(
            channels=steps[-1] * hidden_size,
            cond_dim=cond_dim,
            use_attn=True,
            dropout=dropout,
            is_residual=has_residual,
        )

        self.up_stages = nn.ModuleList()
        rev_steps = list(reversed(steps))
        for idx, step in enumerate(rev_steps):
            ch_in = step * hidden_size * 2
            ch_out = (
                rev_steps[idx + 1] * hidden_size
                if idx < len(rev_steps) - 1
                else step * hidden_size
            )
            self.up_stages.append(
                UpStage(
                    in_channels=ch_in,
                    out_channels=ch_out,
                    cond_dim=cond_dim,
                    res_num=num_resolution_blocks,
                    use_attn=(step in attn_set),
                    upsample=(idx != len(rev_steps) - 1),
                    dropout=dropout,
                    is_residual=has_residual,
                )
            )

        out_ch_in = steps[0] * hidden_size
        out_conv = nn.Conv2d(out_ch_in, out_channels, kernel_size=3, padding=1)
        nn.init.zeros_(out_conv.weight)
        nn.init.zeros_(out_conv.bias)
        self.out = nn.Sequential(
            nn.GroupNorm(_num_groups(out_ch_in), out_ch_in),
            nn.SiLU(),
            out_conv,
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        conds: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b = x.shape[0]
        cond = self.time_embedding(t)
        if self.label_embedding is not None:
            cond = cond + self.label_embedding(
                conds, mask=mask, batch_size=b, device=x.device
            )

        x = self.first_conv(x)
        skips: List[torch.Tensor] = []
        for stage in self.down_stages:
            x, skip = stage(x, cond)
            skips.append(skip)

        x = self.bottleneck(x, cond)

        for stage, skip in zip(self.up_stages, reversed(skips)):
            x = stage(torch.cat([x, skip], dim=1), cond)

        return self.out(x)
