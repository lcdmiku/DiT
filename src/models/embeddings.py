import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class TimestepEmbedder(nn.Module):
    """将连续或离散标量时间步编码为向量表示。

    对于 Flow Matching 的连续时间 t in [0, 1]，默认使用 time_scale=1000.0 将其映射到 [0, 1000]，
    避免正余弦高频通道退化为近似常数；对于离散 DDPM 的整数步 t in [1, T]，可设 time_scale=1.0。
    """

    def __init__(
        self,
        hidden_size: int,
        frequency_embedding_size: int = 256,
        time_scale: float = 1000.0,
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.time_scale = time_scale

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
        t = t.reshape(-1).float()
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / max(half, 1)
        )
        args = t[:, None] * freqs[None, :]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2 == 1:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        scaled_t = t.reshape(-1).float() * self.time_scale
        t_freq = self.timestep_embedding(scaled_t, self.frequency_embedding_size)
        return self.mlp(t_freq)


class LabelEmbedder(nn.Module):
    """类别条件嵌入器，包含一个专用的可学习无条件空类别（null token, index = num_classes）以支持 CFG。"""

    def __init__(self, num_classes: int, hidden_size: int) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)

    def forward(
        self,
        labels: Optional[torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        batch_size: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if labels is None:
            if batch_size is None or device is None:
                raise ValueError("When labels is None, batch_size and device must be provided.")
            null_ids = torch.full((batch_size,), self.num_classes, dtype=torch.long, device=device)
            return self.embedding_table(null_ids)

        labels = labels.reshape(-1).long()
        if mask is not None:
            keep = mask.reshape(-1).bool()
            null_ids = torch.full_like(labels, self.num_classes)
            labels = torch.where(keep, labels, null_ids)
        return self.embedding_table(labels)


def build_2d_sincos_pos_embed(
    embed_dim: int,
    grid_h: int,
    grid_w: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """动态生成 [1, grid_h * grid_w, embed_dim] 的二维正余弦绝对位置编码。"""
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim must be divisible by 4 for 2D sin-cos pos_embed, got {embed_dim}")

    quarter = embed_dim // 4
    omega = torch.exp(
        -math.log(10000.0) * torch.arange(quarter, dtype=torch.float32, device=device) / max(quarter, 1)
    )
    grid_y = torch.arange(grid_h, dtype=torch.float32, device=device)
    grid_x = torch.arange(grid_w, dtype=torch.float32, device=device)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
    pos_embed = torch.cat(
        [torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)],
        dim=-1,
    )
    return pos_embed.unsqueeze(0).to(dtype=dtype)


class RotaryEmbedding2D(nn.Module):
    """二维轴向旋转位置编码 (2D Axial RoPE)。

    将可旋转通道一分为二：一半编码行坐标 y (0..Hp-1)，另一半编码列坐标 x (0..Wp-1)，
    始终以 float32 计算三角函数缓存后再转换回输入张量精度。
    """

    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rot_dim = (head_dim // 4) * 4
        self.axis_pairs = self.rot_dim // 4
        if self.axis_pairs > 0:
            inv_freq = 1.0 / (
                theta ** (torch.arange(0, self.axis_pairs, dtype=torch.float32) / self.axis_pairs)
            )
        else:
            inv_freq = torch.empty(0, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cache: Dict[Tuple[int, int, torch.device], Tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_cos_sin(
        self, hp: int, wp: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (hp, wp, device)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        grid_y = torch.arange(hp, device=device, dtype=torch.float32)
        grid_x = torch.arange(wp, device=device, dtype=torch.float32)
        yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")

        freqs_y = yy.reshape(-1, 1) * inv_freq.reshape(1, -1)  # [N, axis_pairs]
        freqs_x = xx.reshape(-1, 1) * inv_freq.reshape(1, -1)  # [N, axis_pairs]
        freqs = torch.cat([freqs_y, freqs_x], dim=-1)          # [N, rot_dim // 2]

        cos = freqs.cos()[None, None, :, :]  # [1, 1, N, rot_dim // 2]
        sin = freqs.sin()[None, None, :, :]  # [1, 1, N, rot_dim // 2]
        self._cache[key] = (cos, sin)
        return cos, sin

    def _apply_rotary(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        if self.rot_dim == 0:
            return x
        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)
        x_rot = x[..., : self.rot_dim]
        x1, x2 = x_rot.chunk(2, dim=-1)
        rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        if self.rot_dim == self.head_dim:
            return rotated
        return torch.cat([rotated, x[..., self.rot_dim :]], dim=-1)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, hp: int, wp: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """对形状为 [B, n_heads, Hp * Wp, head_dim] 的 q, k 施加 2D RoPE。"""
        cos, sin = self._get_cos_sin(hp, wp, q.device)
        return self._apply_rotary(q, cos, sin), self._apply_rotary(k, cos, sin)
