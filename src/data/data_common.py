from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np
import torch
from torch.utils.data.dataloader import DataLoader
from torch.utils.data.dataset import Dataset


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """将 [-1, 1] 范围的图像张量反归一化并截断到 [0, 1]，可直接用于 save_image。"""
    return (tensor.clamp(-1.0, 1.0) + 1.0) * 0.5


class ImageTransformation:
    """将单张 [-1, 1] 的 (C, H, W) 张量转换为 uint8 numpy 图像，兼容 matplotlib 与 PIL。"""

    def __call__(self, tensor: torch.Tensor) -> np.ndarray:
        if tensor.ndim != 3:
            raise ValueError(f"Expected 3D tensor (C, H, W), got shape {tuple(tensor.shape)}")
        img = (denormalize(tensor) * 255.0).round().to(torch.uint8)
        img = img.permute(1, 2, 0).detach().cpu().numpy()
        if img.shape[-1] == 1:
            img = img.squeeze(-1)
        return img


@dataclass
class DataPack:
    train_dataset: Dataset
    train_loader: DataLoader
    val_dataset: Dataset
    val_loader: DataLoader
    transform_to_tensor: Any
    transform_to_pil: Any
    in_channels: int
    out_channels: int
    num_classes: int
    recommended_steps: Tuple[int, ...]
    recommended_attn_step_indexes: List[int]
    image_size: Tuple[int, int, int] = (3, 32, 32)
