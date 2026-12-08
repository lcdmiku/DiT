import contextlib
from typing import Any, Dict, Iterator

import torch
import torch.nn as nn


class EMA:
    """模型权重的指数滑动平均 (Exponential Moving Average)，带步数自适应预热。"""

    def __init__(self, model: nn.Module, decay: float = 0.9999) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"EMA decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            name: param.detach().clone().float()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.num_updates += 1
        effective_decay = min(
            self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates)
        )
        one_minus_decay = 1.0 - effective_decay

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.shadow:
                self.shadow[name] = param.detach().clone().float()
                continue
            shadow_param = self.shadow[name]
            if shadow_param.device != param.device:
                shadow_param = shadow_param.to(param.device)
                self.shadow[name] = shadow_param
            shadow_param.mul_(effective_decay).add_(
                param.detach().float(), alpha=one_minus_decay
            )

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        """将 EMA 权重覆盖写入目标模型。"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                param.data.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))

    @contextlib.contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """上下文管理器：临时切换为 EMA 权重（用于验证或采样），退出时自动恢复训练权重。"""
        backup: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    backup[name] = param.detach().clone()
                    param.data.copy_(
                        self.shadow[name].to(device=param.device, dtype=param.dtype)
                    )
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.data.copy_(backup[name])

    def state_dict(self) -> Dict[str, Any]:
        return {
            "decay": self.decay,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.decay = float(state_dict.get("decay", self.decay))
        self.num_updates = int(state_dict.get("num_updates", 0))
        loaded_shadow = state_dict.get("shadow", {})
        for name, tensor in loaded_shadow.items():
            if name in self.shadow:
                self.shadow[name] = tensor.to(
                    device=self.shadow[name].device, dtype=torch.float32
                )
            else:
                self.shadow[name] = tensor.float()
