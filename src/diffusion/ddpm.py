from typing import Optional, Union

import torch
import torch.nn as nn

from src.generative.ddpm import DDPM as _BaseDDPM


class DDPM(_BaseDDPM):
    """无条件离散时间 DDPM 封装。"""

    def __init__(
        self,
        T: int = 1000,
        eps_model: Optional[nn.Module] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__(
            T=T,
            eps_model=eps_model,
            device=device,
            conditional=False,
        )


__all__ = ["DDPM"]
