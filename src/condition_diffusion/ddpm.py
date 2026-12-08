from typing import Optional, Union

import torch
import torch.nn as nn

from src.generative.ddpm import DDPM as _BaseDDPM


class DDPM(_BaseDDPM):
    """带类别条件与 CFG 引导的离散时间 DDPM 封装。"""

    def __init__(
        self,
        p_cond: float = 0.9,
        T: int = 1000,
        eps_model: Optional[nn.Module] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__(
            T=T,
            eps_model=eps_model,
            device=device,
            p_cond=p_cond,
            conditional=True,
        )


__all__ = ["DDPM"]
