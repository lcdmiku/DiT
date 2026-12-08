from typing import Iterable, Optional, Sequence

from src.models.unet import UNet as _BaseUNet


class UNet(_BaseUNet):
    """用于连续时间 Flow Matching 的条件/无条件 UNet 封装 (默认 continuous_time=True, time_scale=1000.0)。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        num_classes: Optional[int] = None,
        T: Optional[int] = 1000,
        steps: Sequence[int] = (1, 2, 4),
        hidden_size: int = 128,
        attn_step: Iterable[int] = (1,),
        has_residual: bool = True,
        num_resolution_blocks: int = 2,
        dropout: float = 0.0,
        is_debug: bool = False,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            num_classes=num_classes,
            T=T,
            steps=steps,
            hidden_size=hidden_size,
            attn_step=attn_step,
            has_residual=has_residual,
            num_resolution_blocks=num_resolution_blocks,
            continuous_time=True,
            dropout=dropout,
            is_debug=is_debug,
        )


__all__ = ["UNet"]
