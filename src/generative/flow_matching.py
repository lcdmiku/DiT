import inspect
from typing import Any, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn


def _detect_conditional(eps_model: nn.Module) -> bool:
    if hasattr(eps_model, "label_embedding"):
        return getattr(eps_model, "label_embedding") is not None
    if hasattr(eps_model, "condition_embedding"):
        return getattr(eps_model, "condition_embedding") is not None
    sig = inspect.signature(eps_model.forward)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    return len(params) >= 3


def _prepare_classes(
    classes: Optional[Union[int, Sequence[int], torch.Tensor]],
    n_samples: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if classes is None:
        return None
    if isinstance(classes, int):
        return torch.full((n_samples,), classes, dtype=torch.long, device=device)
    cls_tensor = torch.as_tensor(classes, dtype=torch.long, device=device).reshape(-1)
    if cls_tensor.numel() == 1 and n_samples > 1:
        cls_tensor = cls_tensor.expand(n_samples).clone()
    if cls_tensor.numel() != n_samples:
        raise ValueError(
            f"Length of classes ({cls_tensor.numel()}) must match n_samples ({n_samples})"
        )
    return cls_tensor


class FlowMatch(nn.Module):
    """条件/无条件 Rectified Flow Matching 生成框架。

    插值路径: x_t = (1 - t) * x_0 + t * x_1,  其中 x_0 为真实图像, x_1 ~ N(0, I)。
    目标速度场: v_t = dx_t / dt = x_1 - x_0。
    采样过程从 t = 1 积分至 t = 0，支持 Euler (一阶) 与 Midpoint / Heun (二阶) ODE 求解器及批量化 CFG。
    """

    def __init__(
        self,
        p_cond: float = 0.9,
        T: int = 100,
        time_shift: float = 1.0,
        eps_model: Optional[nn.Module] = None,
        device: Optional[Union[str, torch.device]] = None,
        conditional: Optional[bool] = None,
        time_dist: str = "logit_normal",
        logit_mean: float = 0.0,
        logit_std: float = 1.0,
        uniform_prob: float = 0.1,
    ) -> None:
        super().__init__()
        if eps_model is None:
            raise ValueError("eps_model must be provided to FlowMatch")
        if not (0.0 <= p_cond <= 1.0):
            raise ValueError(f"p_cond must be in [0, 1], got {p_cond}")
        if time_shift <= 0.0:
            raise ValueError(f"time_shift must be positive, got {time_shift}")
        if time_dist not in ("logit_normal", "uniform"):
            raise ValueError(
                f"time_dist must be 'logit_normal' or 'uniform', got '{time_dist}'"
            )

        self.p_cond = float(p_cond)
        self.num_timesteps = int(T)
        self.timestep_shift = float(time_shift)
        self.time_dist = time_dist
        self.logit_mean = float(logit_mean)
        self.logit_std = float(logit_std)
        self.uniform_prob = float(uniform_prob)
        self.eps_model = eps_model
        self.is_conditional = (
            _detect_conditional(eps_model) if conditional is None else bool(conditional)
        )
        self._fallback_device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )
        self.criterion = nn.MSELoss()

        if device is not None:
            self.to(device)

    @property
    def device(self) -> torch.device:
        try:
            return next(self.eps_model.parameters()).device
        except StopIteration:
            return self._fallback_device

    @device.setter
    def device(self, value: Union[str, torch.device]) -> None:
        self._fallback_device = torch.device(value)

    def _shift_time(self, t: torch.Tensor) -> torch.Tensor:
        if self.timestep_shift == 1.0:
            return t
        s = self.timestep_shift
        return (s * t) / (1.0 + (s - 1.0) * t)

    def _sample_timesteps(self, b: int, dev: torch.device) -> torch.Tensor:
        if self.time_dist == "uniform":
            t = torch.rand((b,), device=dev, dtype=torch.float32)
        else:
            # SD3 / SiT Logit-Normal 分布聚焦中间关键轨迹，混合少量 Uniform 保底两端锐度
            normal_u = self.logit_mean + self.logit_std * torch.randn(
                (b,), device=dev, dtype=torch.float32
            )
            t_ln = torch.sigmoid(normal_u)
            if self.uniform_prob > 0.0:
                t_uni = torch.rand((b,), device=dev, dtype=torch.float32)
                use_uni = torch.rand((b,), device=dev) < self.uniform_prob
                t = torch.where(use_uni, t_uni, t_ln)
            else:
                t = t_ln
            t = t.clamp(1e-5, 1.0 - 1e-5)
        return self._shift_time(t)

    def forward(
        self, img: torch.Tensor, conds: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """计算单步 Flow Matching 速度场 MSE 损失。"""
        b = img.shape[0]
        dev = img.device

        timesteps = self._sample_timesteps(b, dev)

        noise = torch.randn_like(img)
        target = noise - img

        t_view = timesteps[:, None, None, None]
        x_t = (1.0 - t_view) * img + t_view * noise

        if self.is_conditional and conds is not None:
            mask = torch.rand((b,), device=dev) < self.p_cond
            pred_v = self.eps_model(x_t, timesteps, conds, mask)
        else:
            pred_v = self.eps_model(x_t, timesteps)

        return self.criterion(pred_v, target)

    def _predict_velocity(
        self,
        xt: torch.Tensor,
        t_scalar: torch.Tensor,
        classes: Optional[torch.Tensor],
        cond_weight: float,
    ) -> torch.Tensor:
        b = xt.shape[0]
        dev = xt.device

        if not self.is_conditional or classes is None:
            return self.eps_model(xt, t_scalar.expand(b))

        if cond_weight == 0.0:
            mask_ones = torch.ones((b,), dtype=torch.bool, device=dev)
            return self.eps_model(xt, t_scalar.expand(b), classes, mask_ones)

        # 单次 2B 批量前向同时计算有条件与无条件分支
        xt_in = torch.cat([xt, xt], dim=0)
        t_in = t_scalar.expand(2 * b)
        c_in = torch.cat([classes, classes], dim=0)
        mask_in = torch.cat(
            [
                torch.ones((b,), dtype=torch.bool, device=dev),
                torch.zeros((b,), dtype=torch.bool, device=dev),
            ],
            dim=0,
        )
        v_cond, v_uncond = self.eps_model(xt_in, t_in, c_in, mask_in).chunk(2, dim=0)
        return (1.0 + cond_weight) * v_cond - cond_weight * v_uncond

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        size: Tuple[int, ...],
        classes: Optional[Any] = None,
        cond_weight: float = 0.0,
        num_steps: Optional[int] = None,
        solver: str = "euler",
    ) -> torch.Tensor:
        """从标准高斯噪声积分 ODE 生成图像样本。"""
        was_training = self.training
        self.eval()
        try:
            dev = self.device
            steps = int(num_steps if num_steps is not None else self.num_timesteps)
            if steps < 1:
                raise ValueError(f"num_steps must be >= 1, got {steps}")

            cls_tensor = (
                _prepare_classes(classes, n_samples, dev)
                if self.is_conditional
                else None
            )

            # steps + 1 个时间网格端点 -> 精确执行 steps 步积分 (1.0 -> 0.0)
            t_grid = torch.linspace(1.0, 0.0, steps + 1, device=dev, dtype=torch.float32)
            t_grid = self._shift_time(t_grid)
            dts = t_grid[:-1] - t_grid[1:]

            xt = torch.randn((n_samples, *size), device=dev)
            solver = solver.lower()

            for i in range(steps):
                t_curr = t_grid[i]
                t_next = t_grid[i + 1]
                dt = dts[i]

                v1 = self._predict_velocity(xt, t_curr, cls_tensor, cond_weight)
                if solver == "euler":
                    xt = xt - v1 * dt
                elif solver == "midpoint":
                    t_mid = 0.5 * (t_curr + t_next)
                    x_mid = xt - 0.5 * dt * v1
                    v_mid = self._predict_velocity(x_mid, t_mid, cls_tensor, cond_weight)
                    xt = xt - v_mid * dt
                elif solver == "heun":
                    x_euler = xt - v1 * dt
                    if i < steps - 1:
                        v2 = self._predict_velocity(x_euler, t_next, cls_tensor, cond_weight)
                        xt = xt - 0.5 * (v1 + v2) * dt
                    else:
                        xt = x_euler
                else:
                    raise ValueError(
                        f"Unsupported solver '{solver}', choose from ('euler', 'midpoint', 'heun')"
                    )

            return xt
        finally:
            self.train(was_training)
