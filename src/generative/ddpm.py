from typing import Any, Optional, Tuple, Union

import torch
import torch.nn as nn

from src.generative.flow_matching import _detect_conditional, _prepare_classes


class DDPM(nn.Module):
    """统一的离散时间 DDPM 生成框架，同时支持无条件生成与带 CFG 的类别条件生成。"""

    def __init__(
        self,
        T: int = 1000,
        eps_model: Optional[nn.Module] = None,
        device: Optional[Union[str, torch.device]] = None,
        p_cond: Optional[float] = None,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        conditional: Optional[bool] = None,
    ) -> None:
        super().__init__()
        if eps_model is None:
            raise ValueError("eps_model must be provided to DDPM")

        self.T = int(T)
        self.eps_model = eps_model
        self.p_cond = float(p_cond) if p_cond is not None else 0.9
        self.is_conditional = (
            _detect_conditional(eps_model) if conditional is None else bool(conditional)
        )
        self._fallback_device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )
        self.criterion = nn.MSELoss()

        # 下标 1..T 对应时间步 t=1..T，下标 0 设为 alpha_0 = 1 (beta_0 = 0)
        betas = torch.cat([
            torch.zeros(1, dtype=torch.float32),
            torch.linspace(beta_start, beta_end, self.T, dtype=torch.float32),
        ])
        alphas = 1.0 - betas
        bar_alphas = torch.cumprod(alphas, dim=0)
        bar_alphas_prev = torch.cat([torch.ones(1, dtype=torch.float32), bar_alphas[:-1]])

        posterior_var = (
            betas * (1.0 - bar_alphas_prev) / torch.clamp(1.0 - bar_alphas, min=1e-20)
        )
        posterior_var[0] = 0.0
        posterior_var[1] = 0.0

        self.register_buffer("beta_t_schedule", betas)
        self.register_buffer("alpha_t_schedule", alphas)
        self.register_buffer("sqrt_alpha_t_schedule", torch.sqrt(alphas))
        self.register_buffer("bar_alpha_t_schedule", bar_alphas)
        self.register_buffer("sqrt_bar_alpha_t_schedule", torch.sqrt(bar_alphas))
        self.register_buffer(
            "sqrt_minus_bar_alpha_t_schedule", torch.sqrt(1.0 - bar_alphas)
        )
        self.register_buffer("posterior_std_schedule", torch.sqrt(posterior_var))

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

    def forward(
        self, img: torch.Tensor, conds: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        b = img.shape[0]
        dev = img.device

        t = torch.randint(1, self.T + 1, size=(b,), device=dev)
        noise = torch.randn_like(img)

        x_t = (
            self.sqrt_bar_alpha_t_schedule[t].view(b, 1, 1, 1) * img
            + self.sqrt_minus_bar_alpha_t_schedule[t].view(b, 1, 1, 1) * noise
        )

        if self.is_conditional and conds is not None:
            mask = torch.rand((b,), device=dev) < self.p_cond
            pred_noise = self.eps_model(x_t, t, conds, mask)
        else:
            pred_noise = self.eps_model(x_t, t)

        return self.criterion(pred_noise, noise)

    def _predict_noise(
        self,
        xt: torch.Tensor,
        t_step: int,
        classes: Optional[torch.Tensor],
        cond_weight: float,
    ) -> torch.Tensor:
        b = xt.shape[0]
        dev = xt.device

        if not self.is_conditional or classes is None:
            t_batch = torch.full((b,), t_step, dtype=torch.long, device=dev)
            return self.eps_model(xt, t_batch)

        if cond_weight == 0.0:
            t_batch = torch.full((b,), t_step, dtype=torch.long, device=dev)
            mask_ones = torch.ones((b,), dtype=torch.bool, device=dev)
            return self.eps_model(xt, t_batch, classes, mask_ones)

        xt_in = torch.cat([xt, xt], dim=0)
        t_in = torch.full((2 * b,), t_step, dtype=torch.long, device=dev)
        c_in = torch.cat([classes, classes], dim=0)
        mask_in = torch.cat(
            [
                torch.ones((b,), dtype=torch.bool, device=dev),
                torch.zeros((b,), dtype=torch.bool, device=dev),
            ],
            dim=0,
        )
        eps_cond, eps_uncond = self.eps_model(xt_in, t_in, c_in, mask_in).chunk(2, dim=0)
        return (1.0 + cond_weight) * eps_cond - cond_weight * eps_uncond

    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        size: Tuple[int, ...],
        classes: Optional[Any] = None,
        cond_weight: float = 0.0,
    ) -> torch.Tensor:
        """从高斯噪声执行反向去噪采样（在 t=1 最后一步不再叠加随机噪声）。"""
        was_training = self.training
        self.eval()
        try:
            dev = self.device
            cls_tensor = (
                _prepare_classes(classes, n_samples, dev)
                if self.is_conditional
                else None
            )
            xt = torch.randn((n_samples, *size), device=dev)

            for t in range(self.T, 0, -1):
                pred_noise = self._predict_noise(xt, t, cls_tensor, cond_weight)
                coef = self.beta_t_schedule[t] / self.sqrt_minus_bar_alpha_t_schedule[t]
                mean = (xt - coef * pred_noise) / self.sqrt_alpha_t_schedule[t]

                if t > 1:
                    xt = mean + self.posterior_std_schedule[t] * torch.randn_like(xt)
                else:
                    xt = mean

            return xt
        finally:
            self.train(was_training)
