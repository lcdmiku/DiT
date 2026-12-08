import argparse
import math
import os
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torchvision.utils import make_grid, save_image

from src.data import (
    denormalize,
    get_cifar10_loader_and_transform,
    get_mnist_loader_and_transform,
)
from src.engine import EMA, latest_ckpt, load_checkpoint, train
from src.generative import DDPM, FlowMatch
from src.models import DiT, UNet


def build_adamw_optimizer(
    model: nn.Module,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    betas: Tuple[float, float] = (0.9, 0.99),
) -> torch.optim.AdamW:
    """参数分组 AdamW：仅对二维及以上线性/卷积权重做 Weight Decay，排除 Embedding、Bias 与一维参数。"""
    decay_params = []
    no_decay_params = []
    embedding_param_ids = {
        id(p)
        for m in model.modules()
        if isinstance(m, nn.Embedding)
        for p in m.parameters(recurse=False)
    }

    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or id(param) in embedding_param_ids:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=betas)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 10,
    min_lr_ratio: float = 1e-5 / 3e-4,
) -> torch.optim.lr_scheduler.LambdaLR:
    """线性预热 + 带保底 min_lr 的余弦退火，防止训练后期学习率归零停止细化纹理。"""
    min_lr_ratio = min(max(float(min_lr_ratio), 0.0), 1.0)

    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified DiT / UNet x Flow Matching / DDPM Training & Sampling CLI"
    )
    parser.add_argument("--dataset", choices=["cifar10", "mnist"], default="cifar10")
    parser.add_argument("--data-dir", type=str, default="./datasets")
    parser.add_argument(
        "--framework", choices=["flow_match", "ddpm"], default="flow_match"
    )
    parser.add_argument("--backbone", choices=["dit", "unet"], default="dit")
    parser.add_argument(
        "--unconditional", action="store_true", help="Disable class conditioning"
    )

    # 模型超参数 (CIFAR-10 DiT-S/2 最佳配置)
    parser.add_argument("--hidden-size", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--patch-size", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)

    # 生成与采样超参数
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument(
        "--time-dist", choices=["logit_normal", "uniform"], default="logit_normal"
    )
    parser.add_argument("--sample-steps", type=int, default=100)
    parser.add_argument(
        "--solver", choices=["euler", "midpoint", "heun"], default="midpoint"
    )
    parser.add_argument("--time-shift", type=float, default=1.0)
    parser.add_argument("--p-cond", type=float, default=0.9)
    parser.add_argument("--cfg-weight", type=float, default=1.5)

    # 训练与断点参数
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument("--no-ema", action="store_true")
    parser.add_argument(
        "--amp", action="store_true", help="Enable BF16/FP16 mixed precision on CUDA"
    )
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--save-interval",
        type=int,
        default=0,
        help="Step-level checkpoint interval (0 = rely on per-epoch ckpt_latest.pt)",
    )
    parser.add_argument(
        "--milestone-every",
        type=int,
        default=100,
        help="Save permanent milestone ckpt every N epochs",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=25,
        help="Generate EMA preview sample grid every N epochs during training",
    )
    parser.add_argument(
        "--resume", type=str, default="auto", help="Path, 'auto', or 'none'"
    )

    # 采样输出参数
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--num-samples", type=int, default=40)
    parser.add_argument("--sample-out", type=str, default=None)
    return parser.parse_args()


def _generate_and_save_grid(
    model: nn.Module,
    out_path: str,
    num_samples: int,
    image_size: Tuple[int, int, int],
    num_classes: Optional[int],
    cfg_weight: float,
    sample_steps: int,
    solver: str,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    classes = (
        [i % num_classes for i in range(num_samples)]
        if num_classes is not None
        else None
    )
    if isinstance(model, FlowMatch):
        samples = model.sample(
            n_samples=num_samples,
            size=image_size,
            classes=classes,
            cond_weight=cfg_weight,
            num_steps=sample_steps,
            solver=solver,
        )
    else:
        samples = model.sample(
            n_samples=num_samples,
            size=image_size,
            classes=classes,
            cond_weight=cfg_weight,
        )
    nrow = num_classes if (num_classes is not None and num_samples >= num_classes) else min(10, num_samples)
    grid = make_grid(denormalize(samples), nrow=nrow, padding=2)
    save_image(grid, out_path)


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.dataset == "cifar10":
        data = get_cifar10_loader_and_transform(
            path_to_dataset=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            drop_last=True,
        )
    else:
        data = get_mnist_loader_and_transform(
            path_to_dataset=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            drop_last=True,
        )

    num_classes = None if args.unconditional else data.num_classes
    continuous_time = args.framework == "flow_match"

    if args.backbone == "dit":
        backbone = DiT(
            in_channels=data.in_channels,
            out_channels=data.out_channels,
            num_classes=num_classes,
            patch_size=args.patch_size,
            hidden_size=args.hidden_size,
            num_encoder=args.num_layers,
            n_heads=args.n_heads,
            dropout=args.dropout,
            time_scale=1000.0 if continuous_time else 1.0,
        )
    else:
        backbone = UNet(
            in_channels=data.in_channels,
            out_channels=data.out_channels,
            num_classes=num_classes,
            T=args.timesteps,
            steps=data.recommended_steps,
            hidden_size=args.hidden_size,
            attn_step=data.recommended_attn_step_indexes,
            continuous_time=continuous_time,
            dropout=args.dropout,
        )

    if args.framework == "flow_match":
        model = FlowMatch(
            p_cond=args.p_cond,
            T=args.sample_steps,
            time_shift=args.time_shift,
            eps_model=backbone,
            device=device,
            time_dist=args.time_dist,
        )
    else:
        model = DDPM(
            T=args.timesteps,
            eps_model=backbone,
            device=device,
            p_cond=args.p_cond,
            conditional=(num_classes is not None),
        )

    model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"Model: {args.backbone.upper()} + {args.framework} ({args.time_dist}) | "
        f"Dataset: {args.dataset} | Params: {n_params:.2f}M | Device: {model.device}"
    )

    optimizer = build_adamw_optimizer(
        model, lr=args.lr, weight_decay=args.weight_decay
    )
    min_lr_ratio = args.min_lr / max(args.lr, 1e-12)
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        total_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        min_lr_ratio=min_lr_ratio,
    )
    ema = None if args.no_ema else EMA(model, decay=args.ema_decay)

    ckpt_path = None
    if args.resume.lower() == "auto":
        final_candidate = os.path.join(args.save_dir, "ckpt_final.pt")
        latest_epoch_candidate = os.path.join(args.save_dir, "ckpt_latest.pt")
        if args.sample_only and os.path.exists(final_candidate):
            ckpt_path = final_candidate
        elif os.path.exists(latest_epoch_candidate):
            ckpt_path = latest_epoch_candidate
        else:
            ckpt_path = latest_ckpt(args.save_dir)
    elif args.resume.lower() != "none":
        ckpt_path = args.resume

    start_step = 0
    start_epoch = 0
    init_train_losses = []
    init_val_losses = []
    if ckpt_path is not None and os.path.exists(ckpt_path):
        info = load_checkpoint(
            ckpt_path,
            model=model,
            optimizer=None if args.sample_only else optimizer,
            scheduler=None if args.sample_only else scheduler,
            ema=ema,
            map_location=device,
            use_ema_weights=args.sample_only,
        )
        start_step = info["step"]
        start_epoch = info["epoch"] or (start_step // max(1, len(data.train_loader)))
        init_train_losses = info.get("train_losses", [])
        init_val_losses = info.get("val_losses", [])
        print(
            f"Loaded checkpoint from {ckpt_path} (epoch={start_epoch}, step={start_step})"
        )

    def _preview_callback(curr_model: nn.Module, completed_epoch: int) -> None:
        preview_path = os.path.join(
            args.save_dir, "samples", f"epoch_{completed_epoch:04d}.png"
        )
        _generate_and_save_grid(
            model=curr_model,
            out_path=preview_path,
            num_samples=args.num_samples,
            image_size=data.image_size,
            num_classes=num_classes,
            cfg_weight=args.cfg_weight,
            sample_steps=min(args.sample_steps, 50),
            solver=args.solver,
        )
        print(f"  -> Saved EMA sample preview: {preview_path}")

    if not args.sample_only:
        train_losses, val_losses = train(
            model=model,
            optimizer=optimizer,
            epochs=args.epochs,
            device=device,
            train_loader=data.train_loader,
            val_loader=data.val_loader,
            save_dir=args.save_dir,
            save_interval=args.save_interval,
            milestone_every_epochs=args.milestone_every,
            sample_every_epochs=args.sample_every,
            sample_fn=_preview_callback if args.sample_every > 0 else None,
            grad_clip=args.grad_clip,
            start_step=start_step,
            start_epoch=start_epoch,
            initial_train_losses=init_train_losses,
            initial_val_losses=init_val_losses,
            scheduler=scheduler,
            ema=ema,
            use_ema=(not args.no_ema),
            ema_decay=args.ema_decay,
            use_amp=args.amp,
        )

        os.makedirs(args.save_dir, exist_ok=True)
        plt.figure(figsize=(8, 4))
        plt.plot(train_losses, label="Train Loss")
        if val_losses:
            plt.plot(val_losses, label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(args.save_dir, "loss_curve.png"), dpi=150)
        plt.close()

    out_path = (
        args.sample_out
        if args.sample_out is not None
        else f"sample_{args.framework}_{args.backbone}_{args.dataset}.png"
    )
    _generate_and_save_grid(
        model=model,
        out_path=out_path,
        num_samples=args.num_samples,
        image_size=data.image_size,
        num_classes=num_classes,
        cfg_weight=args.cfg_weight,
        sample_steps=args.sample_steps,
        solver=args.solver,
    )
    print(f"Saved generated samples to {out_path}")


if __name__ == "__main__":
    main()
