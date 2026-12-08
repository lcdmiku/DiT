import glob
import os
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import tqdm
from torch.utils.data.dataloader import DataLoader

from src.engine.ema import EMA


def safe_save(obj: Any, path: str) -> None:
    """原子化写入磁盘，防止训练中断留下损坏的半截权重文件；同名覆盖不会在云盘回收站堆积垃圾。"""
    abs_path = os.path.abspath(path)
    dir_ = os.path.dirname(abs_path)
    os.makedirs(dir_, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dir_, suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, abs_path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def rotate_ckpts(dir_: str, prefix: str = "ckpt_step", keep: int = 3) -> None:
    if keep <= 0 or not os.path.isdir(dir_):
        return
    files = sorted(
        (
            f
            for f in os.listdir(dir_)
            if f.startswith(prefix) and f.endswith(".pt") and f[len(prefix) : -3].isdigit()
        ),
        key=lambda f: int(f[len(prefix) : -3]),
    )
    for f in files[:-keep]:
        os.remove(os.path.join(dir_, f))


def latest_ckpt(
    ckpt_dir: str = "checkpoints", prefix: str = "ckpt_step", suffix: str = ".pt"
) -> Optional[str]:
    if not os.path.isdir(ckpt_dir):
        return None
    candidates = []
    for path in glob.glob(os.path.join(ckpt_dir, f"{prefix}*{suffix}")):
        stem = os.path.basename(path)[len(prefix) : -len(suffix)]
        if stem.isdigit():
            candidates.append((int(stem), path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    ema: Optional[EMA] = None,
    map_location: Optional[Union[str, torch.device]] = None,
    use_ema_weights: bool = False,
) -> Dict[str, Any]:
    """统一加载完整训练断点字典或裸 state_dict 文件。"""
    ckpt = torch.load(path, map_location=map_location)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        if ema is not None and ckpt.get("ema") is not None:
            ema.load_state_dict(ckpt["ema"])
        if use_ema_weights and ckpt.get("ema") is not None:
            temp_ema = ema if ema is not None else EMA(model)
            if ema is None:
                temp_ema.load_state_dict(ckpt["ema"])
            temp_ema.copy_to(model)
        if optimizer is not None and ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        return {
            "step": int(ckpt.get("step", 0)),
            "epoch": int(ckpt.get("epoch", 0)),
            "train_losses": list(ckpt.get("train_losses", [])),
            "val_losses": list(ckpt.get("val_losses", [])),
            "is_full_ckpt": True,
        }

    model.load_state_dict(ckpt)
    if ema is not None:
        ema.__init__(model, decay=ema.decay)
    return {
        "step": 0,
        "epoch": 0,
        "train_losses": [],
        "val_losses": [],
        "is_full_ckpt": False,
    }


def _step_scheduler(scheduler: Optional[Any], metric: Optional[float] = None) -> None:
    if scheduler is None:
        return
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        if metric is not None:
            scheduler.step(metric)
    else:
        scheduler.step()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    device: Union[str, torch.device],
    seed: Optional[int] = 42,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> float:
    """在验证集上评估平均损失；默认固定随机种子以消除时间步/噪声蒙特卡洛采样抖动。"""
    was_training = model.training
    model.eval()
    dev = torch.device(device)
    devices = [dev.index or 0] if dev.type == "cuda" and torch.cuda.is_available() else []

    total_loss = 0.0
    n_batches = 0
    try:
        with torch.random.fork_rng(devices=devices, enabled=(seed is not None)):
            if seed is not None:
                torch.manual_seed(seed)
                if devices:
                    torch.cuda.manual_seed_all(seed)
            for imgs, labels in val_loader:
                imgs = imgs.to(dev, non_blocking=True)
                labels = labels.to(dev, non_blocking=True)
                with torch.amp.autocast(
                    device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled
                ):
                    total_loss += model(imgs, labels).item()
                n_batches += 1
        return total_loss / max(1, n_batches)
    finally:
        model.train(was_training)


def train(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    device: Union[str, torch.device],
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    save_dir: Optional[str] = "checkpoints",
    save_path: Optional[str] = None,
    save_interval: int = 0,
    keep_last: int = 2,
    milestone_every_epochs: int = 0,
    sample_every_epochs: int = 0,
    sample_fn: Optional[Callable[[nn.Module, int], None]] = None,
    grad_clip: Optional[float] = 1.0,
    log_every: int = 20,
    start_step: int = 0,
    start_epoch: int = 0,
    initial_train_losses: Optional[List[float]] = None,
    initial_val_losses: Optional[List[float]] = None,
    scheduler: Optional[Any] = None,
    ema: Optional[EMA] = None,
    use_ema: bool = True,
    ema_decay: float = 0.9999,
    use_amp: bool = False,
    val_seed: Optional[int] = 42,
    copy_ema_at_end: bool = True,
) -> Tuple[List[float], List[float]]:
    """统一的生成模型训练引擎，支持 BF16/TF32 自动加速、EMA 0.9999、周期采样预览及云盘友好保存。"""
    dev = torch.device(device)
    model.to(dev)

    if dev.type == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if save_dir is not None and save_path is None:
        os.makedirs(save_dir, exist_ok=True)

    if use_ema and ema is None:
        ema = EMA(model, decay=ema_decay)

    amp_enabled = bool(use_amp and dev.type == "cuda" and torch.cuda.is_available())
    # 注意: PyTorch 在 Turing (如 Tesla T4, sm_75) 上 is_bf16_supported() 也会因软件模拟返回 True，
    # 仅在 Ampere 及更新架构 (compute capability >= 8.0, 如 L4/A100/G4) 上启用原生硬件 bfloat16！
    cc_major = torch.cuda.get_device_capability(dev)[0] if amp_enabled else 0
    bf16_ok = bool(amp_enabled and cc_major >= 8 and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    use_scaler = bool(amp_enabled and not bf16_ok)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if amp_enabled:
        dtype_name = "bfloat16 (TF32 enabled)" if bf16_ok else "float16 (GradScaler)"
        print(f"Mixed precision enabled: {dtype_name}")

    train_losses: List[float] = list(initial_train_losses or [])
    val_losses: List[float] = list(initial_val_losses or [])
    step = int(start_step)

    def _build_ckpt_payload(curr_epoch: int) -> Dict[str, Any]:
        return {
            "model": model.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "step": step,
            "epoch": curr_epoch,
            "train_losses": train_losses,
            "val_losses": val_losses,
        }

    for epoch in range(start_epoch, epochs):
        model.train()
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm.tqdm(train_loader, desc=f"epoch {epoch}/{epochs - 1}")
        for img, label in pbar:
            img = img.to(dev, non_blocking=True)
            label = label.to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled
            ):
                loss = model(img, label)

            scaler.scale(loss).backward()
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(model)

            running_loss += loss.item()
            n_batches += 1
            step += 1

            if log_every > 0 and step % log_every == 0:
                lr = optimizer.param_groups[0]["lr"]
                pbar.set_description(
                    f"epoch {epoch}/{epochs - 1} | step {step} | loss {running_loss / n_batches:.4f} | lr {lr:.2e}"
                )

            if save_interval > 0 and step % save_interval == 0:
                if save_path is not None:
                    if ema is not None:
                        with ema.average_parameters(model):
                            safe_save(model.state_dict(), save_path)
                    else:
                        safe_save(model.state_dict(), save_path)
                elif save_dir is not None:
                    ckpt_path = os.path.join(save_dir, f"ckpt_step{step:08d}.pt")
                    safe_save(_build_ckpt_payload(epoch), ckpt_path)
                    rotate_ckpts(save_dir, keep=keep_last)

        epoch_train_loss = running_loss / max(1, n_batches)
        train_losses.append(epoch_train_loss)

        if val_loader is not None:
            if ema is not None:
                with ema.average_parameters(model):
                    epoch_val_loss = evaluate(
                        model,
                        val_loader,
                        dev,
                        seed=val_seed,
                        amp_enabled=amp_enabled,
                        amp_dtype=amp_dtype,
                    )
            else:
                epoch_val_loss = evaluate(
                    model,
                    val_loader,
                    dev,
                    seed=val_seed,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )
            val_losses.append(epoch_val_loss)
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"[epoch {epoch + 1}/{epochs}] train {epoch_train_loss:.4f} | val {epoch_val_loss:.4f} | lr {lr:.2e}"
            )
            _step_scheduler(scheduler, metric=epoch_val_loss)
        else:
            print(f"[epoch {epoch + 1}/{epochs}] train {epoch_train_loss:.4f}")
            _step_scheduler(scheduler, metric=epoch_train_loss)

        completed_epochs = epoch + 1
        if save_dir is not None and save_path is None:
            safe_save(
                _build_ckpt_payload(completed_epochs),
                os.path.join(save_dir, "ckpt_latest.pt"),
            )
            if (
                milestone_every_epochs > 0
                and completed_epochs % milestone_every_epochs == 0
            ):
                safe_save(
                    _build_ckpt_payload(completed_epochs),
                    os.path.join(save_dir, f"ckpt_epoch{completed_epochs:04d}.pt"),
                )

        if (
            sample_fn is not None
            and sample_every_epochs > 0
            and (completed_epochs == 1 or completed_epochs % sample_every_epochs == 0)
        ):
            if ema is not None:
                with ema.average_parameters(model):
                    sample_fn(model, completed_epochs)
            else:
                sample_fn(model, completed_epochs)

    if save_dir is not None and save_path is None:
        safe_save(_build_ckpt_payload(epochs), os.path.join(save_dir, "ckpt_final.pt"))

    if copy_ema_at_end and ema is not None:
        ema.copy_to(model)

    if save_path is not None:
        safe_save(model.state_dict(), save_path)

    return train_losses, val_losses
