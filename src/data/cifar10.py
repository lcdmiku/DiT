import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data.dataloader import DataLoader

from src.data.data_common import DataPack, ImageTransformation

# 保留旧类名以兼容已有引用
CifarTransformation = ImageTransformation


def get_cifar10_loader_and_transform(
    path_to_dataset: str = "./datasets",
    batch_size: int = 128,
    num_workers: int = 2,
    augment: bool = True,
    drop_last: bool = False,
) -> DataPack:
    train_ops = []
    if augment:
        train_ops.append(transforms.RandomHorizontalFlip())
    train_ops.extend([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    train_transform = transforms.Compose(train_ops)

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0
    train_dataset = torchvision.datasets.CIFAR10(
        root=path_to_dataset, train=True, download=True, transform=train_transform
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=persistent,
    )

    val_dataset = torchvision.datasets.CIFAR10(
        root=path_to_dataset, train=False, download=True, transform=val_transform
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent,
    )

    return DataPack(
        train_dataset=train_dataset,
        train_loader=train_dataloader,
        val_dataset=val_dataset,
        val_loader=val_dataloader,
        transform_to_tensor=val_transform,
        transform_to_pil=ImageTransformation(),
        in_channels=3,
        out_channels=3,
        num_classes=10,
        recommended_steps=(1, 2, 2, 2),
        recommended_attn_step_indexes=[2],
        image_size=(3, 32, 32),
    )
