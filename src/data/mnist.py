import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data.dataloader import DataLoader

from src.data.data_common import DataPack, ImageTransformation

# 保留旧类名以兼容已有引用
MNISTTransformation = ImageTransformation


def get_mnist_loader_and_transform(
    path_to_dataset: str = "./datasets",
    batch_size: int = 128,
    num_workers: int = 2,
    drop_last: bool = False,
) -> DataPack:
    transform_to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    pin_memory = torch.cuda.is_available()
    persistent = num_workers > 0
    train_dataset = torchvision.datasets.MNIST(
        root=path_to_dataset, train=True, download=True, transform=transform_to_tensor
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

    val_dataset = torchvision.datasets.MNIST(
        root=path_to_dataset, train=False, download=True, transform=transform_to_tensor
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
        transform_to_tensor=transform_to_tensor,
        transform_to_pil=ImageTransformation(),
        in_channels=1,
        out_channels=1,
        num_classes=10,
        recommended_steps=(1, 2, 4),
        recommended_attn_step_indexes=[2, 4],
        image_size=(1, 28, 28),
    )
