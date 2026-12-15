"""Small CNNs: CIFAR-10 (~0.55M parameters, 2.2 MB) and FEMNIST (~0.43M parameters, 1.7 MB).

Chosen to be realistic for edge devices and fast enough to run many FL simulations on a
laptop CPU. Architecture: 2 conv blocks followed by 2 fully connected layers.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int = 10, in_channels: int = 3, image_size: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * (image_size // 4) ** 2, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # 32x16x16
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # 64x8x8
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def build_model(name: str = "small_cnn", num_classes: int = 10, dataset: str = "cifar10") -> nn.Module:
    if name == "small_cnn":
        if dataset == "femnist":
            return SmallCNN(62, in_channels=1, image_size=28)
        return SmallCNN(num_classes)
    raise ValueError(f"unknown model {name}")


def get_flat_params(model: nn.Module) -> torch.Tensor:
    """All trainable parameters concatenated into one 1-D tensor (a 'model vector')."""
    return torch.cat([p.data.view(-1) for p in model.parameters()]).clone()


def set_flat_params(model: nn.Module, flat: torch.Tensor) -> None:
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(flat[i:i + n].view_as(p))
        i += n


def num_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
