"""DenseNet-121 with a 2-class head, checkpoint loading and device choice."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn
from torchvision import models


def build_densenet121(pretrained: bool = True, num_classes: int = 2) -> nn.Module:
    """ImageNet DenseNet-121 with the 1000-way classifier replaced by Linear(1024, num_classes)."""
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """Load a state_dict saved by `pxs train` or by the original notebooks."""
    state = torch.load(path, map_location=device, weights_only=True)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model = build_densenet121(pretrained=False)
    model.load_state_dict(state)
    return model.to(device).eval()


def pick_device() -> torch.device:
    """PXS_DEVICE if set, else CUDA, then Apple MPS, then CPU."""
    if os.environ.get("PXS_DEVICE"):
        return torch.device(os.environ["PXS_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
