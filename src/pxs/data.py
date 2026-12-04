"""PneumoniaMNIST loading with the exact preprocessing the checkpoints were trained with.

The data is one ``.npz`` file with ``{train,val,test}_images`` (N x 28 x 28 uint8) and
``{train,val,test}_labels`` (N x 1, 0 = normal, 1 = pneumonia). Reading the file directly keeps
``medmnist`` an optional dependency that is only needed to download it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMG_SIZE = 224
SOURCE_SIZE = 28
MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]
CLASS_NAMES = ("normal", "pneumonia")
SPLITS = ("train", "val", "test")
NPZ_NAME = "pneumoniamnist.npz"


class LayoutError(ValueError):
    """The npz file does not have the PneumoniaMNIST layout."""


def build_transforms(img_size: int = IMG_SIZE, augment: bool = False) -> transforms.Compose:
    """Resize -> 3 channels -> (flip, +-10 deg rotation) -> tensor -> [-1, 1]. Same order as the notebook."""
    steps: list = [
        transforms.Resize((img_size, img_size)),
        transforms.Grayscale(num_output_channels=3),
    ]
    if augment:
        steps += [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10)]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


def check_layout(npz_path: str | Path) -> dict[str, dict[str, int]]:
    """Validate the file and return per-split counts. Raises LayoutError with the first problem found."""
    counts: dict[str, dict[str, int]] = {}
    with np.load(npz_path) as z:
        for split in SPLITS:
            for key in (f"{split}_images", f"{split}_labels"):
                if key not in z:
                    raise LayoutError(f"{npz_path}: missing array '{key}'")
            images, labels = z[f"{split}_images"], z[f"{split}_labels"].reshape(-1)
            if images.ndim != 3 or images.dtype != np.uint8:
                raise LayoutError(
                    f"{split}_images: expected N x H x W uint8, got {images.shape} {images.dtype}"
                )
            if len(images) != len(labels):
                raise LayoutError(f"{split}: {len(images)} images but {len(labels)} labels")
            if not np.isin(labels, (0, 1)).all():
                raise LayoutError(f"{split}_labels: values other than 0/1")
            counts[split] = {
                "n": int(len(labels)),
                "normal": int((labels == 0).sum()),
                "pneumonia": int((labels == 1).sum()),
            }
    return counts


class NpzSplit(Dataset):
    """One split of a PneumoniaMNIST-layout npz. Returns (tensor, int label)."""

    def __init__(self, npz_path: str | Path, split: str, transform=None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        with np.load(npz_path) as z:
            self.images = z[f"{split}_images"]
            self.labels = z[f"{split}_labels"].reshape(-1).astype(np.int64)
        self.transform = transform or build_transforms()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        return self.transform(Image.fromarray(self.images[i])), int(self.labels[i])


def make_loaders(
    npz_path: str | Path,
    batch_size: int = 32,
    img_size: int = IMG_SIZE,
    augment: bool = True,
    seed: int | None = 0,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Train loader is shuffled (and augmented if asked); val and test never are."""
    eval_tf = build_transforms(img_size, augment=False)
    train_tf = build_transforms(img_size, augment=augment)
    gen = torch.Generator().manual_seed(seed) if seed is not None else None
    return {
        "train": DataLoader(
            NpzSplit(npz_path, "train", train_tf),
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
            num_workers=num_workers,
        ),
        "val": DataLoader(
            NpzSplit(npz_path, "val", eval_tf), batch_size=batch_size, num_workers=num_workers
        ),
        "test": DataLoader(
            NpzSplit(npz_path, "test", eval_tf), batch_size=batch_size, num_workers=num_workers
        ),
    }


def to_source_resolution(img: Image.Image, size: int = SOURCE_SIZE) -> Image.Image:
    """Center-crop to a square and shrink to 28 x 28 grayscale, like MedMNIST did to the source X-rays.

    The checkpoints have only seen 28 px images blown up to 224 px. A full-resolution upload carries
    detail the model never saw, so the demo app reduces it first.
    """
    img = img.convert("L")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)


def download(root: str | Path) -> Path:
    """Download pneumoniamnist.npz (28 px) with medmnist's checksum check. Needs `pip install medmnist`."""
    try:
        from medmnist import PneumoniaMNIST
    except ImportError as e:  # pragma: no cover - depends on the optional extra
        raise SystemExit('medmnist is not installed: pip install -e ".[data]"') from e
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    PneumoniaMNIST(split="test", root=str(root), download=True)
    return root / NPZ_NAME
