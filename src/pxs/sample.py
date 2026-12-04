"""Deterministic synthetic data in the PneumoniaMNIST npz layout, with a known planted signal.

Every image is a cartoon chest: a bright thorax, two dark lung fields and a bright mediastinum.
"Pneumonia" images get one bright opacity inside the left or the right lung field. The side is
stored as ``{split}_lesion_side`` (-1 none, 0 image-left, 1 image-right) so tests can check that
Grad-CAM points at it. The real loader ignores the extra arrays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .data import NPZ_NAME, SOURCE_SIZE

DEFAULT_SIZES = {"train": 400, "val": 100, "test": 120}
PNEUMONIA_SHARE = 0.74  # about the real training-set balance (roughly 3 pneumonia : 1 normal)


def _chest(rng: np.random.Generator, s: int) -> tuple[np.ndarray, list[tuple[float, float]]]:
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    dx, dy = rng.uniform(-1, 1, size=2)
    img = np.full((s, s), 30.0, np.float32)
    thorax = ((xx - s / 2 - dx) / (0.46 * s)) ** 2 + ((yy - s / 2 - dy) / (0.5 * s)) ** 2 <= 1
    img[thorax] = 125
    lungs = [(0.32 * s + dx, 0.5 * s + dy), (0.68 * s + dx, 0.5 * s + dy)]
    for cx, cy in lungs:
        field = ((xx - cx) / (0.15 * s)) ** 2 + ((yy - cy) / (0.3 * s)) ** 2 <= 1
        img[field] = 60
    img[np.abs(xx - s / 2 - dx) < 0.07 * s] += 25
    img *= rng.uniform(0.9, 1.1)
    return img, lungs


def make_split(n: int, rng: np.random.Generator, size: int = SOURCE_SIZE):
    images = np.empty((n, size, size), np.uint8)
    labels = (rng.random(n) < PNEUMONIA_SHARE).astype(np.uint8)
    side = np.full(n, -1, np.int8)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    for i in range(n):
        img, lungs = _chest(rng, size)
        if labels[i]:
            side[i] = rng.integers(0, 2)
            cx, cy = lungs[side[i]]
            cy += rng.uniform(-0.15, 0.15) * size
            sigma = rng.uniform(1.6, 2.4) * size / SOURCE_SIZE
            img += 75 * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
        img += rng.normal(0, 8, img.shape)
        images[i] = np.clip(img, 0, 255).astype(np.uint8)
    return images, labels.reshape(-1, 1), side


def write_sample(out_dir: str | Path, seed: int = 7, sizes: dict[str, int] | None = None) -> Path:
    rng = np.random.default_rng(seed)
    arrays = {}
    for split, n in (sizes or DEFAULT_SIZES).items():
        images, labels, side = make_split(n, rng)
        arrays[f"{split}_images"], arrays[f"{split}_labels"] = images, labels
        arrays[f"{split}_lesion_side"] = side
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / NPZ_NAME
    np.savez_compressed(path, **arrays)
    return path
