"""Model size and single-image latency."""

from __future__ import annotations

import platform
import time
from pathlib import Path

import torch


def size_profile(model, checkpoint: str | Path | None = None) -> dict:
    n = sum(p.numel() for p in model.parameters())
    out = {"parameters": n, "parameters_m": n / 1e6, "fp32_mb": n * 4 / 1e6}
    if checkpoint and Path(checkpoint).exists():
        out["checkpoint_mb"] = Path(checkpoint).stat().st_size / 1e6
    return out


@torch.no_grad()
def latency_ms(
    model, device, img_size: int = 224, runs: int = 30, warmup: int = 10, batch: int = 1
) -> float:
    """Mean wall time of one forward pass on a random batch, after warm-up (ms)."""
    device = torch.device(device)
    model = model.to(device).eval()
    x = torch.randn(batch, 3, img_size, img_size, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "mps":
            torch.mps.synchronize()

    for _ in range(warmup):
        model(x)
    sync()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    sync()
    return (time.perf_counter() - t0) / runs * 1000


def machine() -> str:
    cpu = platform.processor() or platform.machine()
    return (
        f"{platform.system()} {cpu}, {torch.get_num_threads()} threads, torch {torch.__version__}"
    )
