"""Training loop: the notebook's recipe, plus a seed and a JSON history."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import make_loaders
from .model import build_densenet121


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 0.01  # AdamW default, as in the notebook
    augment: bool = True
    seed: int | None = 0
    img_size: int = 224
    pretrained: bool = True
    num_workers: int = 0


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and torch. CPU runs are then repeatable; CUDA runs are close but not bit-exact."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float]:
    """One pass over `loader`. Trains if an optimizer is given, otherwise evaluates. Returns (loss, acc)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train(cfg: TrainConfig, npz_path, out_path, device, log=print) -> dict:
    """Train and keep the checkpoint with the best validation accuracy (first one on ties).

    Writes the state_dict to `out_path` and the config + per-epoch history next to it as JSON.
    """
    if cfg.seed is not None:
        set_seed(cfg.seed)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    loaders = make_loaders(
        npz_path, cfg.batch_size, cfg.img_size, cfg.augment, cfg.seed, cfg.num_workers
    )
    model = build_densenet121(pretrained=cfg.pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history = {"config": asdict(cfg), "epochs": [], "best_epoch": None, "best_val_acc": -1.0}
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": va_loss,
            "val_acc": va_acc,
        }
        history["epochs"].append(row)
        saved = va_acc > history["best_val_acc"]
        if saved:
            history["best_val_acc"], history["best_epoch"] = va_acc, epoch
            torch.save(model.state_dict(), out_path)
        log(
            f"epoch {epoch:>2}/{cfg.epochs}  train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
            f"val loss {va_loss:.4f} acc {va_acc:.4f}{'  <- saved' if saved else ''}"
        )
    history["seconds"] = round(time.perf_counter() - t0, 1)
    out_path.with_suffix(".history.json").write_text(json.dumps(history, indent=2))
    return history
