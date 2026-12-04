"""Several seeds per recipe (with and without augmentation), so recipes are compared across runs.

Resumable: a run whose checkpoint and history already exist is evaluated, not retrained, so a
Colab session that disconnects can pick up where it stopped.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy import stats
from torch.utils.data import DataLoader

from .data import NpzSplit, build_transforms
from .inference import predict_probs
from .metrics import clinical_metrics
from .model import load_checkpoint
from .train import TrainConfig, train

RECIPES = {"aug": True, "noaug": False}
KEYS = ("accuracy", "sensitivity", "specificity", "f1", "auc", "fp", "fn")


def run(npz_path, run_dir, seeds, base: TrainConfig, device, log=print) -> list[dict]:
    run_dir = Path(run_dir)
    test = DataLoader(NpzSplit(npz_path, "test", build_transforms(base.img_size)), batch_size=64)
    rows = []
    for recipe, augment in RECIPES.items():
        for seed in seeds:
            ckpt = run_dir / f"{recipe}_seed{seed}.pth"
            hist_path = ckpt.with_suffix(".history.json")
            if ckpt.exists() and hist_path.exists():
                log(f"{ckpt.name}: already trained, evaluating")
            else:
                log(f"{ckpt.name}: training")
                train(replace(base, augment=augment, seed=seed), npz_path, ckpt, device, log)
            hist = json.loads(hist_path.read_text())
            y, p = predict_probs(load_checkpoint(ckpt, device), test, device)
            m = clinical_metrics(y, p)
            rows.append(
                {
                    "recipe": recipe,
                    "seed": seed,
                    "best_epoch": hist["best_epoch"],
                    "best_val_acc": hist["best_val_acc"],
                    **{k: m[k] for k in KEYS},
                }
            )
    return rows


def summarize(rows: list[dict]) -> dict:
    """Mean and SD per recipe; aug minus noaug with a Welch t-test across seeds."""
    by = {r: [row for row in rows if row["recipe"] == r] for r in RECIPES}
    out: dict = {"n_seeds": {r: len(v) for r, v in by.items()}, "metrics": {}}
    for k in KEYS:
        a = np.array([row[k] for row in by["aug"]], float)
        b = np.array([row[k] for row in by["noaug"]], float)
        entry = {
            "aug_mean": float(a.mean()),
            "aug_sd": float(a.std(ddof=1)) if len(a) > 1 else float("nan"),
            "noaug_mean": float(b.mean()),
            "noaug_sd": float(b.std(ddof=1)) if len(b) > 1 else float("nan"),
            "diff": float(a.mean() - b.mean()),
            "welch_p": float("nan"),
        }
        if len(a) > 1 and len(b) > 1 and (a.std() > 0 or b.std() > 0):
            entry["welch_p"] = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        out["metrics"][k] = entry
    return out


def markdown(rows: list[dict], summary: dict) -> str:
    n = summary["n_seeds"]
    lines = [
        "# Seeds × recipes\n",
        f"Test set, threshold 0.5. {n['aug']} seeds with augmentation, {n['noaug']} without. "
        "Each run keeps its best-validation checkpoint.\n",
        "## Summary (mean ± SD across seeds)\n",
        "| metric | aug | no aug | aug − no aug | Welch p |",
        "|---|---|---|---|---|",
    ]
    for k, e in summary["metrics"].items():
        nd = 1 if k in ("fp", "fn") else 4
        lines.append(
            f"| {k} | {e['aug_mean']:.{nd}f} ± {e['aug_sd']:.{nd}f} | "
            f"{e['noaug_mean']:.{nd}f} ± {e['noaug_sd']:.{nd}f} | {e['diff']:+.{nd}f} | "
            f"{e['welch_p']:.3f} |"
        )
    lines += [
        "\nWith a handful of seeds the t-test has little power: read the SDs first.\n",
        "## Every run\n",
        "| recipe | seed | best epoch | best val acc | " + " | ".join(KEYS) + " |",
        "|---|---|---|---|" + "---|" * len(KEYS),
    ]
    for r in rows:
        vals = [str(r[k]) if k in ("fp", "fn") else f"{r[k]:.4f}" for k in KEYS]
        lines.append(
            f"| {r['recipe']} | {r['seed']} | {r['best_epoch']} | {r['best_val_acc']:.4f} | "
            + " | ".join(vals)
            + " |"
        )
    return "\n".join(lines) + "\n"
