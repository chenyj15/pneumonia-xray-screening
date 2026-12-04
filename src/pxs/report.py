"""Turn predictions into results files: JSON, Markdown and figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from . import metrics as M  # noqa: E402


def evaluate_model(y_val, p_val, y_test, p_test, target_sensitivity: float = 0.98) -> dict:
    """Everything reported for one checkpoint."""
    at_half = M.clinical_metrics(y_test, p_test, 0.5)
    t = M.threshold_for_sensitivity(y_val, p_val, target_sensitivity)
    pos, neg = at_half["tp"] + at_half["fn"], at_half["tn"] + at_half["fp"]
    return {
        "test_at_0.5": at_half,
        "ci95": {
            "accuracy": M.wilson_ci(at_half["tp"] + at_half["tn"], at_half["n"]),
            "sensitivity": M.wilson_ci(at_half["tp"], pos),
            "specificity": M.wilson_ci(at_half["tn"], neg),
            "auc": M.bootstrap_auc_ci(y_test, p_test),
        },
        "val_at_0.5": M.clinical_metrics(y_val, p_val, 0.5),
        "threshold_from_val": {
            "target_sensitivity": target_sensitivity,
            "threshold": t,
            "test": M.clinical_metrics(y_test, p_test, t),
        },
        "ece_test": M.expected_calibration_error(y_test, p_test),
    }


def _f(x: float, nd: int = 4) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _ci(ci) -> str:
    return f"{ci[0]:.3f}–{ci[1]:.3f}"


def results_markdown(results: dict, comparison: dict | None, header: str) -> str:
    names = list(results)
    lines = [f"# Evaluation results\n\n{header}\n", "## Test set, threshold 0.5\n"]
    lines.append("| Metric | " + " | ".join(names) + " |")
    lines.append("|---|" + "---|" * len(names))
    for key, ci_key in [
        ("accuracy", "accuracy"),
        ("sensitivity", "sensitivity"),
        ("specificity", "specificity"),
        ("f1", None),
        ("ppv", None),
        ("npv", None),
        ("auc", "auc"),
    ]:
        cells = []
        for n in names:
            r = results[n]
            cell = _f(r["test_at_0.5"][key])
            if ci_key:
                cell += f" ({_ci(r['ci95'][ci_key])})"
            cells.append(cell)
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    for key in ("tp", "fn", "fp", "tn"):
        lines.append(
            f"| {key.upper()} | "
            + " | ".join(str(results[n]["test_at_0.5"][key]) for n in names)
            + " |"
        )
    lines.append("| ECE | " + " | ".join(_f(results[n]["ece_test"]) for n in names) + " |")
    lines.append(
        "| val accuracy | "
        + " | ".join(_f(results[n]["val_at_0.5"]["accuracy"]) for n in names)
        + " |"
    )
    lines.append("\n95% intervals: Wilson for proportions, 2,000-sample bootstrap for AUC.\n")

    lines.append("## Threshold chosen on validation\n")
    lines.append("| | threshold | test sensitivity | test specificity | FN | FP |")
    lines.append("|---|---|---|---|---|---|")
    for n in names:
        t = results[n]["threshold_from_val"]
        m = t["test"]
        lines.append(
            f"| {n} (val sensitivity ≥ {t['target_sensitivity']}) | {t['threshold']:.4f} | "
            f"{_f(m['sensitivity'])} | {_f(m['specificity'])} | {m['fn']} | {m['fp']} |"
        )
    contrast = {n: results[n]["contrast"] for n in names if "contrast" in results[n]}
    if contrast:
        lines.append("\n## Contrast check (pixel SD of the 28 px source image)\n")
        lines.append(
            "| | AUC of contrast alone | Spearman, contrast vs p (normals) | "
            "false alarms by normal-contrast quartile, flattest → sharpest |"
        )
        lines.append("|---|---|---|---|")
        for n, c in contrast.items():
            rates = " / ".join(f"{r:.2f}" for r in c["false_alarm_rate_by_quartile"])
            lines.append(
                f"| {n} | {c['auc_contrast_only']:.3f} | "
                f"{c['spearman_contrast_vs_prob_normals']:+.3f} | {rates} |"
            )
        md = next(iter(contrast.values()))["median_sd"]
        lines.append(
            f"\nMedian pixel SD: normal {md['normal']:.1f}, pneumonia {md['pneumonia']:.1f}. "
            "Lower contrast is predictive by itself; flat normal films are where false alarms pile up.\n"
        )
    if comparison:
        c = comparison
        lines.append(f"\n## Paired comparison: {names[0]} vs {names[1]} (test, threshold 0.5)\n")
        lines.append(
            "| both right | only "
            + names[0]
            + " right | only "
            + names[1]
            + " right | both wrong | test | statistic | p |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        lines.append(
            f"| {c['both_right']} | {c['a_only']} | {c['b_only']} | {c['both_wrong']} | "
            f"McNemar ({c['method']}) | {c['statistic']:.4f} | {c['p_value']:.4f} |"
        )
        lines.append(
            "\nThis compares two trained checkpoints on the same images. It does not say whether the "
            "two training recipes differ; that needs several seeds per recipe.\n"
        )
    return "\n".join(lines) + "\n"


def write_predictions(
    path: Path, rows: dict[str, tuple[np.ndarray, dict[str, np.ndarray]]]
) -> None:
    """rows: split -> (labels, {model name: probs})."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        names = list(next(iter(rows.values()))[1])
        w.writerow(["split", "index", "label", *[f"p_{n}" for n in names]])
        for split, (y, probs) in rows.items():
            for i in range(len(y)):
                w.writerow([split, i, int(y[i]), *[f"{probs[n][i]:.6f}" for n in names]])


def plot_roc(path: Path, y_test, probs: dict[str, np.ndarray], results: dict) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for name, p in probs.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC {results[name]['test_at_0.5']['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="1 − specificity", ylabel="sensitivity", title="ROC, test set")
    ax.legend(loc="lower right")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion(path: Path, m: dict, title: str) -> None:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    ax.set_xticks([0, 1], ["normal", "pneumonia"])
    ax.set_yticks([0, 1], ["normal", "pneumonia"])
    ax.set(xlabel="predicted", ylabel="true", title=title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_history(path: Path, histories: dict[str, dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, h in histories.items():
        ep = [r["epoch"] for r in h["epochs"]]
        for ax, key in zip(axes, ("loss", "acc"), strict=True):
            line = ax.plot(ep, [r[f"train_{key}"] for r in h["epochs"]], label=f"{name} train")[0]
            ax.plot(
                ep,
                [r[f"val_{key}"] for r in h["epochs"]],
                "--",
                color=line.get_color(),
                label=f"{name} val",
            )
    axes[0].set(title="loss", xlabel="epoch")
    axes[1].set(title="accuracy", xlabel="epoch")
    axes[1].legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_gradcam_grid(path: Path, panels: list[tuple[np.ndarray, np.ndarray, str]]) -> None:
    """panels: (model input, overlay, title). Two columns per case."""
    fig, axes = plt.subplots(len(panels), 2, figsize=(5, 2.6 * len(panels)), squeeze=False)
    for row, (img, ov, title) in zip(axes, panels, strict=True):
        row[0].imshow(img)
        row[0].set_title(title, fontsize=8)
        row[1].imshow(ov)
        row[1].set_title("Grad-CAM, pneumonia class", fontsize=8)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def dump_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=float))
