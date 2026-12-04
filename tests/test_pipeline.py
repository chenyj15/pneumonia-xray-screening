"""CLI end to end on a tiny synthetic sample (mechanics only; the planted-signal checks run in CI)."""

import json

import numpy as np
import torch

from pxs.cli import EXIT_BAD_DATA, main
from pxs.model import pick_device
from pxs.train import TrainConfig, train

FAST = ["--img-size", "32", "--no-pretrained"]


def test_train_evaluate_gradcam(tiny_npz, tmp_path, monkeypatch):
    monkeypatch.setenv("PXS_DEVICE", "cpu")
    ckpt = tmp_path / "runs" / "tiny.pth"
    assert main(["train", "--data", str(tiny_npz), "--out", str(ckpt), "--epochs", "1", *FAST]) == 0
    hist = json.loads(ckpt.with_suffix(".history.json").read_text())
    assert hist["best_epoch"] == 1 and len(hist["epochs"]) == 1
    assert ckpt.with_suffix(".curves.png").exists()

    res = tmp_path / "res"
    args = ["--data", str(tiny_npz), "--img-size", "32", "--weights", str(ckpt)]
    assert main(["evaluate", *args, "--compare", str(ckpt), "--out", str(res)]) == 0
    metrics = json.loads((res / "metrics.json").read_text())
    assert set(metrics["models"]) == {"aug", "noaug"}
    assert metrics["comparison"]["a_only"] == metrics["comparison"]["b_only"] == 0
    rows = (res / "predictions.csv").read_text().splitlines()
    assert rows[0] == "split,index,label,p_aug,p_noaug" and len(rows) == 1 + 24 + 24
    assert "Paired comparison" in (res / "RESULTS.md").read_text()
    for f in ("roc.png", "confusion_aug.png", "confusion_noaug.png"):
        assert (res / "figures" / f).exists()

    figs = tmp_path / "figs"
    assert main(["gradcam", *args, "--k", "1", "--out", str(figs)]) == 0
    summary = json.loads((figs / "gradcam.json").read_text())
    assert summary["all_test"]["n"] == 24 and "planted_side_agreement" in summary
    assert (figs / "gradcam_cases.png").exists()


def test_seeded_training_is_repeatable_on_cpu(tiny_npz, tmp_path):
    cfg = TrainConfig(epochs=1, batch_size=16, img_size=32, pretrained=False, seed=3)
    states = []
    for i in range(2):
        train(cfg, tiny_npz, tmp_path / f"r{i}.pth", torch.device("cpu"), log=lambda *_: None)
        states.append(torch.load(tmp_path / f"r{i}.pth", weights_only=True))
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])


def test_bad_file_exits_3(tmp_path, capsys):
    bad = tmp_path / "bad.npz"
    np.savez(bad, train_images=np.zeros((2, 28, 28), np.uint8))
    assert main(["describe", "--data", str(bad)]) == EXIT_BAD_DATA
    assert main(["describe", "--data", str(tmp_path / "missing.npz")]) == EXIT_BAD_DATA
    assert "bad data file" in capsys.readouterr().err


def test_device_override(monkeypatch):
    monkeypatch.setenv("PXS_DEVICE", "cpu")
    assert pick_device().type == "cpu"


def test_experiment_runs_resumes_and_summarises(tiny_npz, tmp_path, monkeypatch):
    from pxs import experiment as E

    monkeypatch.setenv("PXS_DEVICE", "cpu")
    out = tmp_path / "res"
    args = ["--data", str(tiny_npz), "--seeds", "0", "1", "--epochs", "1", *FAST]
    assert main(["experiment", *args, "--runs", str(tmp_path / "runs"), "--out", str(out)]) == 0
    seeds = json.loads((out / "seeds.json").read_text())
    assert [(r["recipe"], r["seed"]) for r in seeds["runs"]] == [
        ("aug", 0),
        ("aug", 1),
        ("noaug", 0),
        ("noaug", 1),
    ]
    assert seeds["summary"]["n_seeds"] == {"aug": 2, "noaug": 2}
    assert "Welch p" in (out / "SEEDS.md").read_text()

    def no_training(*a, **k):
        raise AssertionError("finished runs must not be retrained")

    monkeypatch.setattr(E, "train", no_training)
    assert main(["experiment", *args, "--runs", str(tmp_path / "runs"), "--out", str(out)]) == 0


def test_summary_statistics():
    from pxs.experiment import summarize

    rows = [
        {
            "recipe": r,
            "seed": s,
            "accuracy": a,
            "sensitivity": 1,
            "specificity": a,
            "f1": a,
            "auc": a,
            "fp": 10,
            "fn": 1,
        }
        for r, s, a in [("aug", 0, 0.90), ("aug", 1, 0.88), ("noaug", 0, 0.86), ("noaug", 1, 0.85)]
    ]
    m = summarize(rows)["metrics"]["accuracy"]
    assert round(m["aug_mean"], 3) == 0.89 and round(m["noaug_mean"], 3) == 0.855
    assert round(m["diff"], 3) == 0.035 and 0 < m["welch_p"] < 1
    assert np.isnan(summarize(rows)["metrics"]["fp"]["welch_p"])  # no variance at all
