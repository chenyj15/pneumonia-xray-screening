"""Command line: pxs sample | download | describe | train | experiment | evaluate | gradcam | profile."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EXIT_CHECK_FAILED = 1
EXIT_BAD_DATA = 3


def _loaders(args, splits=("val", "test")):
    from .data import build_transforms, NpzSplit  # noqa: I001
    from torch.utils.data import DataLoader

    tf = build_transforms(args.img_size)
    return {s: DataLoader(NpzSplit(args.data, s, tf), batch_size=args.batch_size) for s in splits}


def cmd_sample(args):
    from .sample import write_sample

    print(f"wrote {write_sample(args.out, seed=args.seed)}")


def cmd_download(args):
    from .data import check_layout, download

    path = download(args.out)
    print(f"downloaded {path}")
    print(json.dumps(check_layout(path), indent=2))


def cmd_describe(args):
    from .data import check_layout

    for split, c in check_layout(args.data).items():
        print(
            f"{split:<6} {c['n']:>6}  normal {c['normal']:>5}  pneumonia {c['pneumonia']:>5}  ({c['pneumonia'] / c['n']:.1%} pneumonia)"
        )


def cmd_train(args):
    from .data import check_layout
    from .model import pick_device
    from .report import plot_history
    from .train import TrainConfig, train

    check_layout(args.data)
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        augment=not args.no_augment,
        seed=None if args.seed < 0 else args.seed,
        img_size=args.img_size,
        pretrained=not args.no_pretrained,
        num_workers=args.workers,
    )
    device = pick_device()
    print(f"device {device}; {cfg}")
    h = train(cfg, args.data, args.out, device)
    out = Path(args.out)
    plot_history(out.with_suffix(".curves.png"), {out.stem: h})
    print(f"best val acc {h['best_val_acc']:.4f} at epoch {h['best_epoch']}; checkpoint {out}")


def cmd_experiment(args):
    from . import experiment as E
    from .data import check_layout
    from .model import pick_device
    from .report import dump_json
    from .train import TrainConfig

    check_layout(args.data)
    base = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
        pretrained=not args.no_pretrained,
        num_workers=args.workers,
    )
    rows = E.run(args.data, args.runs, args.seeds, base, pick_device())
    summary = E.summarize(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "SEEDS.md").write_text(E.markdown(rows, summary))
    dump_json(out / "seeds.json", {"runs": rows, "summary": summary})
    print(E.markdown(rows, summary))


def cmd_evaluate(args):
    from . import metrics as M
    from . import report as R
    from .data import check_layout
    from .inference import predict_probs
    from .model import load_checkpoint, pick_device

    counts = check_layout(args.data)
    device = pick_device()
    loaders = _loaders(args)
    models = {args.name: args.weights}
    if args.compare:
        models[args.compare_name] = args.compare
    results, probs = {}, {"val": {}, "test": {}}
    for name, path in models.items():
        model = load_checkpoint(path, device)
        y_val, probs["val"][name] = predict_probs(model, loaders["val"], device)
        y_test, probs["test"][name] = predict_probs(model, loaders["test"], device)
        results[name] = R.evaluate_model(
            y_val, probs["val"][name], y_test, probs["test"][name], args.target_sensitivity
        )
        with np.load(args.data) as z:
            results[name]["contrast"] = M.contrast_check(
                z["test_images"], y_test, probs["test"][name]
            )
        m = results[name]["test_at_0.5"]
        print(
            f"{name}: acc {m['accuracy']:.4f} sens {m['sensitivity']:.4f} spec {m['specificity']:.4f} auc {m['auc']:.4f}"
        )
    comparison = None
    if args.compare:
        a, b = list(models)
        comparison = M.mcnemar(y_test, probs["test"][a] >= 0.5, probs["test"][b] >= 0.5)
        print(f"McNemar {a} vs {b}: {comparison}")

    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    header = (
        f"Data: `{Path(args.data).name}` ({counts['test']['n']} test images). Checkpoints: "
        + ", ".join(f"{n} = `{Path(p).name}`" for n, p in models.items())
    )
    (out / "RESULTS.md").write_text(R.results_markdown(results, comparison, header))
    R.dump_json(out / "metrics.json", {"data": counts, "models": results, "comparison": comparison})
    R.write_predictions(
        out / "predictions.csv", {"val": (y_val, probs["val"]), "test": (y_test, probs["test"])}
    )
    R.plot_roc(out / "figures" / "roc.png", y_test, probs["test"], results)
    for name in models:
        R.plot_confusion(
            out / "figures" / f"confusion_{name}.png", results[name]["test_at_0.5"], f"{name}, test"
        )
    print(f"wrote {out}/RESULTS.md")

    worst = min(r["test_at_0.5"]["auc"] for r in results.values())
    if args.min_auc is not None and worst < args.min_auc:
        print(f"CHECK FAILED: test AUC {worst:.4f} < {args.min_auc}")
        return EXIT_CHECK_FAILED
    return 0


def cmd_gradcam(args):
    from . import gradcam as G
    from . import report as R
    from .data import CLASS_NAMES
    from .inference import predict_probs
    from .model import load_checkpoint, pick_device

    device = pick_device()
    model = load_checkpoint(args.weights, device)
    loader = _loaders(args, ("test",))["test"]
    ds = loader.dataset
    y, p = predict_probs(model, loader, device)
    cases = G.select_cases(y, p, k=args.k)

    panels, case_rows = [], []
    for kind, idxs in cases.items():
        for i in idxs:
            x = ds[i][0].unsqueeze(0).to(device)
            cam, _ = G.gradcam(model, x)
            img = G.denormalize(x[0])
            panels.append(
                (img, G.overlay(img, cam[0]), f"{kind} #{i}: {CLASS_NAMES[y[i]]}, p = {p[i]:.3f}")
            )
            case_rows.append(
                {
                    "kind": kind,
                    "index": i,
                    "label": int(y[i]),
                    "prob": float(p[i]),
                    "border_share": G.border_share(cam[0]),
                    "center_share": G.center_share(cam[0]),
                }
            )

    summary = {"cases": case_rows}
    if not args.cases_only:  # one map per test image, for numbers rather than anecdotes
        cams = np.concatenate([G.gradcam(model, x.to(device))[0] for x, _ in loader])
        border = np.array([G.border_share(c) for c in cams])
        center = np.array([G.center_share(c) for c in cams])
        pred = p >= 0.5
        kinds = {
            "TP": (y == 1) & pred,
            "FN": (y == 1) & ~pred,
            "FP": (y == 0) & pred,
            "TN": (y == 0) & ~pred,
        }

        def stats_for(mask):
            ok = mask & ~np.isnan(border)
            return {
                "n": int(mask.sum()),
                "empty_maps": int((mask & np.isnan(border)).sum()),
                "border_share_mean": float(border[ok].mean()) if ok.any() else None,
                "center_share_mean": float(center[ok].mean()) if ok.any() else None,
            }

        summary["all_test"] = {
            **stats_for(np.ones(len(cams), bool)),
            "no_preference": {"border_share": 0.36, "center_share": 1 / 3},
            "by_outcome": {k: stats_for(m) for k, m in kinds.items()},
        }
        with np.load(args.data) as z:
            side = z["test_lesion_side"] if "test_lesion_side" in z else None
        if side is not None:  # synthetic sample: does the map point at the planted opacity?
            hit = (side >= 0) & (p >= 0.5)
            right = np.array([G.side_share(c) for c in cams])
            agree = ((right > 0.5) == (side == 1))[hit]
            summary["planted_side_agreement"] = {
                "n": int(hit.sum()),
                "share": float(agree.mean()) if hit.any() else 0.0,
            }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    R.save_gradcam_grid(out / "gradcam_cases.png", panels)
    R.dump_json(out / "gradcam.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    print(f"wrote {out}/gradcam_cases.png")

    agree = summary.get("planted_side_agreement")
    if args.min_side_agreement is not None and (
        agree is None or agree["share"] < args.min_side_agreement
    ):
        print(f"CHECK FAILED: Grad-CAM side agreement {agree} < {args.min_side_agreement}")
        return EXIT_CHECK_FAILED
    return 0


def cmd_profile(args):
    from .model import build_densenet121, load_checkpoint
    from .profiling import latency_ms, machine, size_profile

    model = load_checkpoint(args.weights) if args.weights else build_densenet121(pretrained=False)
    prof = size_profile(model, args.weights)
    prof["machine"] = machine()
    prof["cpu_latency_ms"] = latency_ms(model, "cpu", args.img_size, runs=args.runs)
    import torch

    if torch.cuda.is_available():
        prof["cuda_latency_ms"] = latency_ms(model, "cuda", args.img_size, runs=100, warmup=20)
        prof["gpu"] = torch.cuda.get_device_name(0)
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        prof["mps_latency_ms"] = latency_ms(model, "mps", args.img_size, runs=50, warmup=10)
    print(json.dumps(prof, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(prof, indent=2))


def cmd_plot_history(args):
    from .report import plot_history

    plot_history(
        Path(args.out),
        {Path(h).name.split(".")[0]: json.loads(Path(h).read_text()) for h in args.histories},
    )
    print(f"wrote {args.out}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="pxs", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def data_args(p, batch=8):  # small batches: DenseNet at 224 px gets slow on CPUs with big ones
        p.add_argument("--data", default="data/raw/pneumoniamnist.npz")
        p.add_argument("--img-size", type=int, default=224)
        p.add_argument("--batch-size", type=int, default=batch)

    p = sub.add_parser("sample", help="write the synthetic sample")
    p.add_argument("--out", default="data/sample")
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(fn=cmd_sample)

    p = sub.add_parser("download", help="download PneumoniaMNIST (needs the [data] extra)")
    p.add_argument("--out", default="data/raw")
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("describe", help="split sizes and class balance")
    p.add_argument("--data", default="data/raw/pneumoniamnist.npz")
    p.set_defaults(fn=cmd_describe)

    p = sub.add_parser("train", help="fine-tune DenseNet-121, keep the best-validation checkpoint")
    data_args(p, batch=32)
    p.add_argument("--out", required=True, help="checkpoint path, e.g. runs/aug_seed0.pth")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument(
        "--seed", type=int, default=0, help="-1 for unseeded, like the original notebooks"
    )
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--workers", type=int, default=0)
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser("experiment", help="several seeds x (aug, noaug), resumable")
    data_args(p, batch=32)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--runs", default="runs/seeds", help="where checkpoints go")
    p.add_argument("--out", default="docs/results", help="where SEEDS.md and seeds.json go")
    p.set_defaults(fn=cmd_experiment)

    p = sub.add_parser(
        "evaluate", help="metrics, CIs, val-fitted threshold, optional paired comparison"
    )
    data_args(p)
    p.add_argument("--weights", required=True)
    p.add_argument("--name", default="aug")
    p.add_argument("--compare")
    p.add_argument("--compare-name", default="noaug")
    p.add_argument("--target-sensitivity", type=float, default=0.98)
    p.add_argument("--out", default="out/results")
    p.add_argument("--min-auc", type=float, help="exit 1 if a model's test AUC is below this")
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser("gradcam", help="Grad-CAM for the most confident TP/FN/FP/TN + border share")
    data_args(p)
    p.add_argument("--weights", required=True)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--out", default="out/figures")
    p.add_argument(
        "--cases-only", action="store_true", help="skip the per-image summary over the test set"
    )
    p.add_argument("--min-side-agreement", type=float, help="sample only: exit 1 below this")
    p.set_defaults(fn=cmd_gradcam)

    p = sub.add_parser("profile", help="parameters, size, latency")
    p.add_argument("--weights")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--out")
    p.set_defaults(fn=cmd_profile)

    p = sub.add_parser("plot-history", help="training curves from *.history.json")
    p.add_argument("histories", nargs="+")
    p.add_argument("--out", default="out/training_curves.png")
    p.set_defaults(fn=cmd_plot_history)
    return ap


def main(argv=None) -> int:
    from .data import LayoutError

    args = build_parser().parse_args(argv)
    try:
        return args.fn(args) or 0
    except LayoutError as e:
        print(f"bad data file: {e}", file=sys.stderr)
        return EXIT_BAD_DATA
    except FileNotFoundError as e:
        print(f"not found: {e.filename}", file=sys.stderr)
        return EXIT_BAD_DATA


if __name__ == "__main__":
    sys.exit(main())
