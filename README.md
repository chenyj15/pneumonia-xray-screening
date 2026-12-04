# Pneumonia X-ray Screening: DenseNet-121 + Grad-CAM

![ci](https://github.com/chenyj15/pneumonia-xray-screening/actions/workflows/ci.yml/badge.svg)

DenseNet-121 transfer learning on PneumoniaMNIST (5,856 pediatric chest X-rays, normal vs
pneumonia), rebuilt from a Machine Learning II course project's Colab notebooks into a tested
package. Same model and recipe, plus what the notebooks were missing to make their numbers
trustworthy: seeds, confidence intervals, a threshold chosen on validation, a correctly framed
ablation test, Grad-CAM checked against a known answer, and a demo app that feeds the model what it
was trained on.

- **Training:** ImageNet DenseNet-121 with a new 2-class head, AdamW 1e-4, 15 epochs, best
  validation checkpoint. Seeded; CPU runs repeat bit for bit.
- **Evaluation:** sensitivity, specificity, F1, PPV / NPV and AUC with Wilson and bootstrap 95%
  intervals; test metrics at a threshold fitted on validation; calibration error; every probability
  written to CSV.
- **Ablation:** paired McNemar test between two checkpoints on the same images (reproducing the
  notebook's statsmodels output exactly), and a resumable seeds × recipes experiment that compares
  augmentation against no augmentation across runs, which is the comparison that answers the question.
- **Explainability:** hook-free Grad-CAM on `features.norm5` for the most confident TP / FN / FP /
  TN, and the share of heat on the image border over the whole test set.
- **Demo:** Streamlit: upload or pick a test X-ray, get P(pneumonia) and the Grad-CAM overlay.

Design and what changed from the notebooks: **[docs/DESIGN.md](docs/DESIGN.md)**.
Write-up: **[docs/FINDINGS.md](docs/FINDINGS.md)**.

## Results from the course runs

| | |
|---|---|
| Data | 4,708 train / 524 validation / 624 test (234 normal, 390 pneumonia) |
| Test, threshold 0.5 (final run) | sensitivity **0.997** (389 / 390), specificity **0.688** (161 / 234), accuracy 0.881 (95% CI 0.854–0.904), F1 0.913, AUC 0.976 |
| Errors | 1 missed pneumonia, **73 false alarms**: the ranking is good (AUC 0.976), the 0.5 operating point is not |
| Run-to-run spread | three unseeded runs of the same notebook: test accuracy 0.881 / 0.886 / 0.901, false alarms 73 / 69 / 58. The slides reported the best one |
| Augmentation ablation | the slides' run gave McNemar p = 1.00 ("no effect"); the final run gives p = 0.014 ("helps"). Neither settles it: the test compares two checkpoints, and run-to-run spread is as large as the effect |
| Validation vs test | validation accuracy 0.96–0.98 in every run, test 0.88–0.90: validation is drawn from the training distribution, test is not |
| Grad-CAM | in the archived examples the heat peaks over the heart and mediastinum, not the outer lung fields; a 7 × 7 map over a 28 px image cannot tell an opacity from the heart border |
| Compute | 6.96 M parameters, 27.8 MB FP32; 105 ms per image on a Colab CPU, 15 ms on a Colab GPU; 64 ms at 224 px and 11 ms at 64 px on a 4-core ARM CPU |

All course numbers, with their source notebook: [docs/results/ARCHIVED_RUNS.md](docs/results/ARCHIVED_RUNS.md).
`make results` re-evaluates the course checkpoints in `weights/` and writes `docs/results/RESULTS.md`,
`metrics.json`, `predictions.csv` and the figures.

## What the sample run proves

The test data is synthetic, in the exact PneumoniaMNIST file layout: cartoon chests with two lung
fields and, for "pneumonia", a bright opacity planted in the left or right lung. CI trains
DenseNet-121 from scratch on it and checks:

| Planted in the sample | Found by the pipeline |
|---|---|
| an opacity in 70% of the test images | test AUC ≥ 0.95 (local run: 1.000, one miss in 120) |
| the side of the opacity | Grad-CAM puts most of its heat on that side in ≥ 80% of detected cases (local run: 83 / 83) |
| the notebook's printed metrics, McNemar table and Wilson intervals | reproduced to 4 decimals by `pxs.metrics` |
| a file with a missing array, wrong dtype or labels outside {0, 1} | rejected with exit code 3 |
| the same seed twice | identical checkpoints on CPU |

## Quickstart (sample data, CPU, about 2 minutes)

Needs Python 3.10 to 3.12.

```bash
git clone https://github.com/chenyj15/pneumonia-xray-screening.git
cd pneumonia-xray-screening
python3.11 -m venv .venv && source .venv/bin/activate
make install
make test         # 33 tests, ~20 s
make run-sample   # train on the synthetic sample, evaluate, Grad-CAM; fails if the signal is missed
```

Results go to `out/sample/results/` (`RESULTS.md`, `metrics.json`, `predictions.csv`, figures).

## Real data

```bash
make download     # PneumoniaMNIST 28 px, ~4 MB
make describe     # split sizes and class balance
make results      # evaluate the two course checkpoints in weights/ + McNemar, Grad-CAM, profile -> docs/results/
make app          # http://localhost:8501
```

Training wants a GPU (Colab is fine); on a laptop CPU it takes hours:

```bash
make experiment               # seeds 0 1 2 x (aug, noaug) -> docs/results/SEEDS.md; resumable
make experiment SEEDS="0 1 2 3 4"
make train SEED=1             # one run: runs/aug_seed1.pth (+ .history.json, .curves.png)
```

On Colab: `!pip install "pneumonia-xray-screening[data] @ git+https://github.com/chenyj15/pneumonia-xray-screening.git"`,
then the same `pxs` commands with `!` in front.

## Demo app

`make app` starts a Streamlit page: upload an X-ray or pick a PneumoniaMNIST test image, move the
decision threshold, see P(pneumonia) and the Grad-CAM overlay. Uploads are center-cropped and reduced
to 28 × 28 before the usual 224 px resize, because the model has never seen anything sharper. It is
an educational demo, not a diagnostic device.

## Layout

```
src/pxs/data.py        npz loading, transforms (same as the notebooks), layout check, download
src/pxs/model.py       DenseNet-121 with a 2-class head, checkpoint loading, device choice
src/pxs/train.py       seeded training loop, best-validation checkpoint, JSON history
src/pxs/experiment.py  seeds x recipes, resumable; mean / SD and Welch test across seeds
src/pxs/metrics.py     clinical metrics, Wilson / bootstrap CIs, McNemar, threshold, calibration
src/pxs/gradcam.py     hook-free Grad-CAM, overlay, case selection, border / side shares
src/pxs/inference.py   batch probabilities; one-image predict + explain (used by the app)
src/pxs/report.py      RESULTS.md, metrics.json, predictions.csv, figures
src/pxs/sample.py      synthetic sample with a planted opacity
src/pxs/cli.py         pxs sample | download | describe | train | experiment | evaluate | gradcam | profile
app/app.py             Streamlit demo
weights/               the two course checkpoints (with and without augmentation), 28 MB each
tests/                 pytest: metrics vs notebook output, data checks, Grad-CAM, CLI end to end
docs/                  design notes, findings, archived course results
```

## Limitations

- PneumoniaMNIST is 28 px crops from one hospital's pediatric X-rays. Nothing here measures
  performance on full-resolution or adult images, or on other hospitals.
- The headline numbers are from unseeded course runs; their spread is part of the result.
- Validation and test come from different source splits, so validation-based choices (checkpoint,
  threshold) are optimistic.
- Grad-CAM at 7 × 7 over a 28 px image is a coarse sanity check, not localisation.

## Roadmap

- [x] Package, CLI, tests and CI; course recipe unchanged so the archived checkpoints load
- [x] Seeds; CIs; validation-fitted threshold; calibration; per-image predictions
- [x] Grad-CAM checked on a planted signal; case grid and border share on real data
- [x] Demo app that reduces uploads to the training resolution
- [ ] Re-evaluate the course checkpoints (`make results`) and commit `docs/results/`
- [x] Seeds × recipes experiment (`make experiment`), resumable
- [ ] Run it: at least three seeds per recipe on a GPU, and commit `docs/results/SEEDS.md`
- [ ] Lung-field mask to measure Grad-CAM heat on lungs vs mediastinum
- [ ] Train at 64 px and on the 224 px MedMNIST+ images; accuracy against latency

## Background

Final project for Machine Learning II at the University of Chicago (spring 2026), first written
as Colab notebooks. This repository restructures them into a package; the re-analysis in
[docs/FINDINGS.md](docs/FINDINGS.md), the tests, the synthetic sample and the changes listed in
[docs/DESIGN.md](docs/DESIGN.md) were added afterwards.

## Data and references

- PneumoniaMNIST, [MedMNIST v2](https://medmnist.com/): Yang et al., *Scientific Data* 10, 41
  (2023), [doi:10.1038/s41597-022-01721-8](https://www.nature.com/articles/s41597-022-01721-8).
  Derived from Kermany et al., *Cell* (2018). CC BY 4.0.
- DenseNet: Huang et al., [arXiv:1608.06993](https://arxiv.org/abs/1608.06993);
  [torchvision densenet121](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.densenet121.html).
- Grad-CAM: Selvaraju et al., [arXiv:1610.02391](https://arxiv.org/abs/1610.02391);
  reference implementation [pytorch-grad-cam](https://github.com/jacobgil/pytorch-grad-cam).
