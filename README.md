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
  TN, plus where the heat falls (centre vs border) over the whole test set; a contrast check that
  asks how much of the signal is plain image contrast.
- **Demo:** Streamlit: upload or pick a test X-ray, get P(pneumonia) and the Grad-CAM overlay.

Design and what changed from the notebooks: **[docs/DESIGN.md](docs/DESIGN.md)**.
Write-up: **[docs/FINDINGS.md](docs/FINDINGS.md)**.

## Results

The two committed course checkpoints, re-evaluated with `make results`
([docs/results/RESULTS.md](docs/results/RESULTS.md)), reproduce the final course notebook's
printed numbers to every digit. The spread and augmentation rows come from six new seeded runs
(`make experiment`, [docs/results/SEEDS.md](docs/results/SEEDS.md)).

| | |
|---|---|
| Data | 4,708 train (25.8% normal) / 524 validation / 624 test (234 normal, 390 pneumonia) |
| Test, threshold 0.5 | sensitivity **0.997** (389 / 390), specificity **0.688** (161 / 234), accuracy 0.881 (95% CI 0.854–0.904), AUC 0.976 (0.964–0.987) |
| Errors | 1 missed pneumonia, **73 false alarms**. The ranking is good, the operating point and the probabilities are not (calibration error 0.106) |
| Threshold fitted on validation | 0.604: test sensitivity 0.995, specificity 0.727, 9 fewer false alarms for 1 more miss |
| Contrast check | the pixel SD of the image alone, no model, gives AUC 0.826; normal films in the flattest quarter are flagged 2.7× as often as the sharpest (46% vs 17%) |
| Grad-CAM over the test set (561 non-empty maps) | heat avoids the border (0.20 vs 0.36 for a flat map) and concentrates in the central third over the heart and mediastinum (0.49 vs 0.33); false alarms are the most central (0.54) |
| Run-to-run spread | six seeded runs (2 recipes × 3 seeds, [SEEDS.md](docs/results/SEEDS.md)): test accuracy 0.851–0.902, false alarms 61–92, sensitivity ≥ 0.995 in all. The three unseeded course runs (0.881 / 0.886 / 0.901) sit inside that range; the slides reported the best one |
| Augmentation (flip + ±10° rotation) | **no measurable effect** across seeds: accuracy 0.871 ± 0.018 with vs 0.879 ± 0.026 without (Welch p = 0.69). The course's single-pair McNemar tests gave p = 1.00 in one run and p = 0.014 in the other; the second was a lucky pair |
| Validation vs test | saved checkpoints score 0.977–0.989 on validation but 0.851–0.902 on test, and the validation score does not rank the seeded runs' test accuracy (Spearman −0.33) |
| Compute | 6.96 M parameters, 27.8 MB FP32; per 224 px image 105 ms on a Colab CPU, 15 ms on a Colab GPU, 62 ms on a 4-core ARM CPU (11 ms at 64 px) |

<p align="center">
  <img src="docs/results/figures/roc.png" width="330" alt="ROC curves of both checkpoints">
  <img src="docs/results/figures/confusion_aug.png" width="290" alt="Confusion matrix, augmented model">
</p>

Grad-CAM for the most confident true positives, misses, false alarms and true negatives
(full-size: [gradcam_cases.png](docs/results/figures/gradcam_cases.png)):

<p align="center"><img src="docs/results/figures/gradcam_cases.png" width="420" alt="Grad-CAM cases"></p>

Write-up: [docs/FINDINGS.md](docs/FINDINGS.md). Course numbers, with their source notebook:
[docs/results/ARCHIVED_RUNS.md](docs/results/ARCHIVED_RUNS.md).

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
make test         # 34 tests, under a minute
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

Training wants a GPU; on a laptop CPU it takes hours.

The seeds × recipes experiment in one click on a free Colab GPU (about 80 minutes for six runs on a T4, resumable):
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chenyj15/pneumonia-xray-screening/blob/main/notebooks/colab_experiment.ipynb)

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
notebooks/             Colab runner for the seeds x recipes experiment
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
- [x] Re-evaluate the course checkpoints (`make results`); contrast check; Grad-CAM over the full test set
- [x] Seeds × recipes experiment (`make experiment`), resumable
- [x] Run it: 3 seeds per recipe on a Colab T4 ([SEEDS.md](docs/results/SEEDS.md)): no augmentation effect
- [ ] Contrast-normalised inputs: does specificity improve?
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
