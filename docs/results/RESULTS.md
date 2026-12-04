# Evaluation results

Data: `pneumoniamnist.npz` (624 test images). Checkpoints: aug = `best_densenet.pth`, noaug = `best_densenet_noaug.pth`

## Test set, threshold 0.5

| Metric | aug | noaug |
|---|---|---|
| accuracy | 0.8814 (0.854–0.904) | 0.8590 (0.829–0.884) |
| sensitivity | 0.9974 (0.986–1.000) | 1.0000 (0.990–1.000) |
| specificity | 0.6880 (0.626–0.744) | 0.6239 (0.560–0.684) |
| f1 | 0.9131 | 0.8986 |
| ppv | 0.8420 | 0.8159 |
| npv | 0.9938 | 1.0000 |
| auc | 0.9764 (0.964–0.987) | 0.9753 (0.961–0.987) |
| TP | 389 | 390 |
| FN | 1 | 0 |
| FP | 73 | 88 |
| TN | 161 | 146 |
| ECE | 0.1063 | 0.1416 |
| val accuracy | 0.9809 | 0.9828 |

95% intervals: Wilson for proportions, 2,000-sample bootstrap for AUC.

## Threshold chosen on validation

| | threshold | test sensitivity | test specificity | FN | FP |
|---|---|---|---|---|---|
| aug (val sensitivity ≥ 0.98) | 0.6041 | 0.9949 | 0.7265 | 2 | 64 |
| noaug (val sensitivity ≥ 0.98) | 0.5969 | 1.0000 | 0.6453 | 0 | 83 |

## Contrast check (pixel SD of the 28 px source image)

| | AUC of contrast alone | Spearman, contrast vs p (normals) | false alarms by normal-contrast quartile, flattest → sharpest |
|---|---|---|---|
| aug | 0.826 | -0.299 | 0.46 / 0.41 / 0.21 / 0.17 |
| noaug | 0.826 | -0.345 | 0.51 / 0.50 / 0.31 / 0.19 |

Median pixel SD: normal 43.1, pneumonia 33.7. Lower contrast is predictive by itself; flat normal films are where false alarms pile up.


## Paired comparison: aug vs noaug (test, threshold 0.5)

| both right | only aug right | only noaug right | both wrong | test | statistic | p |
|---|---|---|---|---|---|---|
| 529 | 21 | 7 | 67 | McNemar (chi2_cc) | 6.0357 | 0.0140 |

This compares two trained checkpoints on the same images. It does not say whether the two training recipes differ; that needs several seeds per recipe.

