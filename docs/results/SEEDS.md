# Seeds × recipes

Test set, threshold 0.5. 3 seeds with augmentation, 3 without. Each run keeps its best-validation checkpoint.

## Summary (mean ± SD across seeds)

| metric | aug | no aug | aug − no aug | Welch p |
|---|---|---|---|---|
| accuracy | 0.8713 ± 0.0177 | 0.8793 ± 0.0261 | -0.0080 | 0.685 |
| sensitivity | 0.9991 ± 0.0015 | 0.9974 ± 0.0026 | +0.0017 | 0.387 |
| specificity | 0.6581 ± 0.0493 | 0.6823 ± 0.0653 | -0.0242 | 0.637 |
| f1 | 0.9067 ± 0.0115 | 0.9119 ± 0.0175 | -0.0053 | 0.690 |
| auc | 0.9727 ± 0.0041 | 0.9718 ± 0.0096 | +0.0008 | 0.899 |
| fp | 80.0 ± 11.5 | 74.3 ± 15.3 | +5.7 | 0.637 |
| fn | 0.3 ± 0.6 | 1.0 ± 1.0 | -0.7 | 0.387 |

With a handful of seeds the t-test has little power: read the SDs first.

## Every run

| recipe | seed | best epoch | best val acc | accuracy | sensitivity | specificity | f1 | auc | fp | fn |
|---|---|---|---|---|---|---|---|---|---|---|
| aug | 0 | 11 | 0.9809 | 0.8526 | 1.0000 | 0.6068 | 0.8945 | 0.9679 | 92 | 0 |
| aug | 1 | 8 | 0.9790 | 0.8878 | 0.9974 | 0.7051 | 0.9175 | 0.9751 | 69 | 1 |
| aug | 2 | 14 | 0.9885 | 0.8734 | 1.0000 | 0.6624 | 0.9080 | 0.9750 | 79 | 0 |
| noaug | 0 | 1 | 0.9809 | 0.8510 | 0.9949 | 0.6111 | 0.8930 | 0.9737 | 91 | 2 |
| noaug | 1 | 13 | 0.9809 | 0.9022 | 1.0000 | 0.7393 | 0.9275 | 0.9803 | 61 | 0 |
| noaug | 2 | 9 | 0.9771 | 0.8846 | 0.9974 | 0.6966 | 0.9153 | 0.9615 | 71 | 1 |
