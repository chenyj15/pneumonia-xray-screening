# Archived runs from the course notebooks

These are the numbers the course's Colab notebooks printed in May 2026, copied here with their source.
All three runs used the same recipe (DenseNet-121, ImageNet weights, AdamW 1e-4, batch 32, 15
epochs, best-validation checkpoint) and **no random seed**. Test set: 624 images, 234 normal and
390 pneumonia.

| Run | Source |
|---|---|
| **slides** | numbers in the final presentation, the summary table in the explainability notebook, and the analysis cell of the final notebook; the notebook outputs of this run were not saved |
| **part 2** | printed outputs of `Part2_Data_Processing.ipynb` (augmented model only) |
| **final** | printed outputs of `ML2_Final.ipynb`, the last notebook; counts read from its confusion-matrix figure. The committed checkpoints in `weights/` are this run: re-evaluating them reproduces every number ([RESULTS.md](RESULTS.md)) |

## Augmented model (flip + ±10° rotation), test set, threshold 0.5

| | slides | part 2 | final |
|---|---|---|---|
| accuracy | 0.9006 | 0.8862 | 0.8814 |
| sensitivity | 0.9897 | 0.9949 | 0.9974 |
| specificity | 0.7521 | 0.7051 | 0.6880 |
| F1 | 0.9257 | 0.9162 | 0.9131 |
| AUC | 0.9796 | 0.9694 | 0.9764 |
| TP / FN | 386 / 4 | 388 / 2 | 389 / 1 |
| TN / FP | 176 / 58 | 165 / 69 | 161 / 73 |
| best val accuracy (epoch) | 0.9847 (5) | 0.9828 (14) | 0.9809 (5) |

Part 2 counts are derived from its printed sensitivity and specificity (both are exact fractions of
390 and 234).

## No-augmentation control and the paired test

| | slides: aug | slides: no aug | final: aug | final: no aug |
|---|---|---|---|---|
| accuracy | 0.9006 | 0.9022 | 0.8814 | 0.8590 |
| sensitivity | 0.9897 | 0.9949 | 0.9974 | 1.0000 |
| specificity | 0.7521 | 0.7479 | 0.6880 | 0.6239 |
| F1 | 0.9257 | 0.9271 | 0.9131 | 0.8986 |
| AUC | 0.9796 | 0.9748 | 0.9764 | 0.9753 |
| accuracy, Wilson 95% CI | 0.8747–0.9217 | 0.8764–0.9231 | 0.8537–0.9045 | 0.8295–0.8841 |

| McNemar (statsmodels, continuity-corrected) | slides | final |
|---|---|---|
| both right / both wrong | 547 / 46 | 529 / 67 |
| only aug right | 15 | 21 |
| only no-aug right | 16 | 7 |
| χ² | 0.00 | 6.04 |
| p | 1.00 | 0.014 |

For the slides run, both-right and both-wrong are derived from the 31 disagreements and the two
accuracies. The final notebook's analysis cell still describes the slides run (p = 1.00) under
outputs that show p = 0.014.

## Training curves, final run (augmented)

| epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train loss | .1774 | .1019 | .0788 | .0775 | .0542 | .0524 | .0436 | .0487 | .0440 | .0272 | .0240 | .0202 | .0223 | .0243 | .0195 |
| val loss | .0968 | .1023 | .0822 | .0683 | .0610 | .0759 | .0639 | .0780 | .0529 | .0887 | .0504 | .0573 | .0822 | .0486 | .1113 |
| train acc | .9259 | .9607 | .9722 | .9724 | .9788 | .9802 | .9830 | .9824 | .9819 | .9898 | .9924 | .9930 | .9924 | .9915 | .9932 |
| val acc | .9656 | .9599 | .9676 | .9733 | **.9809** | .9733 | .9695 | .9752 | .9809 | .9695 | .9809 | .9790 | .9656 | .9733 | .9637 |
| no-aug train acc | .9441 | .9732 | .9843 | **.9941** | .9932 | .9960 | .9951 | .9890 | .9941 | .9987 | .9998 | .9985 | .9913 | .9989 | .9977 |
| no-aug val acc | .9656 | .9733 | .9771 | **.9828** | .9771 | .9733 | .9656 | .9676 | .9771 | .9771 | .9790 | .9695 | .9733 | .9714 | .9752 |

Bold: the saved checkpoint (first epoch with the best validation accuracy).

## Compute

| | slides | final | explainability notebook | this repo (`pxs profile`) |
|---|---|---|---|---|
| parameters | 6.96 M | 6,955,906 | 6,955,906 | 6,955,906 |
| FP32 size | ~27.8 MB | | 27.82 MB | 27.82 MB |
| CPU, ms / image (224 px) | 107.09 | 105.28 | 57.57 | 63.6 |
| GPU, ms / image | 14.59 | 15.15 | | |
| machine | Colab | Colab (GPU type not recorded) | Colab CPU runtime | 4-core ARM Linux, torch 2.4.1 |

`pxs profile --img-size 64` on the same ARM machine: 11.4 ms per image.

## Not used

The explainability notebook's metrics (accuracy 0.375, AUC 0.557) and its Grad-CAM images were
computed with a randomly initialised head: its own output says the checkpoint was not found. They
are left out. Its latency numbers do not depend on the weights and are kept above.
