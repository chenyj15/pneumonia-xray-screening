# Findings

What the course project's runs show once their numbers are put side by side. Every number here is
in [results/ARCHIVED_RUNS.md](results/ARCHIVED_RUNS.md) with its source. "Final run" means the
printed outputs of the last notebook.

## 1. The model is a high-sensitivity screen with many false alarms

Final run, test set (n = 624), threshold 0.5:

| | value | 95% CI |
|---|---|---|
| sensitivity | 0.997 (389 / 390) | 0.986–1.000 |
| specificity | 0.688 (161 / 234) | 0.626–0.744 |
| accuracy | 0.881 | 0.854–0.904 |
| AUC | 0.976 | |

74 errors: **1 missed pneumonia and 73 normal X-rays flagged**. Almost every error is a false
alarm. With AUC 0.976 the ranking is good; the operating point is not. A threshold above 0.5 would
trade a little sensitivity for a lot of specificity, which is why `pxs evaluate` now also reports
the test metrics at a threshold fitted on validation for a target sensitivity (0.98 by default).

## 2. Same notebook, three answers

The notebooks set no random seed, and three runs of the same recipe survive in the project files:

| run | accuracy | specificity | false alarms | missed |
|---|---|---|---|---|
| slides | 0.901 | 0.752 | 58 | 4 |
| part 2 | 0.886 | 0.705 | 69 | 2 |
| final | 0.881 | 0.688 | 73 | 1 |

Accuracy moves by 2 points and false alarms by 15 between runs that differ only in random state.
The slides reported the best of the three. Any single-run difference smaller than this spread is not
evidence of anything. `pxs train` now seeds everything (`--seed`, default 0), so CPU runs repeat
exactly; CUDA runs are close but not bit-exact.

## 3. The augmentation result does not replicate

The project trained a second model without flip and rotation and compared the two with McNemar's
test on the test images:

| | slides run | final run |
|---|---|---|
| accuracy, aug vs no aug | 0.901 vs 0.902 | 0.881 vs 0.859 |
| disagreements (aug right / no-aug right) | 31 (15 / 16) | 28 (21 / 7) |
| McNemar p | 1.00 | 0.014 |
| conclusion it supports | "a clean null result" | augmentation helps |

The slides presented the first column as a clean null. The final notebook's own output says the
opposite, while its analysis cell still has the old text. Neither column answers the question,
because McNemar's test asks whether **these two trained checkpoints** disagree more than chance on
these 624 images. The question was whether the **recipe** with augmentation generalises better, and
the main source of variation there is the training run itself, which section 2 shows is as large as
the effect. Answering it takes several seeds per recipe and a comparison of the two distributions
of test metrics: `make experiment` does exactly that.

What the final run does show: the no-aug model's extra errors are all false alarms (88 vs 73), and
it reached 0.994 training accuracy by epoch 4, against 0.972 with augmentation. That is consistent
with augmentation acting as a regulariser here, but one run each cannot carry the claim.

## 4. Validation accuracy says little about the test set

```mermaid
xychart-beta
    title "Final run, augmented: train (upper line at the end) and validation accuracy"
    x-axis "epoch" [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    y-axis "accuracy" 0.9 --> 1.0
    line [0.9259, 0.9607, 0.9722, 0.9724, 0.9788, 0.9802, 0.9830, 0.9824, 0.9819, 0.9898, 0.9924, 0.9930, 0.9924, 0.9915, 0.9932]
    line [0.9656, 0.9599, 0.9676, 0.9733, 0.9809, 0.9733, 0.9695, 0.9752, 0.9809, 0.9695, 0.9809, 0.9790, 0.9656, 0.9733, 0.9637]
```

Validation accuracy sits between 0.96 and 0.98 in every run, while test accuracy is 0.88 to 0.90.
MedMNIST builds validation as a random 10% of the source training set and uses the source's
separate validation set as test, so validation shares the training distribution and test does not.
Two consequences:

- Choosing the checkpoint by validation accuracy picks among models that all look alike on
  validation (0.9809 at epochs 5, 9 and 11 in the final run). It is a weak selector.
- A threshold fitted on validation will look better there than it does on test. It is still the
  honest way to choose one; fitting it on test would be worse.

The test set is also more balanced (37.5% normal) than training (roughly one normal to three pneumonia), which is part of
why specificity drops.

## 5. What Grad-CAM shows, and what it cannot

The final notebook's Grad-CAM figure (first two pneumonia test images, target class pneumonia,
layer `features.norm5`) puts the hottest region in the **centre of the chest, over the heart and
mediastinum**, spreading into the inner part of the image-right lung. The outer lung fields stay
cool. The slides described this as "broadly thoracic and lung regions", which is generous.

Three limits apply before reading anything into it:

- Two images are an anecdote. `pxs gradcam` now renders the three most confident TP, FN, FP and TN
  cases and reports, over the whole test set, the share of heat that falls in the outer 10% frame
  (0.36 would be no preference), so borders, corners and burned-in text show up as a number.
- The input is a 28 × 28 image blown up to 224 px, and the map is a 7 × 7 grid. One cell covers
  four source pixels. The map can separate "centre" from "edge"; it cannot separate a lung opacity
  from the heart border next to it.
- The explainability notebook's Grad-CAM images were made without the trained checkpoint (its own
  output says the file was not found), so they explain a random head. They are not used.

The synthetic sample is where the Grad-CAM code is checked against ground truth: an opacity is
planted in the left or right lung, and CI requires the map to put most of its heat on that side for
at least 80% of detected cases (locally it does for all 83).

## 6. Compute

DenseNet-121 here has 6.96 M parameters (27.8 MB in FP32). One 224 px image takes about 105 ms on
a Colab CPU, 15 ms on a Colab GPU and 64 ms on a 4-core ARM machine. That supports the project's
edge-device framing, with one caveat the project did not test: the network processes 224 × 224
pixels to look at a 28 × 28 image. On the same ARM machine a 64 px input takes 11 ms, 5.6× less.
Whether accuracy holds at 64 px, or improves with the higher-resolution MedMNIST+ images at 224 px
that actually contain more detail, are the two cheapest experiments to run next.

## 7. What would settle the open questions

1. `make experiment` on a GPU: at least three seeds per recipe (with and without augmentation),
   reported as mean ± standard deviation of test metrics; recipes compared across seeds, not
   checkpoints across images.
2. Re-evaluate the two course checkpoints with `make results`, which adds the validation-fitted
   threshold, calibration, AUC intervals and the per-image predictions CSV.
3. Grad-CAM summary over the full test set, and a lung-field mask to measure how much heat falls
   on the lungs versus the mediastinum.
4. Train at 64 px and on the 224 px MedMNIST+ release; compare accuracy against latency.
