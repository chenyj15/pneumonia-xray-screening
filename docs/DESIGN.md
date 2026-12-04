# Design notes

## Scope

A benchmark study, not a clinical tool. PneumoniaMNIST is 28 × 28 crops of one hospital's pediatric
X-rays; nothing here says how a model would do on full-resolution images from elsewhere. The goal
of the repository is that every number about the course model can be regenerated and questioned.

## What changed from the notebooks

| Notebook | Here | Why |
|---|---|---|
| no seed | `--seed` (default 0) seeds Python, NumPy, torch and the shuffle | three unseeded runs disagree by 2 accuracy points (FINDINGS §2) |
| `medmnist` dataset class | read the `.npz` directly; `medmnist` only downloads | one dependency less at train time; tests run on synthetic files in the same layout |
| no checks on the data file | `check_layout`: keys, dtype, lengths, labels in {0, 1}; exit code 3 | a wrong file should stop the run, not train on garbage |
| `targets.squeeze()` | labels returned as ints | squeezing a batch of one gives a 0-d tensor |
| metrics at 0.5 only | + Wilson / bootstrap CIs, a validation-fitted threshold, calibration, per-image CSV | the 0.5 operating point is where the false alarms come from |
| McNemar read as "augmentation does / does not help" | same test, labelled as a checkpoint comparison; `pxs experiment` for the recipe question | one pair of checkpoints cannot answer it (FINDINGS §3) |
| Grad-CAM on the first two pneumonia images | most confident TP / FN / FP / TN, plus centre and border shares over the whole test set | anecdotes are easy to over-read |
| `pytorch-grad-cam` | ~20-line hook-free implementation | see below |
| app resizes uploads straight to 224 px | uploads reduced to 28 × 28 first | the model has only seen 28 px images |
| explainability notebook ran without a checkpoint | all commands load a checkpoint explicitly and fail if it is missing | its metrics and maps came from a random head |

The recipe itself (DenseNet-121, ImageNet weights, Linear(1024, 2), CrossEntropy, AdamW lr 1e-4,
batch 32, 15 epochs, best validation accuracy, same transforms in the same order) is unchanged, so
the archived checkpoints load and evaluate exactly as they did in Colab.

## Data

`data.py` reads `{split}_images` (N × 28 × 28 uint8) and `{split}_labels`. Each image goes through
`Resize(224) → Grayscale(3) → [RandomHorizontalFlip, RandomRotation(10)] → ToTensor → Normalize(0.5,
0.5)`, exactly as in the notebooks. Validation and test are never augmented or shuffled.

## Evaluation

Pneumonia is the positive class; a case is called positive when P(pneumonia) ≥ threshold. At 0.5
this is the same as the notebooks' argmax. Proportions get Wilson intervals, AUC a 2,000-sample
percentile bootstrap. The extra operating point is the highest threshold that keeps validation
sensitivity at or above a target (0.98), then reported on test. McNemar uses the exact binomial
test when there are fewer than 25 disagreements and the continuity-corrected χ² otherwise, which
reproduces the statsmodels numbers printed in the notebook (tested).

`predictions.csv` keeps every validation and test probability, so later analysis does not need a
GPU or the checkpoint.

## Grad-CAM

Torchvision's DenseNet ends with `classifier(flatten(avgpool(relu(features(x)))))`, and that ReLU is
in-place on the output of `features.norm5`, the layer Grad-CAM targets. Instead of hooking a tensor
that is overwritten a moment later, `gradcam.py` replays the last three steps itself, so the feature
map A is a normal tensor and `torch.autograd.grad(score, A)` gives the gradient directly. A test
checks the replayed logits equal `model(x)`. The map is `ReLU(Σ_k mean(∂score/∂A_k) · A_k)`,
min-max scaled on the 7 × 7 grid and resized bilinearly, the same order pytorch-grad-cam uses. Not
depending on that package also drops OpenCV from the install.

## Synthetic sample and CI

`pxs sample` writes a file in the real layout: cartoon chests with two dark lung fields, and for
"pneumonia" a bright opacity in one of them, with the side stored alongside. CI trains DenseNet-121
from scratch on it at 64 px for five epochs (about a minute on a CPU) and fails unless test AUC is
at least 0.95 and Grad-CAM puts most of its heat on the planted side for at least 80% of detected
cases. That checks the training loop, the evaluation and the explanation code against a known
answer; it says nothing about real X-rays.

## Weights

The two course checkpoints (28 MB each, under GitHub's 50 MB warning size) are committed in
`weights/`, so `make results` works straight after a clone. New runs go to `runs/`, which is
ignored.

## Seeds × recipes

`pxs experiment` trains every (recipe, seed) pair, skipping pairs whose checkpoint and history
already exist, evaluates each checkpoint on test and writes `SEEDS.md` / `seeds.json`: per-run
metrics, mean ± SD per recipe, and aug − no aug with a Welch t-test across seeds. That is the
comparison the augmentation question needs; McNemar on one pair of checkpoints is not.
