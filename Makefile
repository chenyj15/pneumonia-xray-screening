SHELL := /bin/bash
PY ?= python
DATA ?= data/raw/pneumoniamnist.npz
SAMPLE ?= data/sample/pneumoniamnist.npz
WEIGHTS ?= weights/best_densenet.pth
NOAUG ?= weights/best_densenet_noaug.pth
SEED ?= 0
RELEASE ?= https://github.com/chenyj15/pneumonia-xray-screening/releases/download/weights-v1
# The sample trains from scratch at 64 px so it runs on a CPU in about two minutes.
SAMPLE_FLAGS := --img-size 64

.PHONY: help install lint test sample run-sample download describe weights train train-noaug \
        evaluate gradcam profile results app clean

help: ## list targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "} {printf "  %-12s %s\n", $$1, $$2}'

install: ## package with the data, app and dev extras
	$(PY) -m pip install -e ".[data,app,dev]"

lint: ## ruff lint + format check
	ruff check . && ruff format --check .

test: ## pytest on a tiny synthetic sample (CPU, ~20 s)
	$(PY) -m pytest

# ---- synthetic sample with a planted opacity ----

sample: ## write the synthetic sample to data/sample
	pxs sample --out data/sample

run-sample: sample ## train on the sample; fail unless AUC >= 0.95 and Grad-CAM finds the planted side
	pxs train --data $(SAMPLE) --out out/sample/model.pth --epochs 5 --lr 1e-3 --no-pretrained $(SAMPLE_FLAGS)
	pxs evaluate --data $(SAMPLE) --weights out/sample/model.pth --out out/sample/results --min-auc 0.95 $(SAMPLE_FLAGS)
	pxs gradcam --data $(SAMPLE) --weights out/sample/model.pth --out out/sample/results/figures \
	  --min-side-agreement 0.8 $(SAMPLE_FLAGS)

# ---- real data ----

download: ## PneumoniaMNIST, 28 px (about 4 MB), to data/raw
	pxs download --out data/raw

describe: ## split sizes and class balance
	pxs describe --data $(DATA)

weights: ## the two archived checkpoints from the GitHub release, to weights/
	mkdir -p weights
	curl -fL -o $(WEIGHTS) $(RELEASE)/best_densenet.pth
	curl -fL -o $(NOAUG) $(RELEASE)/best_densenet_noaug.pth

train: ## train with augmentation (GPU recommended): make train SEED=1
	pxs train --data $(DATA) --out runs/aug_seed$(SEED).pth --seed $(SEED)

train-noaug: ## same without flip / rotation
	pxs train --data $(DATA) --out runs/noaug_seed$(SEED).pth --seed $(SEED) --no-augment

evaluate: ## metrics, CIs, val-fitted threshold and McNemar for the two checkpoints -> docs/results
	pxs evaluate --data $(DATA) --weights $(WEIGHTS) --compare $(NOAUG) --out docs/results

gradcam: ## Grad-CAM cases + per-image summary -> docs/results/figures
	pxs gradcam --data $(DATA) --weights $(WEIGHTS) --out docs/results/figures

profile: ## parameters, size, latency -> docs/results/profile.json
	pxs profile --weights $(WEIGHTS) --out docs/results/profile.json

results: evaluate gradcam profile ## everything above

app: ## Streamlit demo on http://localhost:8501
	PXS_WEIGHTS=$(WEIGHTS) PXS_DATA=$(DATA) streamlit run app/app.py

clean: ## remove generated sample data and outputs (keeps data/raw, weights, runs)
	rm -rf out data/sample
