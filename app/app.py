"""Streamlit demo: chest X-ray -> P(pneumonia) -> Grad-CAM. Educational only, not a diagnostic device.

PXS_WEIGHTS=weights/best_densenet.pth streamlit run app/app.py
"""

import os
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from pxs.data import CLASS_NAMES, NPZ_NAME
from pxs.inference import explain_image
from pxs.model import load_checkpoint, pick_device

WEIGHTS = Path(os.environ.get("PXS_WEIGHTS", "weights/best_densenet.pth"))
DATA = Path(os.environ.get("PXS_DATA", f"data/raw/{NPZ_NAME}"))

st.set_page_config(page_title="Pneumonia screening demo", layout="centered")
st.title("Pneumonia screening demo")
st.caption("DenseNet-121 fine-tuned on PneumoniaMNIST. Educational demo, not a diagnostic device.")


@st.cache_resource
def get_model(path: str):
    device = pick_device()
    return load_checkpoint(path, device), device


if not WEIGHTS.exists():
    st.error(
        f"No checkpoint at `{WEIGHTS}`. Put the course checkpoints in weights/, or set PXS_WEIGHTS."
    )
    st.stop()
model, device = get_model(str(WEIGHTS))

threshold = st.slider("Decision threshold for pneumonia", 0.05, 0.95, 0.50, 0.05)
source = st.radio("Image", ["Upload", "PneumoniaMNIST test image"], horizontal=True)
img, truth, match = None, None, True
if source == "Upload":
    upload = st.file_uploader("Chest X-ray (PNG or JPEG)", type=["png", "jpg", "jpeg"])
    match = st.checkbox("Reduce to 28 × 28 first, as in training", value=True)
    if upload:
        img = Image.open(upload)
else:
    if not DATA.exists():
        st.info("Run `make download` first.")
        st.stop()
    with np.load(DATA) as z:
        images, labels = z["test_images"], z["test_labels"].reshape(-1)
    i = int(st.number_input("Test image index", 0, len(images) - 1, 0))
    img, truth, match = Image.fromarray(images[i]), CLASS_NAMES[labels[i]], False

if img is not None:
    out = explain_image(model, img, device, threshold, match_training=match)
    left, right = st.columns(2)
    left.image((out["model_input"] * 255).astype(np.uint8), caption="model input (224 px)")
    right.image(out["overlay"], caption="Grad-CAM, pneumonia class")
    st.metric("P(pneumonia)", f"{out['prob_pneumonia']:.1%}")
    verdict = f"**Prediction at threshold {threshold:.2f}:** {out['label']}"
    st.markdown(verdict + (f"  ·  **label:** {truth}" if truth else ""))
