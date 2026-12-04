"""Predict and explain one image: used by the demo app, testable without Streamlit."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .data import CLASS_NAMES, IMG_SIZE, build_transforms, to_source_resolution
from .gradcam import denormalize, gradcam, overlay


@torch.no_grad()
def predict_probs(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    """(labels, P(pneumonia)) for every image in a loader, in loader order."""
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.softmax(model(x.to(device)), 1)[:, 1].cpu().numpy())
        ys.append(np.asarray(y))
    return np.concatenate(ys), np.concatenate(ps)


def explain_image(
    model,
    img: Image.Image,
    device="cpu",
    threshold: float = 0.5,
    match_training: bool = True,
    img_size: int = IMG_SIZE,
) -> dict:
    """Probability, label and Grad-CAM overlay for a PIL image.

    With match_training (default) the image is first reduced to 28 x 28 the way MedMNIST built the
    dataset, because that is the only resolution the model was trained on.
    """
    src = to_source_resolution(img) if match_training else img.convert("L")
    x = build_transforms(img_size)(src).unsqueeze(0).to(device)
    cams, probs = gradcam(model, x, target_class=1)
    p = float(probs[0])
    return {
        "prob_pneumonia": p,
        "label": CLASS_NAMES[int(p >= threshold)],
        "threshold": threshold,
        "model_input": denormalize(x[0]),
        "cam": cams[0],
        "overlay": overlay(denormalize(x[0]), cams[0]),
    }
