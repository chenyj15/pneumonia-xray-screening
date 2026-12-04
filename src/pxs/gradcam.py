"""Grad-CAM for torchvision's DenseNet-121, without hooks.

DenseNet's forward is ``classifier(flatten(avgpool(relu(features(x)))))`` and the ReLU is in-place.
Rather than hooking ``features.norm5`` (whose output that ReLU overwrites), the forward is replayed
here so the feature map A is an ordinary tensor and dScore/dA comes from autograd directly.
The target layer is the same one the notebooks used with pytorch-grad-cam (``features.norm5``).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps


def forward_with_features(model, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (A = features(x), logits). The logits equal model(x)."""
    feats = model.features(x)
    pooled = torch.flatten(F.adaptive_avg_pool2d(F.relu(feats), 1), 1)
    return feats, model.classifier(pooled)


def gradcam(model, x: torch.Tensor, target_class: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAM maps for a batch. Returns (cams N x H x W in [0, 1], P(target_class) per image).

    cam = ReLU(sum_k w_k A_k) with w_k = spatial mean of dScore/dA_k, min-max scaled per image on the
    feature grid (7 x 7 for a 224 px input) and then bilinearly resized to the input size.
    """
    model.eval()
    with torch.enable_grad():
        feats, logits = forward_with_features(model, x)
        score = logits[:, target_class].sum()
        (grads,) = torch.autograd.grad(score, feats)
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(1, keepdim=True)).detach()
    flat = cam.flatten(1)
    lo, hi = flat.min(1).values.view(-1, 1, 1, 1), flat.max(1).values.view(-1, 1, 1, 1)
    cam = (cam - lo) / (hi - lo + 1e-7)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    prob = torch.softmax(logits.detach(), 1)[:, target_class]
    return cam.clamp(0, 1).cpu().numpy(), prob.cpu().numpy()


def denormalize(x: torch.Tensor) -> np.ndarray:
    """C x H x W tensor in [-1, 1] -> H x W x 3 float image in [0, 1]."""
    return np.clip(x.detach().cpu().permute(1, 2, 0).numpy() * 0.5 + 0.5, 0, 1)


def overlay(rgb: np.ndarray, cam: np.ndarray, image_weight: float = 0.5) -> np.ndarray:
    """Jet heatmap blended with the image, like pytorch-grad-cam's show_cam_on_image. Returns uint8."""
    heat = colormaps["jet"](cam)[..., :3]
    out = (1 - image_weight) * heat + image_weight * rgb
    return (255 * out / out.max()).astype(np.uint8)


def side_share(cam: np.ndarray) -> float:
    """Share of the heat on the image-right half (0.5 = no preference)."""
    w = cam.shape[-1]
    total = cam.sum()
    return float(cam[..., w // 2 :].sum() / total) if total > 0 else 0.5


def border_share(cam: np.ndarray, margin: float = 0.1) -> float:
    """Share of the heat in the outer `margin` frame (corners, edges, burned-in text live here).

    The frame is 36% of the area at margin 0.1, so values well above 0.36 mean the map prefers the
    border. NaN for an empty map (no positive evidence at all).
    """
    h, w = cam.shape[-2:]
    mh, mw = int(round(h * margin)), int(round(w * margin))
    inner = cam[..., mh : h - mh, mw : w - mw].sum()
    total = cam.sum()
    return float(1 - inner / total) if total > 0 else float("nan")


def center_share(cam: np.ndarray) -> float:
    """Share of the heat in the central vertical third, where the heart and mediastinum sit.

    1/3 means no preference. NaN for an empty map.
    """
    w = cam.shape[-1]
    total = cam.sum()
    return float(cam[..., w // 3 : w - w // 3].sum() / total) if total > 0 else float("nan")


def select_cases(y_true, prob, threshold: float = 0.5, k: int = 3) -> dict[str, list[int]]:
    """Test indices of the k most confident cases of each kind: TP, FN (worst misses), FP, TN."""
    y_true, prob = np.asarray(y_true), np.asarray(prob, dtype=float)
    pred = prob >= threshold
    order = np.argsort(-prob, kind="stable")  # most pneumonia-like first

    def pick(mask, from_top: bool):
        idx = [int(i) for i in order if mask[i]]
        return idx[:k] if from_top else idx[::-1][:k]

    return {
        "TP": pick((y_true == 1) & pred, True),
        "FN": pick((y_true == 1) & ~pred, False),
        "FP": pick((y_true == 0) & pred, True),
        "TN": pick((y_true == 0) & ~pred, False),
    }
