import numpy as np
import torch
from PIL import Image

from pxs import gradcam as G
from pxs.data import build_transforms, to_source_resolution
from pxs.inference import explain_image
from pxs.model import load_checkpoint
from pxs.profiling import size_profile


def test_parameter_count_matches_notebook(model):
    prof = size_profile(model)
    assert prof["parameters"] == 6_955_906
    assert round(prof["fp32_mb"], 1) == 27.8
    assert model.classifier.out_features == 2


def test_replayed_forward_equals_model(model):
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        _, logits = G.forward_with_features(model, x)
        assert torch.allclose(logits, model(x), atol=1e-6)


def test_gradcam_shape_range_and_definition(model):
    torch.manual_seed(0)
    x = torch.randn(2, 3, 96, 96)
    cams, probs = G.gradcam(model, x, target_class=1)
    assert cams.shape == (2, 96, 96) and probs.shape == (2,)
    assert cams.min() >= 0 and cams.max() <= 1
    # same map from first principles, on the 3 x 3 feature grid
    feats, logits = G.forward_with_features(model, x[:1])
    (g,) = torch.autograd.grad(logits[0, 1], feats)
    raw = torch.relu((g.mean((2, 3), keepdim=True) * feats).sum(1))[0].detach()
    assert raw.max() > raw.min()
    raw = (raw - raw.min()) / (raw.max() - raw.min() + 1e-7)
    small = torch.nn.functional.interpolate(
        torch.from_numpy(cams[:1, None]), size=raw.shape, mode="area"
    )
    assert np.corrcoef(small.flatten(), raw.flatten())[0, 1] > 0.9


def test_checkpoint_roundtrip_with_dataparallel_prefix(model, tmp_path):
    path = tmp_path / "m.pth"
    torch.save({f"module.{k}": v for k, v in model.state_dict().items()}, path)
    loaded = load_checkpoint(path)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(loaded(x), model(x), atol=1e-6)


def test_shares():
    cam = np.zeros((10, 10))
    cam[:, 6:] = 1
    assert G.side_share(cam) == 1.0
    assert G.border_share(np.ones((10, 10))) == 0.36
    frame = np.ones((10, 10))
    frame[1:9, 1:9] = 0
    assert G.border_share(frame) == 1.0
    assert np.isnan(G.border_share(np.zeros((10, 10))))
    middle = np.zeros((9, 9))
    middle[:, 3:6] = 1
    assert G.center_share(middle) == 1.0 and abs(G.center_share(np.ones((9, 9))) - 1 / 3) < 1e-9


def test_select_cases_picks_most_confident():
    y = np.array([1, 1, 1, 0, 0, 0, 1])
    p = np.array([0.9, 0.99, 0.2, 0.1, 0.8, 0.95, 0.05])
    c = G.select_cases(y, p, k=2)
    assert c == {"TP": [1, 0], "FN": [6, 2], "FP": [5, 4], "TN": [3]}


def test_explain_image_reduces_upload_to_28px(model):
    upload = Image.fromarray((np.random.default_rng(0).random((400, 500)) * 255).astype(np.uint8))
    out = explain_image(model, upload, img_size=64)
    assert 0 <= out["prob_pneumonia"] <= 1 and out["label"] in ("normal", "pneumonia")
    assert out["overlay"].shape == (64, 64, 3) and out["overlay"].dtype == np.uint8
    expected = G.denormalize(build_transforms(64)(to_source_resolution(upload)))
    assert np.array_equal(out["model_input"], expected)
