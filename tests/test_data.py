import numpy as np
import pytest
import torch
from PIL import Image

from pxs.data import (
    LayoutError,
    NpzSplit,
    build_transforms,
    check_layout,
    make_loaders,
    to_source_resolution,
)


def test_layout_and_counts(tiny_npz):
    counts = check_layout(tiny_npz)
    assert [counts[s]["n"] for s in ("train", "val", "test")] == [48, 24, 24]
    assert all(c["normal"] + c["pneumonia"] == c["n"] for c in counts.values())


@pytest.mark.parametrize(
    "broken, message",
    [
        (lambda a: a.pop("val_labels"), "missing array 'val_labels'"),
        (lambda a: a.update(test_labels=a["test_labels"] + 1), "values other than 0/1"),
        (lambda a: a.update(train_images=a["train_images"].astype(np.float32)), "uint8"),
        (lambda a: a.update(test_labels=a["test_labels"][:-1]), "labels"),
    ],
)
def test_layout_errors(tiny_npz, tmp_path, broken, message):
    with np.load(tiny_npz) as z:
        arrays = dict(z)
    broken(arrays)
    bad = tmp_path / "bad.npz"
    np.savez(bad, **arrays)
    with pytest.raises(LayoutError, match=message):
        check_layout(bad)


def test_eval_transform_matches_notebook_preprocessing():
    img = Image.fromarray(np.arange(28 * 28, dtype=np.uint8).reshape(28, 28) % 255)
    x = build_transforms(224)(img)
    assert x.shape == (3, 224, 224)
    assert torch.equal(x[0], x[1]) and torch.equal(x[1], x[2])
    assert x.min() >= -1 and x.max() <= 1
    assert torch.equal(x, build_transforms(224)(img))  # no randomness without augment


def test_dataset_and_loaders(tiny_npz):
    ds = NpzSplit(tiny_npz, "test", build_transforms(32))
    x, y = ds[0]
    assert x.shape == (3, 32, 32) and isinstance(y, int)
    loaders = make_loaders(tiny_npz, batch_size=8, img_size=32, seed=0)
    xb, yb = next(iter(loaders["train"]))
    assert xb.shape == (8, 3, 32, 32) and yb.shape == (8,) and yb.dtype == torch.int64
    # same seed -> same shuffle order
    again = next(
        iter(make_loaders(tiny_npz, batch_size=8, img_size=32, seed=0, augment=False)["train"])
    )
    assert torch.equal(yb, again[1])


def test_to_source_resolution_center_crops():
    wide = Image.new("L", (300, 100), 0)
    wide.paste(255, (100, 0, 200, 100))  # bright centre square, dark sides
    small = to_source_resolution(wide)
    assert small.size == (28, 28) and small.mode == "L"
    assert np.asarray(small).mean() > 240
