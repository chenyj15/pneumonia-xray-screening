import pytest
import torch

from pxs.model import build_densenet121
from pxs.sample import write_sample

TINY = {"train": 48, "val": 24, "test": 24}


@pytest.fixture(scope="session")
def tiny_npz(tmp_path_factory):
    return write_sample(tmp_path_factory.mktemp("sample"), seed=1, sizes=TINY)


@pytest.fixture(scope="session")
def model():
    torch.manual_seed(0)
    return build_densenet121(pretrained=False).eval()
