import pytest
import torch


@pytest.fixture
def torch_cpu():
    return torch.device("cpu")


@pytest.fixture
def fixed_seed():
    torch.manual_seed(0)
    yield
    torch.manual_seed(torch.seed())
