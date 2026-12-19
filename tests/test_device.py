import pytest
import torch

from vxlm.device import resolve_device


def test_auto_device_falls_back_to_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")


def test_explicit_cuda_requires_cuda_availability(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested but is not available"):
        resolve_device("cuda")


def test_explicit_cpu_is_preserved():
    assert resolve_device("cpu") == torch.device("cpu")
