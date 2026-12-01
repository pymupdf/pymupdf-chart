import types

import pytest

from pymupdf_chart import _recognizer


def _fake_torch(cuda=False, mps=False, has_mps_backend=True):
    def device(name):
        kind, _, index = name.partition(":")
        if kind not in ("cuda", "mps", "cpu") or (index and not index.isdigit()):
            raise RuntimeError(f"bad device {name}")
        return types.SimpleNamespace(type=kind)

    backends = types.SimpleNamespace()
    if has_mps_backend:
        backends.mps = types.SimpleNamespace(is_available=lambda: mps)
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda),
        backends=backends, device=device)


def test_default_device_prefers_cuda_then_mps():
    assert _recognizer._resolve_device(_fake_torch(cuda=True, mps=True), None) == "cuda"
    assert _recognizer._resolve_device(_fake_torch(mps=True), None) == "mps"


def test_no_gpu_is_an_error():
    for torch in (_fake_torch(), _fake_torch(has_mps_backend=False)):
        with pytest.raises(RuntimeError, match="CUDA GPU or an Apple GPU"):
            _recognizer._resolve_device(torch, None)


def test_explicit_devices():
    assert _recognizer._resolve_device(_fake_torch(cuda=True), "cuda:1") == "cuda:1"
    assert _recognizer._resolve_device(_fake_torch(mps=True), "mps") == "mps"
    with pytest.raises(RuntimeError, match="no usable Apple GPU"):
        _recognizer._resolve_device(_fake_torch(cuda=True), "mps")
    with pytest.raises(RuntimeError, match="CUDA GPU"):
        _recognizer._resolve_device(_fake_torch(mps=True), "cuda")
    for name in ("cpu", "mps:0", "gpu"):
        with pytest.raises(ValueError):
            _recognizer._resolve_device(_fake_torch(cuda=True, mps=True), name)
    with pytest.raises(ValueError, match="invalid CUDA device"):
        _recognizer._resolve_device(_fake_torch(cuda=True), "cuda:x")
