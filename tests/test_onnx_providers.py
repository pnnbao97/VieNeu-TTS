"""Provider-policy tests for issue #167 (pure, no ORT distribution needed)."""
import pytest

from vieneu_utils.onnx import select_onnx_providers


def test_auto_cuda_keeps_cpu_fallback():
    avail = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers(avail, device="cuda") == avail


def test_auto_mps_maps_to_coreml():
    avail = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers(avail, device="mps") == avail


def test_auto_cpu_only_when_accelerator_missing():
    assert select_onnx_providers(["CPUExecutionProvider"], device="cuda") == ["CPUExecutionProvider"]


def test_auto_unknown_device_falls_back_to_first_available():
    assert select_onnx_providers(["OpenVINOExecutionProvider"], device="unknown") == ["OpenVINOExecutionProvider"]


def test_explicit_list_verbatim_no_cpu_fallback():
    avail = ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers(avail, requested_providers=["DmlExecutionProvider"]) == ["DmlExecutionProvider"]


def test_explicit_unavailable_fails_early():
    with pytest.raises(ValueError, match="CoreMLExecutionProvider"):
        select_onnx_providers(["CPUExecutionProvider"], requested_providers=["CoreMLExecutionProvider"])


def test_explicit_empty_rejected():
    with pytest.raises(ValueError):
        select_onnx_providers(["CPUExecutionProvider"], requested_providers=[])


def test_no_providers_raises():
    with pytest.raises(RuntimeError):
        select_onnx_providers([], device="cpu")
