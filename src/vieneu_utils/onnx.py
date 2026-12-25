"""ONNX Runtime execution-provider selection (issue #167).

Pure helper: callers pass ``onnxruntime.get_available_providers()`` so the
policy is unit-testable without installing a specific ORT distribution.
"""
import logging
from typing import List, Optional, Sequence

logger = logging.getLogger("Vieneu.ONNX")

_PREFERENCES = {
    "cuda": ["CUDAExecutionProvider"],
    "gpu": ["CUDAExecutionProvider"],
    "tensorrt": ["TensorrtExecutionProvider", "CUDAExecutionProvider"],
    "trt": ["TensorrtExecutionProvider", "CUDAExecutionProvider"],
    "rocm": ["ROCMExecutionProvider", "MIGraphXExecutionProvider"],
    "migraphx": ["MIGraphXExecutionProvider", "ROCMExecutionProvider"],
    "amd": ["MIGraphXExecutionProvider", "ROCMExecutionProvider"],
    "xpu": ["OpenVINOExecutionProvider"],
    "openvino": ["OpenVINOExecutionProvider"],
    "mps": ["CoreMLExecutionProvider"],
    "coreml": ["CoreMLExecutionProvider"],
    "dml": ["DmlExecutionProvider"],
    "directml": ["DmlExecutionProvider"],
    "cpu": ["CPUExecutionProvider"],
    "auto": ["CPUExecutionProvider"],
}


def select_onnx_providers(
    available_providers: Sequence[str],
    device: str = "cpu",
    requested_providers: Optional[Sequence[str]] = None,
) -> List[str]:
    """Resolve the provider chain for an ONNX session.

    An explicit ``requested_providers`` list is used verbatim (order kept)
    and intentionally gets NO automatic CPU fallback: a provider that is
    not installed fails early with a clear error instead of silently
    degrading. Without an override, providers are picked from ``device``
    among those actually installed, keeping CPU as fallback when present.
    Note: ``device="mps"``/``"coreml"`` now map to CoreML when installed
    (previously CPU-only), and ``device="dml"``/``"directml"`` map to
    DirectML, so an op unsupported by CoreML/DirectML can hard-fail; pass
    ``onnx_providers=["CPUExecutionProvider"]`` to the public engine API
    to opt out.
    """
    available = list(available_providers)
    available_set = set(available)

    if requested_providers is not None:
        if isinstance(requested_providers, (str, bytes)):
            raise TypeError(
                "onnx_providers must be a sequence of provider names, not a string"
            )
        requested = list(requested_providers)
        if not requested:
            raise ValueError("onnx_providers must contain at least one provider")
        missing = [p for p in requested if p not in available_set]
        if missing:
            raise ValueError(
                "Requested ONNX Runtime provider(s) are unavailable: "
                f"{', '.join(map(str, missing))}. "
                f"Available providers: {', '.join(map(str, available))}"
            )
        return requested

    device_name = str(device or "cpu").strip().lower().split(":", 1)[0].strip()
    if device_name not in _PREFERENCES:
        if not available:
            raise RuntimeError("ONNX Runtime reported no available execution providers")
        fallback = (
            "CPUExecutionProvider"
            if "CPUExecutionProvider" in available_set
            else available[0]
        )
        logger.warning(
            "No preferred ONNX Runtime provider for device '%s'; falling back to %s",
            device, fallback,
        )
        return [fallback]
    selected = [p for p in _PREFERENCES[device_name] if p in available_set]
    if "CPUExecutionProvider" in available_set and "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    if selected:
        return selected
    if available:
        logger.warning(
            "No preferred ONNX Runtime provider for device '%s'; falling back to %s",
            device, available[0],
        )
        return [available[0]]
    raise RuntimeError("ONNX Runtime reported no available execution providers")
