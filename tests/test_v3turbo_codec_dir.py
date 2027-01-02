"""`codec_dir` reaches the ONNX engine and is ignored on the PyTorch backend."""
import sys
import types

import pytest


class _FakeEngine:
    babble_retries = 0

    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _bare_tts(monkeypatch, backend):
    from vieneu.v3turbo import V3TurboVieNeuTTS

    seen = {}

    class FakeOnnx(_FakeEngine):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            seen["onnx"] = kwargs

    class FakeTorch(_FakeEngine):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            seen["pytorch"] = kwargs

    onnx_mod = types.ModuleType("vieneu._v3_turbo_engine.onnx_runtime_lite")
    onnx_mod.OnnxV3LiteEngine = FakeOnnx
    monkeypatch.setitem(sys.modules, "vieneu._v3_turbo_engine.onnx_runtime_lite", onnx_mod)
    pkg = sys.modules.get("vieneu._v3_turbo_engine")
    if pkg is not None:
        monkeypatch.setattr(pkg, "onnx_runtime_lite", onnx_mod, raising=False)
        monkeypatch.setattr(pkg, "VieNeuTTSv3Turbo", FakeTorch, raising=False)
    else:
        pkg = types.ModuleType("vieneu._v3_turbo_engine")
        pkg.VieNeuTTSv3Turbo = FakeTorch
        monkeypatch.setitem(sys.modules, "vieneu._v3_turbo_engine", pkg)
    monkeypatch.setattr(V3TurboVieNeuTTS, "_load_v3_voices", lambda self: None)
    monkeypatch.setattr(V3TurboVieNeuTTS, "_load_repo_voices", lambda self, repo: None)
    return V3TurboVieNeuTTS, seen


def test_codec_dir_is_forwarded_to_onnx_engine(monkeypatch):
    cls, seen = _bare_tts(monkeypatch, "onnx")
    tts = cls(backend="onnx", codec_dir="/models/moss-onnx")
    assert tts.backend == "onnx"
    assert seen["onnx"]["codec_dir"] == "/models/moss-onnx"


def test_codec_dir_defaults_to_none_on_onnx(monkeypatch):
    cls, seen = _bare_tts(monkeypatch, "onnx")
    cls(backend="onnx")
    assert seen["onnx"]["codec_dir"] is None


def test_codec_dir_is_ignored_on_pytorch_backend(monkeypatch):
    cls, seen = _bare_tts(monkeypatch, "pytorch")
    tts = cls(backend="pytorch", device="cpu", codec_dir="/models/moss-onnx")
    assert tts.backend == "pytorch"
    assert "codec_dir" not in seen["pytorch"]
