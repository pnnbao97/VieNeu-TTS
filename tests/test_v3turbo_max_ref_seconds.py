"""Optional `max_ref_seconds` for v3 Turbo reference enrollment."""
from collections import OrderedDict

import numpy as np
import pytest
import soundfile as sf


class _RecordingEngine:
    """Stands in for the ONNX / PyTorch engine: records the enrollment limit."""

    def __init__(self):
        self.calls = []

    def prepare_reference(self, ref_audio, *, denoise=True, use_ref_codes=True, max_seconds=8.0):
        self.calls.append(max_seconds)
        tag = np.float32(max_seconds)
        codes = np.zeros(2, dtype=np.int64) if use_ref_codes else None
        return np.full(4, tag, dtype=np.float32), codes


def _tts():
    from vieneu.v3turbo import V3TurboVieNeuTTS
    tts = V3TurboVieNeuTTS.__new__(V3TurboVieNeuTTS)
    tts.engine = _RecordingEngine()
    tts.backend = "onnx"
    tts._ref_cache = OrderedDict()
    tts._preset_voices = {}
    tts._voice_aliases = {}
    tts._default_voice = None
    return tts


@pytest.fixture
def ref(tmp_path):
    path = tmp_path / "ref.wav"
    sr = 16000
    t = np.arange(sr * 12) / sr
    sf.write(path, (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)
    return str(path)


def test_default_keeps_engine_8s_limit(ref):
    tts = _tts()
    tts.encode_reference(ref)
    tts._resolve_ref(None, ref, True, True)
    assert tts.engine.calls == [8.0]   # same clip + same default limit: cache hit


def test_custom_limit_reaches_engine(ref):
    tts = _tts()
    tts.encode_reference(ref, max_ref_seconds=12.0)
    tts._resolve_ref(None, ref, True, True, 5)
    assert tts.engine.calls == [12.0, 5.0]


def test_cache_separates_limits_and_reuses_same_limit(ref):
    tts = _tts()
    a, _ = tts.encode_reference(ref)
    b, _ = tts.encode_reference(ref, max_ref_seconds=12.0)
    a2, _ = tts.encode_reference(ref)
    b2, _ = tts.encode_reference(ref, max_ref_seconds=12)
    assert tts.engine.calls == [8.0, 12.0]          # 2nd call per limit is a cache hit
    assert a[0] == 8.0 and a2[0] == 8.0
    assert b[0] == 12.0 and b2[0] == 12.0
    assert len(tts._ref_cache) == 2


@pytest.mark.parametrize("bad", [0, 0.0, -1, -0.5, float("nan"), float("inf"), None, "abc"])
def test_invalid_limit_raises_value_error(ref, bad):
    tts = _tts()
    with pytest.raises(ValueError):
        tts.encode_reference(ref, max_ref_seconds=bad)
    with pytest.raises(ValueError):
        tts._resolve_ref(None, ref, True, True, bad)
    assert tts.engine.calls == []


def test_public_methods_accept_max_ref_seconds():
    import inspect
    from vieneu.v3turbo import V3TurboVieNeuTTS
    for name in ("infer", "infer_stream", "infer_batch", "encode_reference"):
        p = inspect.signature(getattr(V3TurboVieNeuTTS, name)).parameters["max_ref_seconds"]
        assert p.default == 8.0
        assert p.kind is inspect.Parameter.KEYWORD_ONLY
