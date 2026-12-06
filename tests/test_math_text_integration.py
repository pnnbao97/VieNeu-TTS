"""Math must be verbalized before normalization, chunking and any synthesis."""
import numpy as np
import pytest

from vieneu import v3turbo
from vieneu_utils.math_text import MathTextError


def _sdk(monkeypatch, seen):
    class Engine:
        def infer(self, phonemes, **kwargs):
            seen.append(phonemes)
            return np.zeros(480, np.float32)

    sdk = object.__new__(v3turbo.V3TurboVieNeuTTS)
    sdk.engine, sdk.sample_rate, sdk.max_batch_size = Engine(), 48000, 1
    monkeypatch.setattr(sdk, "_resolve_ref", lambda *args: (None, None))
    monkeypatch.setattr(sdk, "_get_batch_engine", lambda: None)
    monkeypatch.setattr(sdk, "_get_stream_scheduler", lambda: None)
    return sdk


def _call(sdk, method, text, **kwargs):
    function = getattr(sdk, method)
    if method == "infer_batch":
        return function([text], apply_watermark=False, **kwargs)
    result = function(text, apply_watermark=False, **kwargs)
    return list(result) if method == "infer_stream" else result


@pytest.mark.parametrize("method", ["infer", "infer_stream", "infer_batch"])
def test_all_entry_points_match_the_intended_spoken_text(monkeypatch, method):
    seen = []
    sdk = _sdk(monkeypatch, seen)
    _call(sdk, method, "Trong bài này, ta có $x^2$.", math_mode=True)
    formula_phones = seen.copy()
    seen.clear()
    _call(sdk, method, "Trong bài này, ta có ích bình phương.")
    assert formula_phones == seen


def test_batch_keeps_order_and_empty_items(monkeypatch):
    seen = []
    sdk = _sdk(monkeypatch, seen)
    result = sdk.infer_batch(["Ta có $x^2$.", "", "Ta có $A∩B$."],
                             math_mode=True, apply_watermark=False)
    phones = seen.copy()
    seen.clear()
    sdk.infer_batch(["Ta có ích bình phương.", "", "Ta có a giao bê."], apply_watermark=False)
    assert phones == seen
    assert len(result) == 3
    assert len(result[1]) == 0


@pytest.mark.parametrize("method", ["infer", "infer_stream", "infer_batch"])
def test_default_path_does_not_invoke_math_processing(monkeypatch, method):
    seen = []
    sdk = _sdk(monkeypatch, seen)

    def unexpected(text):
        raise AssertionError("Default inference must not parse math")

    monkeypatch.setattr(v3turbo, "normalize_math_text", unexpected)
    _call(sdk, method, "Chào bạn, đây là văn bản bình thường.")
    assert seen


@pytest.mark.parametrize("method", ["infer", "infer_stream", "infer_batch"])
def test_invalid_math_fails_before_voice_resolution_or_generation(monkeypatch, method):
    seen = []
    sdk = _sdk(monkeypatch, seen)
    monkeypatch.setattr(sdk, "_resolve_ref", lambda *args: seen.append("voice resolution"))
    with pytest.raises(MathTextError):
        _call(sdk, method, r"Ta có $\unsupported{x}$.", math_mode=True)
    assert seen == []


def test_later_batch_error_prevents_all_synthesis(monkeypatch):
    seen = []
    sdk = _sdk(monkeypatch, seen)
    with pytest.raises(MathTextError):
        sdk.infer_batch(["Ta có $x^2$.", "Ta có $x+$."], math_mode=True)
    assert seen == []


def test_math_expansion_and_emotion_cues_match_manual_text_when_chunked(monkeypatch):
    seen = []
    sdk = _sdk(monkeypatch, seen)
    formula = "[cười] Trong bài này ta có $x^2$. " * 8
    _call(sdk, "infer", formula, math_mode=True, max_chars=64)
    math_phones = seen.copy()
    seen.clear()
    spoken = "[cười] Trong bài này ta có ích bình phương. " * 8
    _call(sdk, "infer", spoken, max_chars=64)
    assert math_phones == seen
    assert len(seen) > 1
    assert any("<|emotion_1|>" in p for p in seen)
