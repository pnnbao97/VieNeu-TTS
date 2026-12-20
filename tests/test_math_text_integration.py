"""Math must be verbalized before normalization, chunking and any synthesis."""
from unittest.mock import Mock

import numpy as np
import pytest
import sea_g2p

from vieneu import v3turbo
from vieneu_utils.phonemize_text import prepare_math_text


class ReaderError(ValueError):
    """Error raised by the test double for older sea-g2p releases."""


MathTextError = getattr(sea_g2p, "MathTextError", ReaderError)


@pytest.fixture
def reader(monkeypatch):
    """Use the Rust reader when available, otherwise test the SDK boundary."""
    normalize = getattr(sea_g2p, "normalize_math_text", None)
    call = Mock(wraps=normalize)
    monkeypatch.setattr(sea_g2p, "normalize_math_text", call, raising=False)

    def expect(*responses):
        if normalize is None:
            call.side_effect = responses
        return call

    return expect


def test_math_mode_requires_a_compatible_reader(monkeypatch):
    monkeypatch.delattr(sea_g2p, "normalize_math_text", raising=False)
    with pytest.raises(ImportError, match="normalize_math_text"):
        prepare_math_text("$12x$")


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
def test_all_entry_points_match_the_intended_spoken_text(monkeypatch, method, reader):
    normalize = reader("Trong bài này, ta có ích bình phương.")
    seen = []
    sdk = _sdk(monkeypatch, seen)
    _call(sdk, method, "Trong bài này, ta có $x^2$.", math_mode=True)
    normalize.assert_called_once_with("Trong bài này, ta có $x^2$.")
    formula_phones = seen.copy()
    seen.clear()
    _call(sdk, method, "Trong bài này, ta có ích bình phương.")
    assert formula_phones == seen


def test_batch_keeps_order_and_empty_items(monkeypatch, reader):
    reader("Ta có ích bình phương.", "", "Ta có a giao bê.")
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

    monkeypatch.setattr(v3turbo, "prepare_math_text", unexpected)
    _call(sdk, method, "Chào bạn, đây là văn bản bình thường.")
    assert seen


@pytest.mark.parametrize("method", ["infer", "infer_stream", "infer_batch"])
def test_invalid_math_fails_before_voice_resolution_or_generation(monkeypatch, method, reader):
    reader(ReaderError("invalid formula"))
    seen = []
    sdk = _sdk(monkeypatch, seen)
    monkeypatch.setattr(sdk, "_resolve_ref", lambda *args: seen.append("voice resolution"))
    with pytest.raises(MathTextError):
        _call(sdk, method, r"Ta có $\unsupported{x}$.", math_mode=True)
    assert seen == []


def test_later_batch_error_prevents_all_synthesis(monkeypatch, reader):
    reader("ích", ReaderError("invalid formula"))
    seen = []
    sdk = _sdk(monkeypatch, seen)
    with pytest.raises(MathTextError):
        sdk.infer_batch(["Ta có $x^2$.", "Ta có $x+$."], math_mode=True)
    assert seen == []


def test_math_expansion_and_emotion_cues_match_manual_text_when_chunked(monkeypatch, reader):
    reader("[cười] Trong bài này ta có ích bình phương. " * 8)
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


@pytest.mark.parametrize("method", ["infer", "infer_stream", "infer_batch"])
def test_nano_matches_manual_text_and_preserves_emotions(monkeypatch, method, reader):
    normalize = reader("[cười] Trong bài này ta có mười hai ích và a bê.")
    from vieneu import v3nano

    seen = []

    class Engine:
        def infer(self, phonemes, *args, **kwargs):
            seen.append(phonemes)
            return np.zeros(480, np.float32)

    sdk = object.__new__(v3nano.V3NanoVieNeuTTS)
    sdk.engine, sdk.sample_rate = Engine(), 24000
    sdk.default_steps, sdk.default_cfg = 1, 0.0
    monkeypatch.setattr(sdk, "_resolve_voice", lambda *args: (None, None))
    _call(sdk, method, "[cười] Trong bài này ta có $12x$ và $ab$.", math_mode=True)
    normalize.assert_called_once_with("[cười] Trong bài này ta có $12x$ và $ab$.")
    phones = seen.copy()
    seen.clear()
    _call(sdk, method, "[cười] Trong bài này ta có mười hai ích và a bê.")
    assert phones == seen
    assert any("<|emotion_1|>" in ph for ph in phones)


@pytest.mark.parametrize("method", ["infer", "infer_stream", "infer_batch"])
def test_nano_rejects_invalid_math_before_voice_or_audio(monkeypatch, method, reader):
    reader(ReaderError("invalid formula"))
    from vieneu import v3nano

    seen = []
    sdk = object.__new__(v3nano.V3NanoVieNeuTTS)
    monkeypatch.setattr(sdk, "_resolve_voice", lambda *a: seen.append("voice"))
    monkeypatch.setattr(sdk, "encode_reference", lambda *a, **k: seen.append("reference"))
    with pytest.raises(MathTextError):
        _call(sdk, method, "$x+$", math_mode=True)
    assert seen == []


def test_nano_later_batch_error_prevents_reference_encoding(monkeypatch, reader):
    reader("ích", ReaderError("invalid formula"))
    from vieneu import v3nano

    sdk = object.__new__(v3nano.V3NanoVieNeuTTS)
    def unexpected(*args, **kwargs):
        raise AssertionError("Reference encoding ran before batch validation")
    monkeypatch.setattr(sdk, "encode_reference", unexpected)
    with pytest.raises(MathTextError):
        sdk.infer_batch(["$x$", "$x+$"], ref_audio="unused.wav", math_mode=True)


@pytest.mark.parametrize("module_name,class_name", [
    ("standard", "VieNeuTTS"), ("fast", "FastVieNeuTTS"),
    ("turbo", "TurboVieNeuTTS"), ("turbo", "TurboGPUVieNeuTTS"),
    ("remote", "RemoteVieNeuTTS"), ("core_xpu", "XPUVieNeuTTS"),
])
@pytest.mark.parametrize("method", ["infer", "infer_stream", "infer_batch"])
def test_other_backends_validate_before_loading_or_generation(module_name, class_name, method, reader):
    reader(ReaderError("invalid formula"))
    import importlib

    cls = getattr(importlib.import_module(f"vieneu.{module_name}"), class_name)
    sdk = object.__new__(cls)
    if module_name in {"standard", "core_xpu"}:
        sdk.backbone = sdk.codec = None
    # No engine, voice, network client or tokenizer exists on this instance.
    # Reaching one would fail instead of returning the expected reader error.
    with pytest.raises(MathTextError):
        _call(sdk, method, "$x+$", math_mode=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["infer_async", "infer_batch_async"])
async def test_remote_async_validates_before_network_request(method, reader):
    if method == "infer_batch_async":
        reader("ích", ReaderError("invalid formula"))
    else:
        reader(ReaderError("invalid formula"))
    from vieneu.remote import RemoteVieNeuTTS

    sdk = object.__new__(RemoteVieNeuTTS)
    with pytest.raises(MathTextError):
        await getattr(sdk, method)(["$x$", "$x+$"] if "batch" in method else "$x+$", math_mode=True)


@pytest.mark.parametrize("method", ["infer", "infer_batch"])
def test_guard_receives_spoken_math_and_text_overrides(monkeypatch, method, reader):
    reader("BTC bằng hai ích.")
    sdk = _sdk(monkeypatch, [])
    chunks = []

    def guard(audio, sample_rate, text):
        chunks.append(text)
        return audio

    _call(sdk, method, "BTC bằng $2x$.", math_mode=True,
          text_overrides={"BTC": "bitcoin"}, content_guard=guard)
    assert chunks == ["bitcoin bằng hai ích."]
