"""The optional guard runs on complete chunks before joins and watermarks."""
import numpy as np
import pytest

from vieneu import v3turbo
from vieneu._v3_turbo_engine.capture_lock import CAPTURE_LOCK
from vieneu_utils.content_guard import WhisperTailGuard


def _sdk(monkeypatch):
    sdk = object.__new__(v3turbo.V3TurboVieNeuTTS)
    sdk.sample_rate, sdk.max_batch_size = 1000, 8
    sdk._resolve_ref = lambda *args: (None, None)
    sdk._infer_chunks = lambda chunks, *args: [np.full(3, i + 1, np.float32) for i in range(len(chunks))]
    sdk._apply_watermark = lambda audio: audio + 10
    monkeypatch.setattr(v3turbo, "normalize_to_chunks_v3_with_gaps",
                        lambda text, **kw: (text.split("|") if text else [], []))
    monkeypatch.setattr(v3turbo, "gaps_to_silence", lambda gaps: [])
    monkeypatch.setattr(v3turbo, "join_audio_chunks", lambda waves, *a, **kw: np.concatenate(waves))
    return sdk


def test_infer_guards_each_chunk_before_watermark(monkeypatch):
    sdk = _sdk(monkeypatch)
    seen = []

    def guard(audio, rate, text):
        seen.append((text, rate, float(audio[0])))
        return audio[:1]

    out = sdk.infer("first|second", content_guard=guard)
    assert seen == [("first", 1000, 1.0), ("second", 1000, 2.0)]
    np.testing.assert_array_equal(out, [11, 12])


def test_batch_preserves_text_order_and_empty_items(monkeypatch):
    sdk = _sdk(monkeypatch)
    seen = []

    def guard(audio, rate, text):
        seen.append(text)
        return audio[:1]

    out = sdk.infer_batch(["first|second", "", "third"], content_guard=guard)
    assert seen == ["first", "second", "third"]
    np.testing.assert_array_equal(out[0], [11, 12])
    assert len(out[1]) == 0
    np.testing.assert_array_equal(out[2], [13])


def test_default_path_leaves_samples_intact(monkeypatch):
    out = _sdk(monkeypatch).infer("first|second", apply_watermark=False)
    np.testing.assert_array_equal(out, [1, 1, 1, 2, 2, 2])


def test_stream_rejects_guard_before_generating_any_audio():
    sdk = object.__new__(v3turbo.V3TurboVieNeuTTS)
    stream = sdk.infer_stream("hello", content_guard=lambda *args: None)
    with pytest.raises(ValueError, match="already emitted"):
        next(stream)


def test_whisper_guard_coordinates_with_cuda_capture_lock():
    audio = np.zeros(2000, np.float32)
    audio[:900] = audio[1200:1800] = 0.4

    def transcribe(wave, rate):
        assert CAPTURE_LOCK.held() == "shared"
        return {"chunks": [{"text": "Hello world", "timestamp": (0, 0.9)},
                           {"text": "Sure", "timestamp": (1.2, 1.8)}]}

    guard = WhisperTailGuard(transcribe)
    assert len(guard(audio, 1000, "Hello world")) < len(audio)
    with CAPTURE_LOCK.shared():
        with pytest.raises(RuntimeError, match="WhisperTailGuard"):
            guard(audio, 1000, "Hello world")


def test_guard_ignores_markup_only_input_without_transcription():
    guard = WhisperTailGuard(lambda *_: pytest.fail("unexpected transcription"))
    audio = np.zeros(1000, np.float32)
    assert guard(audio, 1000, "<|emotion_2|>") is audio


@pytest.mark.parametrize("batch", [False, True])
def test_guard_receives_overridden_text(monkeypatch, batch):
    normalize = v3turbo.normalize_to_chunks_v3_with_gaps
    sdk = _sdk(monkeypatch)
    monkeypatch.setattr(v3turbo, "normalize_to_chunks_v3_with_gaps", normalize)
    seen = []

    def guard(audio, rate, text):
        seen.append(text)
        return audio

    kwargs = dict(content_guard=guard, text_overrides={"BTC": "bitcoin"})
    if batch:
        sdk.infer_batch(["BTC is here."], **kwargs)
    else:
        sdk.infer("BTC is here.", **kwargs)
    assert seen == ["bitcoin is here."]
