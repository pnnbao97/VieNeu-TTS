"""``text_overrides``: choose how a token is read before normalization (issues #194, #199).

Passed to sea-g2p's ``overrides`` (sea-g2p >= 0.12) at the FIRST normalization, the
one done while chunking; later stages only see the normalized words.
"""
import numpy as np
import pytest

from vieneu_utils import phonemize_text as pt
from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps

OV = {"BTC": "bitcoin", "đ/c": "đồng chí", "bps": "điểm cơ bản"}


def _chunks(text, **kw):
    return normalize_to_chunks_v3_with_gaps(text, **kw)[0]


@pytest.mark.parametrize("text", [
    "BTC tăng mạnh.", "đ/c Nguyễn Văn A phát biểu.", "[cười] chào bạn", "Thế à?\nĐoạn hai.",
])
def test_no_or_empty_overrides_output_unchanged(text):
    default = normalize_to_chunks_v3_with_gaps(text)
    assert normalize_to_chunks_v3_with_gaps(text, text_overrides=None) == default
    assert normalize_to_chunks_v3_with_gaps(text, text_overrides={}) == default


def test_overrides_change_the_reading():
    out = " ".join(_chunks("đ/c Nguyễn Văn A: BTC giảm 15 bps.", text_overrides=OV))
    assert "đồng chí" in out and "bitcoin" in out and "điểm cơ bản" in out
    assert "địa chỉ" not in out and "ban tổ chức" not in out


def test_overrides_are_case_sensitive_and_match_whole_tokens():
    out = " ".join(_chunks("BTC, btc và TT-BTC.", text_overrides={"BTC": "bitcoin"}))
    default = " ".join(_chunks("BTC, btc và TT-BTC."))
    assert out.count("bitcoin") == 1
    # only the first token changes; "btc" and "TT-BTC" read as before
    assert out.replace("bitcoin", "", 1) == default.replace("ban tổ chức", "", 1)


def test_overrides_keep_emotion_cues():
    out = " ".join(_chunks("[cười] BTC lại tăng rồi.", text_overrides={"BTC": "bitcoin"}))
    assert out.startswith("<|emotion_1|>") and "bitcoin" in out


def test_chunks_survive_the_phonemize_stage():
    """The phonemizer re-normalizes each chunk without overrides: that must not undo them."""
    chunk = _chunks("BTC tăng 5%.", text_overrides={"BTC": "bitcoin"})[0]
    assert pt._get_normalizer().normalize(chunk) == chunk


def test_normalizer_cache_reuses_and_is_bounded(monkeypatch):
    monkeypatch.setattr(pt, "_OVERRIDE_NORMALIZERS", type(pt._OVERRIDE_NORMALIZERS)())
    a = pt._get_normalizer({"BTC": "bitcoin", "X": "ích"})
    assert pt._get_normalizer({"X": "ích", "BTC": "bitcoin"}) is a  # key order does not matter
    assert pt._get_normalizer(None) is pt._get_normalizer({})       # shared default
    for i in range(pt._MAX_OVERRIDE_NORMALIZERS + 2):
        pt._get_normalizer({f"K{i}": "ca"})
    assert len(pt._OVERRIDE_NORMALIZERS) == pt._MAX_OVERRIDE_NORMALIZERS


@pytest.mark.parametrize("bad, exc", [({"BTC": 1}, TypeError), ({"": "x"}, ValueError), ({1: "x"}, TypeError)])
def test_invalid_overrides_raise(bad, exc):
    with pytest.raises(exc):
        _chunks("BTC tăng.", text_overrides=bad)


# --- engines pass the argument through to the chunker -------------------------------

def _spy(monkeypatch, module):
    seen = []

    def fake(text, max_chars=256, min_chunk_chars=20, text_overrides=None):
        seen.append(text_overrides)
        return ["xin chào."], []

    monkeypatch.setattr(module, "normalize_to_chunks_v3_with_gaps", fake)
    return seen


def test_v3turbo_infer_and_infer_batch_pass_text_overrides(monkeypatch):
    pytest.importorskip("transformers")
    from vieneu import v3turbo

    seen = _spy(monkeypatch, v3turbo)
    tts = v3turbo.V3TurboVieNeuTTS.__new__(v3turbo.V3TurboVieNeuTTS)
    tts.max_batch_size, tts.sample_rate = 1, 48000
    tts._resolve_ref = lambda *a, **k: (np.zeros(4, np.float32), None)
    tts._infer_chunks = lambda chunks, *a, **k: [np.zeros(10, np.float32) for _ in chunks]
    tts.infer("x", apply_watermark=False, text_overrides=OV)
    tts.infer_batch(["x", "y"], apply_watermark=False, text_overrides=OV)
    tts.infer("x", apply_watermark=False)
    assert seen == [OV, OV, OV, None]


def test_v3nano_infer_and_infer_batch_pass_text_overrides(monkeypatch):
    from vieneu import v3nano

    seen = _spy(monkeypatch, v3nano)
    tts = v3nano.V3NanoVieNeuTTS.__new__(v3nano.V3NanoVieNeuTTS)
    tts.sample_rate, tts.default_steps, tts.default_cfg = 24000, 4, 3.0
    tts._resolve_voice = lambda *a, **k: (np.zeros(4, np.float32), None)
    tts._chunk_wavs = lambda chunks, *a, **k: [np.zeros(10, np.float32) for _ in chunks]
    tts.infer("x", apply_watermark=False, text_overrides=OV)
    tts.infer_batch(["x"], apply_watermark=False, text_overrides=OV)
    assert seen == [OV, OV]
