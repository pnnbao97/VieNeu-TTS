"""Optional `fade_in_ms` to suppress onset clicks on v3 Turbo output."""
import numpy as np
import pytest

SR = 48_000


def _fi():
    from vieneu.v3turbo import fade_in
    return fade_in


def test_zero_ms_is_bit_identical_and_same_object():
    w = np.linspace(-0.5, 0.5, 1000, dtype=np.float32)
    out = _fi()(w, SR, 0.0)
    assert out is w
    assert out.tobytes() == w.tobytes()


def test_five_ms_starts_at_zero_and_reaches_one_smoothly():
    w = np.ones(SR // 10, dtype=np.float32)
    out = _fi()(w, SR, 5.0)
    n = int(SR * 0.005)
    assert out[0] == 0.0
    assert out[n - 1] == pytest.approx(1.0)
    assert np.all(np.diff(out[:n]) >= 0)                  # monotone rise
    assert np.all(out[n:] == 1.0)                         # untouched after the fade
    expected = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n))
    np.testing.assert_allclose(out[:n], expected, atol=1e-6)
    assert np.all(w == 1.0)                               # input not modified


def test_short_and_empty_audio_are_safe():
    fade_in = _fi()
    short = np.full(10, 0.7, dtype=np.float32)
    out = fade_in(short, SR, 5.0)
    assert out.shape == short.shape and out[0] == 0.0
    assert np.all(np.diff(out) >= 0)
    empty = np.zeros(0, dtype=np.float32)
    assert fade_in(empty, SR, 5.0) is empty


@pytest.mark.parametrize("bad", [-0.1, -5, float("nan"), float("inf")])
def test_negative_or_non_finite_raises(bad):
    with pytest.raises(ValueError):
        _fi()(np.ones(100, dtype=np.float32), SR, bad)


class _Engine:
    """Fake engine: every chunk decodes to the same constant signal, possibly
    split into streaming pieces."""

    def __init__(self, pieces=1):
        self.pieces = pieces

    def _wav(self):
        return np.full(SR // 5, 0.5, dtype=np.float32)

    def infer(self, **kw):
        return self._wav()

    def infer_stream(self, **kw):
        w = self._wav()
        step = len(w) // self.pieces
        for i in range(self.pieces):
            yield w[i * step:] if i == self.pieces - 1 else w[i * step:(i + 1) * step]

    def prepare_reference(self, *a, **k):
        return np.zeros(4, np.float32), None


def _tts(pieces=1):
    from collections import OrderedDict
    from vieneu.v3turbo import V3TurboVieNeuTTS
    tts = V3TurboVieNeuTTS.__new__(V3TurboVieNeuTTS)
    tts.engine = _Engine(pieces)
    tts.backend = "onnx"
    tts.sample_rate = SR
    tts.max_batch_size = 4
    tts.babble_retries = 0
    tts.watermarker = None
    tts._batch_engine = None
    tts._stream_sched = None
    tts._ref_cache = OrderedDict()
    tts._preset_voices = {"v": {"speaker_emb": np.zeros(4, np.float32), "codes": None}}
    tts._voice_aliases = {}
    tts._default_voice = "v"
    tts._get_batch_engine = lambda: None
    tts._fused_available = lambda: False
    tts._get_stream_scheduler = lambda: None
    return tts


TEXT_2_CHUNKS = "Hôm nay trời đẹp quá. Chúng ta cùng đi dạo một vòng quanh hồ nhé, bạn thấy sao?"


def _n_chunks(text):
    from vieneu_utils.phonemize_text import normalize_to_chunks_v3_with_gaps
    chunks, _ = normalize_to_chunks_v3_with_gaps(text, max_chars=40)
    return len(chunks)


def test_infer_default_unchanged_and_fade_applies_to_each_chunk():
    base = _tts().infer(TEXT_2_CHUNKS, voice="v", max_chars=40, apply_watermark=False)
    same = _tts().infer(TEXT_2_CHUNKS, voice="v", max_chars=40, apply_watermark=False, fade_in_ms=0.0)
    assert same.tobytes() == base.tobytes()
    faded = _tts().infer(TEXT_2_CHUNKS, voice="v", max_chars=40, apply_watermark=False, fade_in_ms=5.0)
    assert faded.shape == base.shape
    assert faded[0] == 0.0
    # later chunks start after a pause of zeros; each chunk start is faded too
    starts = np.flatnonzero((base[:-1] == 0) & (base[1:] != 0)) + 1
    assert len(starts) == _n_chunks(TEXT_2_CHUNKS) - 1 >= 1
    for s in starts:
        assert faded[s] == 0.0
        assert faded[s + int(SR * 0.005) - 1] == pytest.approx(0.5)


def test_infer_batch_fades_each_chunk():
    outs0 = _tts().infer_batch([TEXT_2_CHUNKS, "Xin chào."], voice="v", max_chars=40, apply_watermark=False)
    outs = _tts().infer_batch([TEXT_2_CHUNKS, "Xin chào."], voice="v", max_chars=40,
                              apply_watermark=False, fade_in_ms=5.0)
    for a, b in zip(outs0, outs):
        assert b.shape == a.shape and b[0] == 0.0
    assert outs[1][int(SR * 0.005) - 1] == pytest.approx(0.5)


def test_stream_fades_only_text_chunk_starts():
    pieces = [_tts(pieces=3).infer_stream(TEXT_2_CHUNKS, voice="v", max_chars=40, apply_watermark=False)]
    base = list(pieces[0])
    faded = list(_tts(pieces=3).infer_stream(TEXT_2_CHUNKS, voice="v", max_chars=40,
                                             apply_watermark=False, fade_in_ms=5.0))
    assert len(faded) == len(base)
    zero = list(_tts(pieces=3).infer_stream(TEXT_2_CHUNKS, voice="v", max_chars=40,
                                            apply_watermark=False, fade_in_ms=0.0))
    assert all(z.tobytes() == b.tobytes() for z, b in zip(zero, base))
    # locate text-chunk starts: pieces that follow emitted audio, skipping zero pads
    chunk_starts, seen_audio = [], False
    for i, p in enumerate(base):
        if np.all(p == 0):
            continue
        if not seen_audio or np.all(base[i - 1] == 0):
            chunk_starts.append(i)
        seen_audio = True
    assert len(chunk_starts) == _n_chunks(TEXT_2_CHUNKS) >= 2
    for i, (b, f) in enumerate(zip(base, faded)):
        if i in chunk_starts:
            assert f[0] == 0.0
        else:
            assert f.tobytes() == b.tobytes()


@pytest.mark.parametrize("method", ["infer", "infer_batch", "infer_stream"])
def test_negative_fade_raises_in_public_methods(method):
    tts = _tts()
    arg = ["Xin chào."] if method == "infer_batch" else "Xin chào."
    with pytest.raises(ValueError):
        out = getattr(tts, method)(arg, voice="v", fade_in_ms=-1.0)
        if method == "infer_stream":
            list(out)
