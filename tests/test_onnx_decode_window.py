"""#241: the ONNX engine decodes through the streaming codec in 25-frame windows.

decode_full keeps memory far beyond the audio, so _decode_codes must use decode_step
whenever it loaded, threading one state across windows, and fall back to decode_full
only when the streaming codec is missing. No model files needed: fake sessions.
"""
import numpy as np

from vieneu._v3_turbo_engine.onnx_runtime_lite import _DECODE_WINDOW, OnnxV3LiteEngine

N_VQ = 4
SAMPLES_PER_FRAME = 3840
SPEC = {
    "transformer_offsets": [{"input_name": "off", "output_name": "off_out", "shape": [1]}],
    "attention_caches": [],
}


class FakeStep:
    """decode_step stand-in: one sample value per frame, counts calls via the offset state."""

    def __init__(self):
        self.window_sizes = []
        self.offsets_seen = []

    def run(self, _outputs, feed):
        k = feed["audio_codes"].shape[1]
        self.window_sizes.append(k)
        self.offsets_seen.append(int(feed["off"][0]))
        frame_ids = feed["audio_codes"][0, :, 0].astype(np.float32)
        audio = np.repeat(frame_ids, SAMPLES_PER_FRAME)[None, None]          # (1, 1, K*3840)
        return [audio, np.array([k * SAMPLES_PER_FRAME]), feed["off"] + k]


class FakeFull:
    def __init__(self):
        self.calls = 0

    def run(self, _outputs, feed):
        self.calls += 1
        frame_ids = feed["audio_codes"][0, :, 0].astype(np.float32)
        return [np.repeat(frame_ids, SAMPLES_PER_FRAME)[None, None]]


def make_engine(streaming=True):
    eng = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    eng.sess_codec_dec = FakeFull()
    eng.sess_codec_step = FakeStep() if streaming else None
    eng._codec_stream_spec = SPEC if streaming else None
    eng._codec_step_out_names = ["audio", "audio_lengths", "off_out"]
    return eng


def codes(n_frames):
    c = np.zeros((n_frames, N_VQ), dtype=np.int64)
    c[:, 0] = np.arange(n_frames)
    return c


def test_decodes_in_windows_with_one_state_and_matches_full():
    eng = make_engine()
    n = 2 * _DECODE_WINDOW + 7
    out = eng._decode_codes(codes(n))

    assert eng.sess_codec_step.window_sizes == [_DECODE_WINDOW, _DECODE_WINDOW, 7]
    assert eng.sess_codec_step.offsets_seen == [0, _DECODE_WINDOW, 2 * _DECODE_WINDOW]   # state carried
    assert eng.sess_codec_dec.calls == 0                       # decode_full never touched
    expected = np.repeat(np.arange(n, dtype=np.float32), SAMPLES_PER_FRAME)
    np.testing.assert_array_equal(out, expected)
    assert out.dtype == np.float32


def test_falls_back_to_decode_full_without_streaming_codec():
    eng = make_engine(streaming=False)
    out = eng._decode_codes(codes(30))

    assert eng.sess_codec_dec.calls == 1
    np.testing.assert_array_equal(out, np.repeat(np.arange(30, dtype=np.float32), SAMPLES_PER_FRAME))
