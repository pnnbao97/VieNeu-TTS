"""Input limits for the Web UI's SRT → speech tab (apps/srt_speech.py)."""
import os
import time

import numpy as np
import pytest

from apps import srt_speech
from apps.srt_speech import (
    MAX_SRT_CUES,
    MAX_TIMELINE_SECONDS,
    concatenate,
    lay_on_timeline,
    parse_srt,
    srt_to_speech,
    write_audio,
)

SR = 48000


class StubTTS:
    sample_rate = SR
    _default_voice = "v"

    def __init__(self):
        self.calls = 0

    def get_preset_voice(self, voice_id):
        return voice_id

    def infer_batch(self, texts, voice=None):
        self.calls += 1
        return [np.full(int(0.05 * SR), 0.1, dtype=np.float32) for _ in texts]


def _srt(tmp_path, body):
    path = tmp_path / "in.srt"
    path.write_text(body, encoding="utf-8")
    return str(path)


def _run(tts, path, keep_timing=True):
    return list(srt_to_speech(tts, path, "v", keep_timing, "wav", lambda: False))


@pytest.fixture(autouse=True)
def _isolated_out_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(srt_speech, "_OUT_DIR", str(tmp_path / "out"))


@pytest.mark.parametrize("body, expected", [
    ("Nếu x < 5 thì <i>giảm</i> tốc độ.", "Nếu x < 5 thì giảm tốc độ."),
    ("1<2 và 3>2.", "1<2 và 3>2."),
    (r'{\an8}<font color="red"><b>1 < 2</b></font>', "1 < 2"),
])
def test_comparisons_survive_subtitle_formatting(body, expected):
    cues = parse_srt(f"1\n00:00:01,000 --> 00:00:02,000\n{body}\n")
    assert [cue.text for cue in cues] == [expected]


def test_out_of_range_minutes_and_seconds_are_rejected():
    with pytest.raises(ValueError):
        parse_srt("1\n00:00:00,000 --> 99:99:99,999\nxin chào\n")
    with pytest.raises(ValueError):
        parse_srt("1\n00:60:00,000 --> 00:60:01,000\nxin chào\n")


@pytest.mark.parametrize("stamp", ["99:99:99,999", "99:59:59,000"])
def test_huge_timestamps_fail_before_synthesis(tmp_path, stamp):
    tts = StubTTS()
    out = _run(tts, _srt(tmp_path, f"1\n{stamp} --> {stamp}\nxin chào\n"))
    assert out[-1][0] is None and out[-1][1].startswith("❌")
    assert tts.calls == 0


def test_oversized_file_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(srt_speech, "MAX_SRT_BYTES", 100)
    tts = StubTTS()
    body = "".join(f"{i}\n00:00:0{i % 10},000 --> 00:00:0{i % 10},500\ncâu {i}\n\n" for i in range(20))
    out = _run(tts, _srt(tmp_path, body))
    assert "quá lớn" in out[-1][1] and tts.calls == 0


def test_too_many_cues_are_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(srt_speech, "MAX_SRT_CUES", 3)
    tts = StubTTS()
    body = "".join(f"{i}\n00:00:0{i},000 --> 00:00:0{i},500\ncâu {i}\n\n" for i in range(5))
    out = _run(tts, _srt(tmp_path, body))
    assert "vượt giới hạn" in out[-1][1] and tts.calls == 0
    assert MAX_SRT_CUES >= 2000  # a feature film still fits


def test_timeline_and_concatenation_are_capped():
    clip = np.zeros(10, dtype=np.float32)
    far = parse_srt("1\n00:00:00,000 --> 00:00:01,000\nx\n")
    far[0].start_ms = (MAX_TIMELINE_SECONDS + 1) * 1000
    with pytest.raises(ValueError):
        lay_on_timeline([clip], far, SR)
    long_clip = np.zeros(MAX_TIMELINE_SECONDS * 100 + 1, dtype=np.float32)
    with pytest.raises(ValueError):
        concatenate([long_clip], 100)


def test_normal_file_still_works(tmp_path):
    tts = StubTTS()
    body = "1\n00:00:01,000 --> 00:00:02,000\nxin chào\n\n2\n00:00:03,000 --> 00:00:04,000\ntạm biệt\n"
    for keep in (True, False):
        path, status = _run(tts, _srt(tmp_path, body), keep_timing=keep)[-1]
        assert status.startswith("✅") and os.path.isfile(path)
        assert os.path.dirname(path) == srt_speech._OUT_DIR


def test_write_audio_peak_and_cleanup(tmp_path):
    os.makedirs(srt_speech._OUT_DIR, exist_ok=True)
    stale = os.path.join(srt_speech._OUT_DIR, "old.wav")
    open(stale, "wb").close()
    old = time.time() - 2 * srt_speech._OUT_MAX_AGE_S
    os.utime(stale, (old, old))

    path, _ = write_audio(np.array([0.0, -2.0, 1.0], dtype=np.float32), 8000, "wav")
    import soundfile as sf
    data, _ = sf.read(path, dtype="float32")
    assert abs(float(np.abs(data).max()) - 0.98) < 1e-3  # normalized by the negative peak
    assert not os.path.exists(stale)
