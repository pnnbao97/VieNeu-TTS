"""Unit tests for repo-root ``say.py`` (no real model load)."""
from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import say  # noqa: E402


class FakeTTS:
    construct_count = 0
    last: "FakeTTS | None" = None

    def __init__(self, mode: str = "v3turbo", **kwargs):
        type(self).construct_count += 1
        type(self).last = self
        self.mode = mode
        self.closed = False
        self.infer_calls: list[tuple[str, dict]] = []
        self.save_calls: list[str] = []
        self._preset = {"Thùy Dung": {}, "Mai Anh": {}}
        self.sample_rate = 48000

    def resolve_voice_name(self, name):
        if name in self._preset:
            return name
        return None

    def list_preset_voices(self):
        return [(f"Voice {n}", n) for n in self._preset]

    def infer(self, text, **kw):
        self.infer_calls.append((text, kw))
        return np.zeros(100, dtype=np.float32)

    def save(self, audio, path):
        self.save_calls.append(str(path))

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@pytest.fixture(autouse=True)
def reset_fake():
    FakeTTS.construct_count = 0
    FakeTTS.last = None
    yield


@pytest.fixture
def fake_engine(monkeypatch):
    monkeypatch.setattr(say, "Vieneu", FakeTTS)
    return FakeTTS


def test_oneshot_infer_save_close(fake_engine):
    say.main(["hello", "a.wav"])
    inst = fake_engine.last
    assert inst is not None
    assert fake_engine.construct_count == 1
    assert inst.infer_calls == [("hello", {"voice": "Thùy Dung"})]
    assert inst.save_calls == ["a.wav"]
    assert inst.closed


def test_oneshot_unknown_voice_exits(fake_engine, capsys):
    with pytest.raises(SystemExit) as exc:
        say.main(["hello", "a.wav", "Nobody"])
    assert exc.value.code == 2
    assert "unknown voice" in capsys.readouterr().err


def test_warm_two_jobs_one_construct(fake_engine, monkeypatch):
    stdin = "t1\ta1.wav\nt2\ta2.wav\nquit\n"
    monkeypatch.setattr(sys, "stdin", StringIO(stdin))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    say.main(["--warm", "--workers", "1"])
    inst = fake_engine.last
    assert fake_engine.construct_count == 1
    assert len(inst.save_calls) == 2
    assert inst.closed


def test_warm_workers_parallel_saves(fake_engine, monkeypatch):
    lines = "\n".join(f"t{i}\to{i}.wav" for i in range(6)) + "\nquit\n"
    monkeypatch.setattr(sys, "stdin", StringIO(lines))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    say.main(["--warm", "--workers", "4"])
    inst = fake_engine.last
    assert len(inst.save_calls) == 6
    assert inst.closed


def test_warm_bad_job_continues(fake_engine, monkeypatch, capsys):
    stdin = "\ta.wav\nok\tb.wav\nquit\n"
    monkeypatch.setattr(sys, "stdin", StringIO(stdin))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    say.main(["--warm"])
    inst = fake_engine.last
    assert inst.save_calls == ["b.wav"]
    assert "error" in capsys.readouterr().err


def test_warm_blank_line_does_not_exit(fake_engine, monkeypatch):
    stdin = "\nok\tc.wav\nquit\n"
    monkeypatch.setattr(sys, "stdin", StringIO(stdin))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    say.main(["--warm"])
    assert fake_engine.last.save_calls == ["c.wav"]


def test_list_voices(fake_engine, monkeypatch):
    buf = StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    say.main(["--list-voices"])
    assert "Thùy Dung" in buf.getvalue()
    assert fake_engine.last.closed