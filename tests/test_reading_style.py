"""``reading_style`` / ``capabilities()`` on v3 Turbo: the trained head token reaches
every synthesis path, and nothing changes when it is not set. No model files."""
import logging
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vieneu._v3_turbo_engine.reading_style import resolve_reading_style
from vieneu.v3turbo import V3TurboVieNeuTTS

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"doc_truyen": 18, "tin_tuc": 17, "tu_nhien": 16}
TWO_CHUNKS = "Câu thứ nhất khá dài để đứng riêng một đoạn.\nCâu thứ hai cũng đủ dài để đứng riêng."


class FakeEngine:
    def __init__(self, labels=LABELS):
        self.style_labels = dict(labels)
        self.calls = []

    def infer(self, **kwargs):
        self.calls.append(kwargs)
        return np.zeros(480, dtype=np.float32)


class FakeBatchEngine:
    def __init__(self):
        self.requests = []

    def generate_batch(self, requests, **sampling):
        self.requests.extend(requests)
        return [np.zeros(480, dtype=np.float32) for _ in requests]


def make_tts(engine=None, batch_engine=None):
    tts = V3TurboVieNeuTTS.__new__(V3TurboVieNeuTTS)   # no model download
    tts.engine = engine or FakeEngine()
    tts.backend = "pytorch" if batch_engine else "onnx"
    tts.sample_rate = 48_000
    tts.watermarker = None
    tts.max_batch_size = 8
    tts._batch_engine = batch_engine
    tts._stream_sched = None
    tts._voice_aliases = {}
    tts._preset_voices = {"v": {"speaker_emb": np.zeros(192, dtype=np.float32), "codes": None}}
    tts._default_voice = "v"
    tts._fused_available = lambda: False
    tts._get_stream_scheduler = lambda: None
    return tts


def run(tts, method, **kwargs):
    if method == "infer":
        return tts.infer(TWO_CHUNKS, **kwargs)
    if method == "infer_batch":
        return tts.infer_batch([TWO_CHUNKS], **kwargs)
    return list(tts.infer_stream(TWO_CHUNKS, **kwargs))


METHODS = ["infer", "infer_batch", "infer_stream"]


def test_resolve_reading_style():
    assert resolve_reading_style(None, {}) is None
    assert resolve_reading_style("tin_tuc", LABELS) == 17
    for bad in ("happy", "", 17):
        with pytest.raises(ValueError, match="tu_nhien, tin_tuc, doc_truyen"):
            resolve_reading_style(bad, LABELS)
    with pytest.raises(ValueError, match="available: none"):
        resolve_reading_style("tu_nhien", {})


@pytest.mark.parametrize("engine", [
    FakeEngine(),                                                        # ONNX layout
    SimpleNamespace(config=SimpleNamespace(style_labels=dict(LABELS))),  # PyTorch layout
])
def test_capabilities_come_from_the_model_config(engine):
    caps = make_tts(engine).capabilities()
    assert caps["reading_styles"] == ["tu_nhien", "tin_tuc", "doc_truyen"]
    assert caps["emotion_control"] is False
    assert caps["non_verbal_cues"] == ["[cười]", "[thở dài]", "[hắng giọng]"]


def test_checkpoint_without_labels_offers_no_reading_style():
    tts = make_tts(FakeEngine(labels={}))
    assert tts.capabilities()["reading_styles"] == []
    with pytest.raises(ValueError, match="available: none"):
        tts.infer("Xin chào.", reading_style="tin_tuc")


@pytest.mark.parametrize("method", METHODS)
def test_reading_style_reaches_every_chunk(method):
    tts = make_tts()
    run(tts, method, reading_style="doc_truyen")
    assert [c["style_token_id"] for c in tts.engine.calls] == [18, 18]


@pytest.mark.parametrize("method", METHODS)
def test_unset_reading_style_leaves_engine_call_unchanged(method):
    tts = make_tts()
    run(tts, method)
    run(tts, method, style="tin_tuc")   # legacy argument stays ignored
    assert tts.engine.calls
    assert not any("style_token_id" in c or "style" in c for c in tts.engine.calls)


@pytest.mark.parametrize("method", METHODS)
def test_unknown_reading_style_fails_before_synthesis(method):
    tts = make_tts()
    with pytest.raises(ValueError, match="not supported"):
        run(tts, method, reading_style="vui_ve")
    assert tts.engine.calls == []


@pytest.mark.parametrize("method", ["infer", "infer_batch"])
def test_reading_style_reaches_batched_requests(method):
    batch = FakeBatchEngine()
    run(make_tts(batch_engine=batch), method, reading_style="tin_tuc")
    assert [r["style_token_id"] for r in batch.requests] == [17, 17]


def test_reading_style_reaches_stream_scheduler():
    submitted = []

    class Handle(list):
        gen_done = threading.Event()

        def close(self):
            pass

    class Scheduler:
        def submit(self, **kwargs):
            submitted.append(kwargs)
            return Handle([np.zeros(480, dtype=np.float32)])

    tts = make_tts()
    tts._get_stream_scheduler = Scheduler
    run(tts, "infer_stream", reading_style="tin_tuc")
    assert [s["style_token_id"] for s in submitted] == [17, 17]


@pytest.mark.parametrize("kwargs, expected", [
    ({"style": "tin_tuc"}, "style (use reading_style=)"),
    ({"emotion": "happy"}, "emotion (v3 Turbo has no emotion control)"),
])
def test_ineffective_arguments_warn_once(caplog, kwargs, expected):
    tts = make_tts()
    with caplog.at_level(logging.WARNING, logger="Vieneu.V3Turbo"):
        tts.infer("Xin chào.", **kwargs)
        tts.infer("Xin chào.", **kwargs)
    messages = [r.getMessage() for r in caplog.records if "ignores" in r.getMessage()]
    assert len(messages) == 1 and expected in messages[0]


def test_natural_style_argument_does_not_warn(caplog):
    with caplog.at_level(logging.WARNING, logger="Vieneu.V3Turbo"):
        make_tts().infer("Xin chào.", style="tu_nhien")
    assert not caplog.records


# ── Engine layers ────────────────────────────────────────────────────────────
@pytest.mark.parametrize("token_id, head", [(None, 16), (18, 18)])
def test_onnx_engine_puts_the_token_at_the_head_of_the_prompt(token_id, head):
    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine

    class Built(Exception):
        pass

    eng = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)
    eng.default_style_id, eng.tps, eng.n_vq, eng.audio_pad = 16, 3, 16, 1024
    eng.tokenizer = SimpleNamespace(encode=lambda s, add_special_tokens: SimpleNamespace(ids=[50]))
    eng.tpe = 4
    eng._speaker_anchor = lambda emb: None
    seen = []

    def embed(rows, anchor):
        seen.append(int(rows[0, 0]))
        raise Built

    eng._embed_rows = embed
    eng.sess_codec_step = eng._codec_stream_spec = object()
    extra = {} if token_id is None else {"style_token_id": token_id}
    with pytest.raises(Built):
        eng.infer(phonemes="a", **extra)
    with pytest.raises(Built):
        next(eng.infer_stream(phonemes="a", **extra))
    eng.sess_codec_step = None                 # no streaming codec -> falls back to infer
    with pytest.raises(Built):
        next(eng.infer_stream(phonemes="a", **extra))
    assert seen == [head] * 3


def test_torch_engines_use_the_token():
    """PyTorch, batch and scheduler paths, in an interpreter with the real torch."""
    probe = [sys.executable, "-c", "import torch.utils.data, transformers"]
    if subprocess.run(probe, capture_output=True).returncode != 0:
        pytest.skip("torch / transformers not installed")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
         str(ROOT / "tests" / "fused" / "reading_style_torch.py")],
        capture_output=True, text=True, cwd=str(ROOT), timeout=600,
    )
    out = proc.stdout[-4000:] + proc.stderr[-2000:]
    assert proc.returncode == 0, out
    assert "skipped" not in proc.stdout, out
