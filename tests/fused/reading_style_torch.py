"""``reading_style`` token through the torch engines (PyTorch, batch, stream
scheduler). Run through tests/test_reading_style.py in a fresh interpreter: other
test files set ``sys.modules["torch"]`` to a MagicMock.
"""
import queue
import threading
from types import SimpleNamespace

import pytest
import torch

from vieneu._v3_turbo_engine.inference_v3_turbo import VieNeuTTSv3Turbo
from vieneu.v3_turbo_serve.engine import V3TurboBatchEngine
from vieneu.v3_turbo_serve.stream import V3TurboStreamScheduler


@pytest.mark.parametrize("token_id, head", [(None, 16), (17, 17)])
def test_pytorch_engine_puts_the_token_at_the_head_of_the_prompt(token_id, head):
    class Built(Exception):
        pass

    seen = []

    def build(phonemes, text, ref_codes, style_id):
        seen.append(style_id)
        raise Built

    eng = VieNeuTTSv3Turbo.__new__(VieNeuTTSv3Turbo)
    eng.config = SimpleNamespace(default_style_token_id=16)
    eng._resolve_speaker_emb = lambda emb: None
    eng._build_prompt_2d = build
    extra = {} if token_id is None else {"style_token_id": token_id}
    with pytest.raises(Built):
        eng.infer(phonemes="a", **extra)
    with pytest.raises(Built):
        next(eng.infer_stream(phonemes="a", **extra))
    assert seen == [head, head]


@pytest.mark.parametrize("request_extra, head", [({}, 16), ({"style_token_id": 18}, 18)])
def test_batch_engine_reads_the_token_from_the_request(request_extra, head):
    seen = []
    eng = V3TurboBatchEngine.__new__(V3TurboBatchEngine)
    eng.tts = SimpleNamespace(
        device="cpu",
        _resolve_style_id=lambda: 16,
        _resolve_speaker_emb=lambda emb: None,
        _build_prompt_2d=lambda ph, text, ref, style_id: seen.append(style_id) or torch.zeros(1, 17),
    )
    eng.model = SimpleNamespace(_build_inputs_embeds=lambda ids, speaker_emb: torch.zeros(1, 1, 4))
    eng._prompt_embeds({"phonemes": "a", **request_extra})
    assert seen == [head]


def test_scheduler_keeps_the_token_on_the_queued_request():
    sched = V3TurboStreamScheduler.__new__(V3TurboStreamScheduler)   # no worker thread
    sched.repetition_window, sched._error, sched._running = 0, None, True
    sched._cv, sched._pending = threading.Condition(), queue.Queue()
    handle = sched.submit(phonemes="a", speaker_emb=None, ref_codes=None, style_token_id=17)
    assert handle.req["style_token_id"] == 17
