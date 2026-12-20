"""Conservative removal of transcribed speech after a complete requested text."""
import logging
import math
import re
import threading
import unicodedata

import numpy as np

from .core_utils import _FRAME_MARKUP_RE

logger = logging.getLogger(__name__)


def _keep_audio(audio, reason):
    logger.debug("Tail guard skipped trimming: %s", reason)
    return audio


def _tokens(text):
    text = unicodedata.normalize("NFC", text).casefold().replace("’", "'")
    text = _FRAME_MARKUP_RE.sub(" ", text)
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)


def _quiet_boundary(audio, sample_rate, end, start):
    if not all(math.isfinite(value) for value in (end, start)):
        return None
    left, right = math.ceil(end * sample_rate), math.floor(start * sample_rate)
    if not 0 <= left < right <= len(audio) or start - end < 0.08:
        return None
    window = max(1, round(sample_rate * 0.01))
    gap = audio[left:right].astype(np.float64)
    if len(gap) < window:
        return None
    energy = np.concatenate(([0.0], np.cumsum(gap * gap)))
    power = (energy[window:] - energy[:-window]) / window
    peak = float(np.max(np.abs(audio)))
    if peak == 0:
        return None
    quiet = np.flatnonzero(power <= (peak * 0.03) ** 2)
    if not len(quiet):
        return None
    centers = left + quiet + window // 2
    return int(centers[np.argmin(np.abs(centers - (left + right) / 2))])


def trim_unrequested_tail(audio, sample_rate, text, chunks):
    """Trim a verified extra suffix, leaving ambiguous or incomplete speech intact.

    ``chunks`` uses Transformers' word-timestamp format: each item contains
    ``text`` and ``timestamp=(start_seconds, end_seconds)``. The complete requested
    token sequence must match the transcript prefix. A separate trailing word
    and a quiet gap of at least 80 ms must follow before any samples are removed.
    """
    audio = np.asarray(audio)
    if (audio.ndim != 1 or not np.issubdtype(audio.dtype, np.floating)
            or not math.isfinite(sample_rate) or sample_rate <= 0):
        raise ValueError("Expected floating-point mono audio and a positive sample rate")
    expected = _tokens(text)
    if not expected or not len(audio) or not np.isfinite(audio).all():
        return _keep_audio(audio, "empty text or invalid audio")
    observed = [(token, i) for i, chunk in enumerate(chunks) for token in _tokens(chunk["text"])]
    if [t for t, _ in observed[:len(expected)]] != expected:
        return _keep_audio(audio, "transcript prefix mismatch")
    if len(observed) == len(expected):
        return _keep_audio(audio, "no trailing words")
    last = observed[len(expected) - 1][1]
    extra = observed[len(expected)][1]
    if last == extra:
        return _keep_audio(audio, "shared word timestamp")
    try:
        end = float(chunks[last]["timestamp"][1])
        start = float(chunks[extra]["timestamp"][0])
    except (KeyError, TypeError, ValueError, IndexError):
        return _keep_audio(audio, "missing or invalid timestamps")
    boundary = _quiet_boundary(audio, sample_rate, end, start)
    if boundary is None:
        return _keep_audio(audio, "no verified quiet gap")
    result = audio[:boundary].copy()
    fade = min(round(sample_rate * 0.005), boundary - math.ceil(end * sample_rate))
    if fade > 1:
        result[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=result.dtype)
    return result


class WhisperTailGuard:
    """Opt-in word-timestamp verification for completed, non-streaming chunks.

    ``transcribe`` receives ``(audio, sample_rate)`` and returns a Transformers
    ASR result containing word-level ``chunks``. No recognizer loads at import.
    """

    def __init__(self, transcribe):
        self._transcribe = transcribe
        self._lock = threading.Lock()

    @classmethod
    def from_pretrained(cls, model="openai/whisper-large-v3", *, device=0, language="english"):
        """Load a local Whisper verifier; requires the optional PyTorch dependencies."""
        import soxr
        import torch
        from transformers import pipeline
        from vieneu._v3_turbo_engine.capture_lock import CAPTURE_LOCK

        CAPTURE_LOCK.ensure_not_held("WhisperTailGuard.from_pretrained")
        dtype = torch.float32 if device in ("cpu", -1) else torch.float16
        with CAPTURE_LOCK.shared():
            recognizer = pipeline("automatic-speech-recognition", model=model, device=device,
                                  torch_dtype=dtype, model_kwargs={"attn_implementation": "sdpa"})

        def transcribe(audio, sample_rate):
            samples = soxr.resample(audio, sample_rate, 16000).astype(np.float32)
            return recognizer({"raw": samples, "sampling_rate": 16000},
                              return_timestamps="word",
                              generate_kwargs={"language": language, "task": "transcribe",
                                               "do_sample": False})

        return cls(transcribe)

    def __call__(self, audio, sample_rate, text):
        from vieneu._v3_turbo_engine.capture_lock import CAPTURE_LOCK

        if not len(audio) or not _tokens(text):
            return _keep_audio(audio, "empty audio or text")
        CAPTURE_LOCK.ensure_not_held("WhisperTailGuard")
        with self._lock, CAPTURE_LOCK.shared():
            result = self._transcribe(audio, sample_rate)
        return trim_unrequested_tail(audio, sample_rate, text, result["chunks"])
