# Checking completed v3 Turbo chunks

Pass a callable as `content_guard` to `infer` or `infer_batch`. It receives
`(audio, sample_rate, normalized_text)` once per completed chunk and returns
the audio to use before joining and watermarking. The default is `None`.
`infer_stream` rejects a guard before emitting audio because a guard needs
the whole chunk.

## Whisper recipe

For [#213](https://github.com/pnnbao97/VieNeu-TTS/issues/213), Whisper checks
whether extra words follow the requested sentence. The recipe is separate from
the installed package. For the CUDA example, install `vieneu[cuda]` and save
the following block as `whisper_tail_guard.py` beside your application.

```python
"""Conservative removal of transcribed speech after a complete requested text."""
import logging
import math
import re
import threading
import unicodedata

import numpy as np

from vieneu_utils.core_utils import _FRAME_MARKUP_RE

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
```

Create the guard once and reuse it across calls.

```python
from vieneu import Vieneu
from whisper_tail_guard import WhisperTailGuard

tts = Vieneu(mode="v3turbo", backend="pytorch", device="cuda")
guard = WhisperTailGuard.from_pretrained(device=0, language="english")
audio = tts.infer(
    "Especially when he's carrying such a cheap looking shop sword.",
    ref_audio="my_voice.wav",
    content_guard=guard,
)
tts.save(audio, "checked.wav")
```

Creating the guard downloads and loads Whisper large-v3. Each check adds
transcription time, and the model uses additional memory.
`infer_batch(..., content_guard=guard)` checks each chunk separately, preserving
the order of the input texts. The standard inference path does not load an ASR
model.

The guard compares Whisper's transcript with each normalized chunk. It ignores
`<en>` tags and emotion markers such as `<|emotion_2|>`, keeping the words inside
the tags. Chunks with numbers, prices or acronyms often stay unchanged because
Whisper may write `3`, `$5` or `API` where normalization produced `three`,
`five dollars` or `a p i`. Enable DEBUG logging for `whisper_tail_guard` to
see why the guard kept a clip. The messages omit the input and transcript.

The correction requires all of the following:

- Every requested word matches the transcript prefix, ignoring case and
  punctuation while preserving word order and contractions.
- At least one additional word follows in a separate timestamped ASR chunk.
- At least 80 ms separates the end of the requested words from the extra word,
  with a quiet 10 ms audio window in that gap.

The guard cuts in that quiet window and fades only the final 5 ms of the retained
silence. Earlier samples stay unchanged. If requested words are missing, words
are substituted, timestamps overlap or silence cannot be established, it keeps
the original samples. It does not shorten all sentences or change EOS sampling.
ASR mistakes can prevent a correction; this is not a guarantee of content
accuracy for arbitrary voices and languages. The supplied #213 clip and its
64-request English batch are the validation case.

An application with its own recognizer can pass a callable to
`WhisperTailGuard(transcribe)`. It receives `(audio, sample_rate)` and must return
word-level `chunks` in Transformers format: `{"text": "word", "timestamp":
(start_seconds, end_seconds)}`. `trim_unrequested_tail` exposes the same
conservative correction without loading any recognizer.

## Reproducing the report

When investigating extra speech or early termination, preserve the checkpoint,
voice conditioning, ordered batch, sampling settings and seed. Changing the batch
size or its order can change the sampled audio even with the same seed.

[`scripts/replay_v3turbo_batch.py`](../scripts/replay_v3turbo_batch.py) replays the
native PyTorch FP32 path with fused generation and retry guards disabled. It
records the target's stop-token logits without changing them, and saves the raw
waveform, generated RVQ codes and a JSON report. The report includes the GPU,
library versions, checkpoint weight hash and resolved codec revision.

### Replay issue #213

Download and extract the evidence bundle from
[#213](https://github.com/pnnbao97/VieNeu-TTS/issues/213) separately. The script
does not bundle or redistribute its reference recording or voice conditioning.
Extract the bundle inside the current working directory, for example into
`outputs/issue-213-evidence`, then use its `inputs.json` and recorded codes:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/replay_v3turbo_batch.py \
  --inputs outputs/issue-213-evidence/inputs.json \
  --expected-codes outputs/issue-213-evidence/raw_0026.codes.npy \
  --out outputs/replay-213
```

Run from an installed source checkout with the CUDA dependencies. The recorded
environment uses PyTorch 2.8.0 and Transformers 4.57.6. The script downloads only
the required files from the checkpoint revision in `inputs.json`; pass
`--checkpoint path/to/snapshot` to use a local snapshot containing `update/`.
Its actual weight hash is always recorded, including for a local snapshot.

All command-line paths must resolve inside the current working directory,
including symlink targets. Run from a common parent of the input and output
directories when needed. The output directory must be new; replays do not
overwrite existing results. The automatically downloaded checkpoint uses the
standard Hugging Face cache.

The input schema is the evidence bundle's format: `checkpoint_revision`, `seed`,
`sampling`, `batch_frame_cap`, `target_index`, an ordered `batch` of rows with
`phonemes` and optional `text`, and `voice` containing `speaker_emb` and `codes`.
Every row uses the supplied voice conditioning. The replay submits phonemes
directly, so it does not test text normalization or voice enrollment.

### Interpret the result

Listen to `target.wav` and compare it with the requested text. ASR transcripts can
help locate extra words, but neither an ASR match nor a code match establishes
speech quality. A code mismatch on another GPU or library version does not by
itself establish a regression.

Each trace entry records the zero-based frame index, highest-scoring text tokens and the logits
for speech continuation (`sgs_id`) and termination (`eos_id`). The engine keeps
the frame on which it predicts EOS. Entries after the target row finishes are
excluded even if other batch rows continue generating.

The replay uses the existing frame caps and disables both retry mechanisms,
matching the supplied reproduction. It does not change EOS thresholds, trim
audio, or select a more favorable seed. Compare the full requested content when
testing a mitigation: an earlier stop may remove an unwanted word while also
truncating valid speech.

## Earlier A6000 validation

With the seed and reference codes from [#213](https://github.com/pnnbao97/VieNeu-TTS/issues/213),
the replay matched all 53 target RVQ frames. The checkpoint predicted EOS at
frame 52. Dropping only the last 80 ms would leave part of the unwanted speech.

At `fde9476`, Whisper large-v3 checked all 64 saved clips against the requested
texts in 151.88 seconds, excluding model loading. Only clip 4 changed. It went
from 4.24 s to 3.37 s, removing “Sure, yeah.” Whisper large-v3-turbo verified that
the requested sentence was complete. The other 63 clips were sample-identical.
These results cover one English voice and batch. The guard does not change EOS
sampling.

Run the hook and replay tests without downloading a model:

```bash
python -m pytest -q tests/test_content_guard_integration.py tests/test_replay_v3turbo_batch.py
```
