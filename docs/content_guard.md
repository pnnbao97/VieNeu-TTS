# Checking for unrequested trailing speech

v3 Turbo can generate extra words after completing the requested sentence,
including the English clone reproduction in
[#213](https://github.com/pnnbao97/VieNeu-TTS/issues/213). An optional
`WhisperTailGuard` checks completed chunks and removes a verified trailing phrase.
It runs before chunks are joined and before watermarking.

```python
from vieneu import Vieneu
from vieneu_utils.content_guard import WhisperTailGuard

tts = Vieneu(mode="v3turbo", backend="pytorch", device="cuda")
guard = WhisperTailGuard.from_pretrained(device=0, language="english")
audio = tts.infer(
    "Especially when he's carrying such a cheap looking shop sword.",
    ref_audio="my_voice.wav",
    content_guard=guard,
)
tts.save(audio, "checked.wav")
```

The guard is opt-in. Creating it downloads and loads Whisper large-v3, requires
the optional PyTorch/Transformers dependencies (for example `vieneu[cuda]`), and
adds transcription latency and model memory. Construct it once and reuse it.
`infer_batch(..., content_guard=guard)` checks each chunk separately, preserving
the order of the input texts. The standard inference path does not load an ASR
model.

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

Verification needs a completed chunk. `infer_stream` rejects a non-null
`content_guard` before emitting audio. Use `infer` or `infer_batch` for checked
output. Direct low-level engine calls do not apply SDK postprocessing; an
integration can call `guard(audio, sample_rate, requested_text)` itself.

An application with its own recognizer can pass a callable to
`WhisperTailGuard(transcribe)`. It receives `(audio, sample_rate)` and must return
word-level `chunks` in Transformers format: `{"text": "word", "timestamp":
(start_seconds, end_seconds)}`. `trim_unrequested_tail` exposes the same
conservative correction without loading any recognizer.

See [the #213 validation record](content_guard_validation.md) for the 64-clip
A6000 results, preservation checks and measured verification cost.
