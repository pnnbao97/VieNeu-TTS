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

The guard compares Whisper's transcript with each normalized chunk. It ignores
`<en>` tags and emotion markers such as `<|emotion_2|>`, keeping the words inside
the tags. Chunks with numbers, prices or acronyms often stay unchanged because
Whisper may write `3`, `$5` or `API` where normalization produced `three`,
`five dollars` or `a p i`. Enable DEBUG logging for `vieneu_utils.content_guard` to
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

Verification needs a completed chunk. `infer_stream` rejects a non-null
`content_guard` before emitting audio. Use `infer` or `infer_batch` for checked
output. Direct low-level engine calls do not apply SDK postprocessing; an
integration can call `guard(audio, sample_rate, requested_text)` itself.

An application with its own recognizer can pass a callable to
`WhisperTailGuard(transcribe)`. It receives `(audio, sample_rate)` and must return
word-level `chunks` in Transformers format: `{"text": "word", "timestamp":
(start_seconds, end_seconds)}`. `trim_unrequested_tail` exposes the same
conservative correction without loading any recognizer.

## Reproducing the report

When investigating extra speech or early termination, preserve the checkpoint,
voice conditioning, ordered batch, sampling settings and seed. Changing the batch
size or its order can change the sampled audio even with the same seed.

[`examples/replay_v3turbo_batch.py`](../examples/replay_v3turbo_batch.py) replays the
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
CUDA_VISIBLE_DEVICES=0 python -m examples.replay_v3turbo_batch \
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

Run the guard and replay tests without downloading a model:

```bash
python -m pytest -q tests/test_content_guard.py tests/test_content_guard_integration.py tests/test_replay_v3turbo_batch.py
```
