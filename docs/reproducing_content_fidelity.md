# Reproducing v3 Turbo content-fidelity reports

When investigating extra speech or early termination, preserve the checkpoint,
voice conditioning, ordered batch, sampling settings and seed. Changing the batch
size or its order can change the sampled audio even with the same seed.

[`examples/replay_v3turbo_batch.py`](../examples/replay_v3turbo_batch.py) replays the
native PyTorch FP32 path with fused generation and retry guards disabled. It
records the target's stop-token logits without changing them, and saves the raw
waveform, generated RVQ codes and a JSON report. The report includes the GPU,
library versions, checkpoint weight hash and resolved codec revision.

## Replay issue #213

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

## Interpret the result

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

## Observed reproduction

On an RTX A6000 with PyTorch 2.8.0+cu126, Transformers 4.57.6 and NumPy 2.2.6,
the supplied 64-row batch and seed reproduced all 53 target RVQ frames exactly
at both the reported source revision `c1390abb` and `main` revision `4db9e023`.
The target lasts 4.24 seconds. The replay example also preserves these codes.

The continuation token remains the highest-scoring text token before the
reported unwanted word; EOS becomes the highest-scoring token at frame 52.
Removing only that final 80 ms frame cannot remove extra speech reported at
3.14–3.76 seconds. This reproduction does not establish a general fix for #213.
