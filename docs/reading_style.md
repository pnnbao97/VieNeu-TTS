# Reading style and emotion on v3 Turbo

Design note: what the released checkpoint can be asked for, what the SDK exposes,
and what native emotion control would need. Scope: `Vieneu(mode="v3turbo")`.

## What the checkpoint has

The model config and the text embedding table of `pnnbao-ump/VieNeu-TTS-v3-Turbo`
(419 × 768) show:

| Token ids | Meaning | Embedding row |
| --- | --- | --- |
| 9, 10, 11 | `[cười]` (chuckle), `[thở dài]` (sigh), `[hắng giọng]` (clear throat) | std 0.073–0.079, trained |
| 16, 17, 18 | style head tokens `tu_nhien`, `tin_tuc`, `doc_truyen` (`style_labels`) | std 0.064–0.065, trained |
| 8, 12–15, 19–42 | unused `emotion_*`, `style_*` and reserved slots | std 0.019, the random-init level |

The three style tokens are *reading styles*, not emotions. There is no token or
other model input for happy, sad, angry and so on.

## SDK contract

```python
tts.capabilities()
# {"reading_styles": ["tu_nhien", "tin_tuc", "doc_truyen"],
#  "non_verbal_cues": ["[cười]", "[thở dài]", "[hắng giọng]"],
#  "emotion_control": False}

tts.infer("Bản tin sáng nay.", reading_style="tin_tuc")
```

* `reading_style` is keyword-only and opt-in on `infer`, `infer_stream` and
  `infer_batch`. Accepted names come from the loaded config's `style_labels`.
* `None` (default) changes nothing: the engine uses its default token and no new
  argument is passed to it.
* Any other name raises `ValueError` before synthesis, including when the
  checkpoint declares no labels.
* `style=` stays accepted and ignored. A value other than `"tu_nhien"` now logs one
  warning per instance, as does `emotion=`. It is not mapped to
  `reading_style`: code that passes `style="tin_tuc"` today gets the natural style,
  and upgrading must not change its audio. Removing `style=` is a separate,
  breaking decision.
* Other backends do not implement `reading_style` or `capabilities()`.

## A/B measurement

**On preset voices the style token showed no effect that could be told apart from
sampling noise.** `reading_style` selects a trained input of the model; do not
present it to end users as an audible "news" or "storytelling" mode on the
strength of this checkpoint.

Setup: engine at `a8f29cd` (3.9.0), ONNX CPU, fp32, preset voices, four
Vietnamese sentences, watermark off. The head token was forced for each clip.
Token 19 has an untrained embedding and serves as a control. No listening test
was done.

With reference codes (the default): 242 clips, 15 voice × sentence cells.

| Token | Clips | Duration (s) | Median F0 (Hz) | F0 range, p5–p95 (semitones) | LUFS |
| --- | --- | --- | --- | --- | --- |
| 16 `tu_nhien` | 61 | 3.71 | 178.9 | 11.92 | -19.60 |
| 17 `tin_tuc` | 61 | 3.75 | 181.1 | 11.49 | -19.61 |
| 18 `doc_truyen` | 61 | 3.70 | 177.9 | 11.63 | -19.68 |
| 19 control | 59 | 3.81 | 175.2 | 12.21 | -19.59 |

Difference from token 16, averaged per cell, with a 95 % bootstrap interval:

| Metric | 17 `tin_tuc` | 18 `doc_truyen` | 19 control |
| --- | --- | --- | --- |
| Duration (%) | +1.28 [-0.21, +2.76] | -0.84 [-3.89, +1.98] | +2.59 [-0.39, +5.70] |
| F0 (semitones) | +0.18 [-0.09, +0.43] | -0.15 [-0.40, +0.11] | -0.37 [-0.86, +0.10] |
| F0 range (semitones) | -0.46 [-1.23, +0.13] | -0.25 [-1.15, +0.52] | +0.18 [-0.37, +0.67] |
| Loudness (LU) | -0.05 [-0.19, +0.08] | -0.06 [-0.20, +0.12] | +0.05 [-0.11, +0.19] |

Every interval includes zero, and on duration and F0 the untrained control moved
further than either trained style.

Speaker embedding only (`use_ref_codes=False`): 48 clips, 2 voices, 8 cells, no
control token. All intervals include zero except `tin_tuc` loudness,
+0.34 LU [+0.17, +0.55]. Duration moved +3.96 % [-4.57, +13.01] for `tin_tuc`
and +3.43 % [-2.89, +9.73] for `doc_truyen`.

Limits of this measurement:

* Seeding `np.random` did not reproduce a clip on repeat, so these are differences
  between cell means, not seed-paired clips. The exact numbers will not reproduce.
* The reference-code set was collected in two passes with different preset voice
  selections; the voices of the first pass were not recorded. Cells are kept per
  pass, and three clip groups that spanned both passes are excluded.
* Four global acoustic metrics on a few voices cannot rule out a subtle
  difference in phrasing or emphasis. Cloned voices and the PyTorch backend were
  not measured, nor was the audible quality of the three non-verbal cues.

### Output peaks

No peak limiter or ceiling is added. Across 377 clips (including all 25 preset
voices) no sample or 4× oversampled true peak exceeded 0 dBFS. The highest was
-0.19 dBFS (-0.16 dBTP), and 8 clips were above -1 dBTP. In the preset sweep alone
(75 clips) the highest was -0.83 dBFS. These are unwatermarked engine outputs.
A pipeline with a -1 dBTP delivery target should limit in its own mix stage.

## Path to native emotion

This needs training; an SDK change cannot provide it.

1. A consented, licensed corpus with an emotion label per utterance.
2. A token per emotion (a reserved slot) declared in the model config.
3. Per-row labels in `finetune/vieneu_lora/data.py`. `V3TurboLoraDataset` takes one
   `style` for the whole dataset, silently uses the default token for a name it
   does not know, and `train_lora.py` has no option to set it.
4. A trainable embedding for the new token. The default LoRA targets leave
   embeddings frozen, so a random-init slot would stay random. Whether unfreezing
   the embeddings on top of backbone LoRA is enough, or a larger fine-tune is
   required, is untested.
5. An evaluation with an untrained control token and a listening test before
   `capabilities()` reports `emotion_control: True`.

A LoRA teaches one voice, so it would not give emotion to every preset voice.
