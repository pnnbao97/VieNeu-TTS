# Content guard validation for #213

The functional change is opt-in SDK postprocessing, tested at commit
`fde9476a7011ea6ecfd5e4cc19e0a0d271d2a716`. It removes verified trailing speech;
it does not repair the checkpoint or change default EOS sampling.

## Reproduction

The original 64-request English clone batch was replayed on an NVIDIA RTX A6000
using the supplied seed `20262012`, FP32, unfused generation, reference codes,
and no babble retries. Its target RVQ codes matched the supplied failing codes
exactly. The checkpoint revision was
`61b85e3d937fbbacb387714180e8182823512523`.

The target text at index 4 is:

> especially when he's carrying such a cheap looking shop sword.

The original 48 kHz waveform has 203,520 samples (4.24 s). Whisper large-v3 and
Whisper large-v3-turbo both transcribe an additional “Sure, yeah.” suffix.

## Correction and preservation checks

The actual `WhisperTailGuard.from_pretrained(device=0)` implementation was run
against all 64 unchanged original waveforms, using their requested texts. It
changed only index 4, retaining 161,760 samples (3.37 s). The other 63 outputs
were checked with `numpy.array_equal` and remained identical. In the changed
clip, every retained sample before the final 5 ms silence fade remained identical.

A separate large-v3-turbo verification pass transcribed the corrected waveform as:

> Especially when he's carrying such a cheap looking shop sword.

Both large-v3 and large-v3-turbo also verified the earlier prototype crop as the
complete requested sentence without extra words. These are automated ASR checks;
they do not establish general accuracy across voices or languages. The preserved
clips can still contain the same recognition or synthesis errors they had before.

The SDK pass used Python 3.12.3, PyTorch 2.8.0+cu126 and Transformers 4.57.6.
Verification of all 64 clips took 151.88 seconds, excluding model loading. This is
substantial additional latency; the guard is intended for completed output where
verification matters, and is not enabled by default.

## Checks

The 14 pure correction tests pass on Python 3.11 and 3.12. The focused SDK,
correction, phoneme dictionary and babble guard suite passes all 42 tests on the
A6000 host. The complete repository suite passes all 212 tests on Python 3.12
(3 existing warnings, 39.03 seconds) after installing the declared
`pytest-asyncio` test dependency. GitHub Actions could not start because of an
account billing or spending-limit restriction, so this is host validation rather
than a successful hosted CI run.

The SDK tests cover per-chunk execution before watermarking, batch ordering,
empty batch items, unchanged default inference, rejection before streaming emits
audio, and coordination with the CUDA capture lock. Correction tests cover
incomplete or substituted text, absent or overlapping timestamps, non-finite and
out-of-range timing, absent silence, punctuation, contractions and audio dtype.

## Rechecking saved outputs

With the original evidence inputs and `control-all/row_XX.wav` files available:

```python
import json
import numpy as np
import soundfile as sf
from pathlib import Path
from vieneu_utils.content_guard import WhisperTailGuard

root = Path("work/vieneu-213")
requests = json.loads((root / "evidence/inputs.json").read_text())["batch"]
guard = WhisperTailGuard.from_pretrained(device=0, language="english")
changed = []
for i, request in enumerate(requests):
    wave, sr = sf.read(root / "control-all" / f"row_{i:02}.wav", dtype="float32")
    corrected = guard(wave, sr, request["text"])
    if len(corrected) != len(wave):
        changed.append(i)
        fade = round(sr * 0.005)
        assert np.array_equal(corrected[:-fade], wave[:len(corrected)-fade])
    else:
        assert np.array_equal(corrected, wave)
assert changed == [4]
```

This batch verification uses saved raw generation output to keep model sampling
fixed. SDK integration is verified separately by the tests above.
