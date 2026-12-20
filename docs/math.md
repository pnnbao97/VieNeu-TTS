# Vietnamese math reading

VieNeu uses [sea-g2p](https://github.com/pnnbao97/sea-g2p) 0.13.0 or later to read marked formulas before splitting the text into chunks. Upgrade VieNeu to install the reader automatically.

```sh
pip install -U vieneu
```

```python
from vieneu import Vieneu

tts = Vieneu(mode="v3turbo")  # also works with v3nano and legacy text backends
wav = tts.infer(r"Ta có $12x$ và $\sin(x)$.", math_mode=True)
```

`math_mode` is disabled by default. It accepts `<math>…</math>`, `$…$`, `$$…$$`, `\(…\)` and `\[…\]`. Only marked spans are read; surrounding prose and emotion cues stay intact. Pass subtitle cue text rather than timestamps or a complete SRT file. Inline dollar signs must touch the formula. Prices such as `$50` can appear alongside formulas.

Fractions, roots, powers, subscripts, intervals, set operations, comparisons, sums, integrals, and `\sin`, `\cos`, `\tan`, `\log`, `\ln` are supported. Numbers share sea-g2p's Vietnamese number reader. `2x` becomes “hai ích” and `ab` becomes “a bê”; explicit `*`, `\times` and `\cdot` retain “nhân”. Use braces for multi-digit exponents and bounds, for example `x^{12}`. Integrals require an explicit differential, such as `\int_a^b f(x)\,dx`.

Unsupported commands, malformed formulas, or expressions exceeding the parser's size, token, or nesting limits raise `sea_g2p.MathTextError` (a `ValueError`). Single inference and streaming validate the whole text before synthesis. Batch inference validates all texts first, so a bad later item cannot produce a partial batch. Remote asynchronous methods follow the same rule.
