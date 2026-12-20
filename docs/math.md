# Vietnamese math reading

Math reading is implemented in Rust in [sea-g2p](https://github.com/pnnbao97/sea-g2p), under `src/lang/vi/math.rs`. VieNeu only forwards the option before chunking, voice resolution, or generation. The locked version (0.9.1) works for ordinary speech. To try math mode before the [reader](https://github.com/pnnbao97/sea-g2p/pull/32) is released, install the companion build in your VieNeu environment with Rust available.

```sh
python -m pip install "sea-g2p @ git+https://github.com/kacytran1122/sea-g2p.git@7837fc53395b6d7c29c7e58995243b3203fb0468"
python -c "from sea_g2p import normalize_math_text"
```

```python
from vieneu import Vieneu

tts = Vieneu(mode="v3turbo")  # also works with v3nano and legacy text backends
wav = tts.infer(r"Ta có $12x$ và $\sin(x)$.", math_mode=True)
```

`math_mode` is disabled by default. It accepts `<math>…</math>`, `$…$`, `$$…$$`, `\(…\)` and `\[…\]`. Only marked spans are read; surrounding prose and emotion cues stay intact. Pass subtitle cue text rather than timestamps or a complete SRT file. In math mode, an unescaped dollar sign starts a formula.

Fractions, roots, powers, subscripts, intervals, set operations, comparisons, sums, integrals, and `\sin`, `\cos`, `\tan`, `\log`, `\ln` are supported. Numbers share sea-g2p's Vietnamese number reader. `2x` becomes “hai ích” and `ab` becomes “a bê”; explicit `*`, `\times` and `\cdot` retain “nhân”. Use braces for multi-digit exponents and bounds, for example `x^{12}`. Integrals require an explicit differential, such as `\int_a^b f(x)\,dx`.

Unsupported commands, malformed formulas, or expressions exceeding the parser's size, token, or nesting limits raise `sea_g2p.MathTextError` (a `ValueError`). Single inference and streaming validate the whole text before synthesis. Batch inference validates all texts first, so a bad later item cannot produce a partial batch. Remote asynchronous methods follow the same rule.
