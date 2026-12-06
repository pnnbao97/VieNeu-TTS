# Vietnamese math reading

Issue [#178](https://github.com/pnnbao97/VieNeu-TTS/issues/178) reports mathematical
notation being lost or misread in educational subtitles. The optional math mode
turns explicitly marked formulas into Vietnamese **before** text normalization,
phonemization and chunking. It implements the preprocessing part of that request;
it does not add training data or fine-tune a checkpoint.

```python
from vieneu import Vieneu

tts = Vieneu(mode="v3turbo", device="cuda", backend="pytorch")
audio = tts.infer(
    r"Ta có <math>\frac{a+b}{c} \ge \sqrt{x}</math>.",
    math_mode=True,
)
tts.save(audio, "formula.wav")
```

`math_mode=True` is supported by v3 Turbo `infer`, `infer_batch` and
`infer_stream`, on both PyTorch and ONNX backends. It is disabled by default.
Accepted delimiters are `<math>…</math>`, `$…$`, `$$…$$`, `\(…\)` and `\[…\]`.
Use them around **each formula**, leaving surrounding prose and emotion cues
outside. Escaped dollar signs in prose are left alone. Bare, unmarked text is
unchanged, even when math mode is enabled.

For other SDK backends, preprocess text explicitly with
`vieneu_utils.math_text.normalize_math_text`. A single bare formula can be read
with `verbalize_math`:

```python
from vieneu_utils.math_text import verbalize_math

spoken = verbalize_math(r"\sqrt[3]{ABC}")
# căn bậc ba của a nhân bê nhân xê, hết căn
```

## Supported notation

| Notation | Reading policy |
| --- | --- |
| `\frac{a+b}{c}` | Explicit numerator and denominator, ending with “hết phân số” |
| `x^2`, `x³`, `x^{a+b}` | Square, cube or a spoken exponent; complex scripts retain grouping |
| `y_1`, `a_{i+1}` | Spoken subscript, with grouping for a compound index |
| `\sqrt{x}`, `\sqrt[3]{ABC}`, `∛ABC` | Root degree, radicand and “hết căn” |
| `\sum_{i=1}^{n} a_i` | Lower/upper bounds, summand and “hết tổng” |
| `\int_a^b f(x)\,dx` | Bounds, integrand, variable and “hết tích phân” |
| `A\cap B`, `A∪B`, `x\in[0,2]` | Intersection, union and membership |
| `[0,2]`, `(0,2)`, `[0,2)`, `(0,2]` | Closed, open or half-open interval, with the closed side stated |
| `+`, `-`, `*`, `/`, `\times`, `\cdot` | Arithmetic operators; adjacent variables mean multiplication |
| `=`, `<`, `>`, `≤`, `≥`, `≠`, `≈`, `±` | Relations and plus/minus, including their supported LaTeX equivalents |
| `\alpha`, `\beta`, `\gamma`, `\theta`, `\pi`, `\infty` | Named constants, also accepting their listed Unicode forms |

Latin variables are spelled using fixed Vietnamese letter names. Calls such as
`f(x)`, `g(x)` and `h(x)` are read as functions. A comma inside parentheses or
square brackets denotes interval endpoints, **not coordinates**; use prose for
coordinate tuples. Decimal numbers use a dot, spoken as “phẩy”; fractional digits
are preserved, including trailing zeros. Larger integers are read by the normal
Vietnamese number normalizer. A Unicode radical covers the following contiguous
Latin variable or number run; braces or parentheses make longer radicands explicit.

Use braces for command arguments and compound scripts: `x^{12}`, not `x^12`.
Nested fractions, roots and scripts use audible scope markers to avoid losing
grouping. This is a small grammar, not a TeX engine: matrices, arbitrary macros,
environments, units and general functions such as `\sin` are not supported yet.

## Errors and limits

Unsupported commands, malformed groups, empty formulas, incomplete bounds and
unclosed math delimiters raise `MathTextError` (a `ValueError`). All marked spans
in an input, or all inputs in a batch, are checked before synthesis begins. This
also happens before the first streaming chunk is emitted. Symbols are not
silently discarded. Expressions are limited to 4096 input characters, 2048
tokens and 32 parser nesting levels; no expressions or TeX commands are executed.

For SRT, apply math mode to individual cue text after parsing the subtitle file.
Do not pass timestamps or an entire SRT file as a formula. Mathematical
pronunciation conventions and the synthesized audio still need review for the
intended curriculum and voice.
