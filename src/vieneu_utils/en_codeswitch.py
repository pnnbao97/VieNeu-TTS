"""English-in-Vietnamese code-switching preprocessing and IPA phoneme lexicon.

Complements sea-g2p's bilingual Rust front end at two levels without adding
external dependencies or breaking Vietnamese prosody:

1. Pre-normalization (``preprocess_en_codeswitch``): converts English tech/media
   acronyms, mixed CamelCase compounds, dot-JS frameworks, and all-caps English
   filenames into sea-g2p's native ``<en>...</en>`` spans or lowercase forms
   before sea-g2p's Vietnamese letter-speller turns them into awkward Vietnamese
   letter names (e.g. ``HTTPS`` -> ``hát tê tê phê ét``) or Vietnamese words
   (e.g. ``GUI`` -> ``ɣˈuj``).
2. Phoneme-level IPA overrides (``DEFAULT_EN_PHONEME_DICT``): supplies accurate
   English IPA for modern technical words whose sea-g2p OOV fallback produces
   unnatural phonemes (e.g. ``ONNX``, ``PyTorch``, ``Postgres``, ``Redis``).

All mappings are strictly public technical/everyday English terms. Pure
Vietnamese words and Vietnamese acronyms (UBND, BHXH, CCCD, VTV, BTC, etc.) are
never modified, and caller-supplied ``text_overrides`` and ``phoneme_dict``
always take precedence.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Mapping, Optional

# Protected spans that must be passed through untouched:
# - explicit <en>...</en> tags
# - resolved emotion tokens <|emotion_k|>
# - bracketed cues like [cười] / [chuckle]
# - math formulas $...$ / $$...$$
_PROTECTED_RE = re.compile(
    r"(<en>.*?</en>|<\|emotion_\d+\|>|\[[^\]]+\]|\$\$[^$]+\$\$|\$[^$\n]+\$)",
    re.DOTALL,
)

# 1. Dot-extension JavaScript framework names (e.g. Node.js -> node <en>j s</en>).
_DOT_JS_RE = re.compile(
    r"(?<!\w)(Node|Next|Vue|React|Nuxt|Express|Nest|Three|Alpine|Svelte)\.js(?!\w)",
    re.IGNORECASE,
)

# 2. Mixed CamelCase / compound English tech terms that sea-g2p splits into
# half-Vietnamese + half-English (e.g. VSCode -> "vê ét code", OAuth -> "ô auth").
# Keys are matched case-sensitively as whole tokens.
_COMPOUND_REWRITES: dict[str, str] = {
    "VSCode": "<en>v s</en> code",
    "OAuth": "<en>o</en> auth",
    "GraphQL": "graph <en>q l</en>",
    "gRPC": "<en>g r p c</en>",
    "FFmpeg": "ffmpeg",
    "NVMe": "<en>n v m e</en>",
    "PyTorch": "pytorch",
    "PyPI": "pypi",
    "PostgreSQL": "postgresql",
    "SQLite": "sqlite",
    "WebGL": "web <en>g l</en>",
    "OpenGL": "open <en>g l</en>",
    "LoRA": "lora",
    "UTF-8": "<en>u t f</en> 8",
    "UTF-16": "<en>u t f</en> 16",
    "UTF-32": "<en>u t f</en> 32",
    # Pronounced tech acronyms routed to lowercase so DEFAULT_EN_PHONEME_DICT
    # provides clean single-word IPA instead of Vietnamese letter spelling.
    "YAML": "yaml",
    "TOML": "toml",
    "FLAC": "flac",
    "ONNX": "onnx",
    "CUDA": "cuda",
    "JSON": "json",
    # All-caps English filenames/keywords that sea-g2p otherwise spells out
    # letter-by-letter in Vietnamese (e.g. README -> "rờ e a đê mờ e").
    "README": "read me",
    "CHANGELOG": "change log",
    "LICENSE": "license",
    "DOCKERFILE": "docker file",
    "MAKEFILE": "make file",
    "TODO": "to do",
}

# 3. English X2Y acronyms (matching sea-g2p's own B2B -> '<en>b</en> two <en>b</en>').
_X2Y_ACRONYMS: frozenset[str] = frozenset({
    "B2C", "C2C", "D2C", "E2E", "G2P", "I2V", "T2V", "T2I",
    "V2V", "P2P", "A2A", "O2O", "S2T", "T2S",
})

# 4. Uppercase English tech/media/business initialisms that sea-g2p currently
# falls back to Vietnamese letter names (e.g. HTTPS -> "hát tê tê phê ét") or
# misreads as Vietnamese words (e.g. GUI -> "ɣˈuj").
# Strictly case-sensitive uppercase so lowercase Vietnamese words are untouched.
_EN_INITIALISMS: frozenset[str] = frozenset({
    # Networking & security
    "HTTPS", "SSH", "TLS", "TCP", "UDP", "URL", "URI", "CORS", "CSRF",
    "XSS", "CDN", "JWT", "RPC", "SSO", "MFA", "OTP", "IAM", "VPC", "NAT",
    # Engineering & architecture
    "CLI", "IDE", "GUI", "CRUD", "ORM", "MCP", "PWA", "SSR", "CSR", "WASM",
    "PR", "QA", "QC", "RFC", "MVP", "POC", "PRD", "SLA", "SLO", "SLI",
    "TTY", "IPC", "BIOS", "UEFI", "RAID", "NAS", "GGUF",
    # Media, audio & formats
    "CSV", "SVG", "PNG", "JPG", "WAV", "PDF", "AAC", "HDR", "SDR",
    "DPI", "PPI", "BPM", "LUFS",
    # Business & marketing
    "ROI", "CTA",
})

# Build one combined token rewrite table and precompiled regex for speed.
_TOKEN_REWRITES: dict[str, str] = {}
_TOKEN_REWRITES.update(_COMPOUND_REWRITES)
for _acr in _X2Y_ACRONYMS:
    _TOKEN_REWRITES[_acr] = f"<en>{_acr[0].lower()}</en> two <en>{_acr[2].lower()}</en>"
for _init in _EN_INITIALISMS:
    _letters = " ".join(_init.lower())
    _TOKEN_REWRITES[_init] = f"<en>{_letters}</en>"

_SORTED_TOKENS = sorted(_TOKEN_REWRITES, key=len, reverse=True)
_TOKEN_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(k) for k in _SORTED_TOKENS) + r")(?!\w)"
)

# Built-in IPA overrides for modern English/tech words whose sea-g2p OOV
# fallback yields unnatural phonemes. Matched case-insensitively on whole words
# after normalization; user-supplied phoneme_dict entries always take precedence.
DEFAULT_EN_PHONEME_DICT: dict[str, str] = {
    "onnx": "ˈɑːnɪks",
    "pytorch": "pˈaɪtɔːɹtʃ",
    "pypi": "pˈaɪpaɪ",
    "postgres": "pˈoʊstɡɹɛs",
    "postgresql": "pˈoʊstɡɹɛs ˈɛs kjˈuː ˈɛl",
    "redis": "ɹˈɛdɪs",
    "pytest": "pˈaɪtɛst",
    "vlogger": "vlˈɑːɡɚ",
    "yaml": "jˈæməl",
    "toml": "tˈɑːməl",
    "flac": "flˈæk",
    "cuda": "kjˈuːdə",
    "lora": "lˈɔːɹə",
    "json": "dʒˈeɪsən",
    "sqlite": "ˈɛs kjˈuː lˈaɪt",
}


def _rewrite_plain_span(span: str, skip: frozenset[str]) -> str:
    """Apply English code-switching rewrites to a non-protected text span."""
    if not span:
        return span

    def _dot_js_sub(m: re.Match) -> str:
        raw = m.group(0)
        if raw in skip:
            return raw
        return f"{m.group(1).lower()} <en>j s</en>"

    out = _DOT_JS_RE.sub(_dot_js_sub, span)

    def _tok_sub(m: re.Match) -> str:
        tok = m.group(0)
        if tok in skip:
            return tok
        return _TOKEN_REWRITES[tok]

    return _TOKEN_RE.sub(_tok_sub, out)


def preprocess_en_codeswitch(
    text: str,
    *,
    skip_tokens: Optional[Iterable[str]] = None,
) -> str:
    """Preprocess English tech/media acronyms and compounds before sea-g2p normalization.

    Protected spans (``<en>...</en>``, ``<|emotion_k|>``, ``[...]``, and ``$...$``
    math formulas) are preserved verbatim. Any token present in ``skip_tokens``
    (such as keys from ``text_overrides``) is left untouched so caller overrides
    always win.
    """
    if not text:
        return text
    if not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in text):
        return text
    skip = (
        frozenset(unicodedata.normalize("NFC", t) for t in skip_tokens if isinstance(t, str))
        if skip_tokens
        else frozenset()
    )
    parts = _PROTECTED_RE.split(text)
    if len(parts) == 1:
        return _rewrite_plain_span(text, skip)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(part)
        else:
            out.append(_rewrite_plain_span(part, skip))
    return "".join(out)


def merge_phoneme_dict(
    user_dict: Optional[Mapping[str, str]] = None,
    *,
    include_defaults: bool = True,
) -> dict[str, str]:
    """Merge ``DEFAULT_EN_PHONEME_DICT`` with optional caller ``user_dict``.

    Caller entries always take precedence over built-in defaults (case-insensitive).
    """
    merged: dict[str, str] = dict(DEFAULT_EN_PHONEME_DICT) if include_defaults else {}
    if user_dict:
        user_lower = {
            " ".join(unicodedata.normalize("NFC", k).lower().split())
            for k in user_dict
        }
        for dk in list(merged):
            if dk in user_lower:
                del merged[dk]
        merged.update(user_dict)
    return merged
