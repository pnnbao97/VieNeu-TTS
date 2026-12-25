"""
Phonemization module for VieNeu-TTS.
Delegates all normalization and G2P logic to the sea-g2p library,
which provides a unified, tested, and maintained Vietnamese G2P pipeline.
"""

import functools
import logging
import re
import unicodedata
from collections import OrderedDict
from typing import Mapping, Optional
from sea_g2p import SEAPipeline, G2P, Normalizer, punc_norm
from vieneu_utils.en_codeswitch import merge_phoneme_dict, preprocess_en_codeswitch

logger = logging.getLogger("Vieneu.Phonemizer")


def prepare_math_text(text: str) -> str:
    """Delegate explicit formula reading to sea-g2p, before chunking."""
    try:
        from sea_g2p import normalize_math_text
    except ImportError as exc:
        raise ImportError(
            "math_mode=True requires sea-g2p>=0.13.0. "
            "Run `pip install -U sea-g2p` to upgrade."
        ) from exc

    return normalize_math_text(text)


# Tách đoạn theo newline — dùng để normalize theo từng đoạn (ranh giới tự nhiên)
# trước khi chia chunk, giữ input cho regex backtracking ở mức an toàn.
RE_NEWLINE_SPLIT = re.compile(r"[\r\n]+")

# ---------------------------------------------------------------------------
# Inline non-verbal cues (emotion tokens) — v3 Turbo emotion checkpoint
# ---------------------------------------------------------------------------
# The emotion checkpoint was trained with three non-verbal cues embedded directly
# in the PHONEME stream as special tokens. In the *text* they appear as bracketed
# tags; phonemization must leave them as the matching <|emotion_k|> token instead
# of spelling the bracketed words out. The mapping + spacing reproduce the
# training data (cột `phones`) EXACTLY.
#
#   [chuckle]      / [cười]       -> <|emotion_1|>  (cười)
#   [sigh]         / [thở dài]    -> <|emotion_2|>  (thở dài)
#   [clear throat] / [hắng giọng] -> <|emotion_3|>  (hắng giọng)
_EMOTION_TAG_TO_K = {
    "chuckle": 1, "cười": 1, "cuoi": 1,
    "sigh": 2, "thở dài": 2, "tho dai": 2,
    "clear throat": 3, "hắng giọng": 3, "hang giong": 3,
}
# Split on a [bracketed tag] or an already-resolved <|emotion_k|> token.
_EMOTION_SPLIT_RE = re.compile(r"(\[[^\]]+\]|<\|emotion_\d+\|>)")
# Punctuation that stays attached to the preceding emotion token (no space),
# mirroring the training phones, e.g. "... <|emotion_2|>. ...".
_ATTACHING_PUNCT = set(".,!?;:…)]}\"'’”")


def _emotion_tag_token(tag: str) -> Optional[str]:
    """Map a raw ``[tag]`` / ``<|emotion_k|>`` string to its ``<|emotion_k|>`` form.

    Returns ``None`` for an unrecognized bracketed span (caller phonemizes it as
    ordinary text).
    """
    t = tag.strip()
    if t.startswith("<|"):
        return t  # already an explicit emotion token — pass through unchanged
    inner = t[1:-1].strip().lower()  # drop the surrounding [ ]
    k = _EMOTION_TAG_TO_K.get(inner)
    return f"<|emotion_{k}|>" if k is not None else None

# ---------------------------------------------------------------------------
# Always-punc_norm normalizer wrapper
# ---------------------------------------------------------------------------
# VieNeu-TTS LUÔN bật punc_norm (sea-g2p >= 0.7.6): câu ngắn (<5 từ) ép dấu cuối
# về ".", câu dài thiếu dấu kết thúc thì thêm ".". Dùng wrapper này thay cho
# sea_g2p.Normalizer ở mọi nơi để không phải truyền punc_norm=True rải rác và để
# bảo đảm hành vi "luôn luôn" kể cả ở các call-site tương lai.
class PuncNormalizer:
    """``sea_g2p.Normalizer`` with punc_norm on by default.

    ``overrides`` (optional) is passed straight to ``sea_g2p.Normalizer`` (sea-g2p >= 0.12):
    ``{token: reading}``, matching whole tokens only, case-sensitive.
    """

    def __init__(
        self, lang: str = "vi", overrides: Optional[Mapping[str, str]] = None, en_codeswitch: bool = True
    ) -> None:
        self._n = Normalizer(lang=lang, overrides=dict(overrides)) if overrides else Normalizer(lang=lang)
        self._en_codeswitch = en_codeswitch and lang == "vi"
        self._override_keys = (
            frozenset(k for k in overrides if isinstance(k, str)) if overrides else frozenset()
        )

    def _pre(self, text):
        if not self._en_codeswitch:
            return text
        if isinstance(text, list):
            return [preprocess_en_codeswitch(t, skip_tokens=self._override_keys) for t in text]
        return preprocess_en_codeswitch(text, skip_tokens=self._override_keys)

    def normalize(self, text, punc_norm: bool = True):
        return self._n.normalize(self._pre(text), punc_norm=punc_norm)

    def normalize_batch(self, texts, punc_norm: bool = True):
        return self._n.normalize_batch(self._pre(texts), punc_norm=punc_norm)


# ---------------------------------------------------------------------------
# Shared singletons (instantiation is lazy-safe and thread-safe via GIL)
# ---------------------------------------------------------------------------
_pipeline: SEAPipeline = None
_g2p: G2P = None
_normalizer: PuncNormalizer = None

def _get_pipeline() -> SEAPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = SEAPipeline(lang="vi")
    return _pipeline

def _get_g2p() -> G2P:
    global _g2p
    if _g2p is None:
        _g2p = G2P(lang="vi")
    return _g2p

# One normalizer per ``text_overrides`` set (sea-g2p takes overrides at construction).
# Keep the few most recent ones, so a caller passing the same dict every time does not
# rebuild it, while a caller changing the dict on every call cannot grow the cache.
_OVERRIDE_NORMALIZERS: "OrderedDict[tuple, PuncNormalizer]" = OrderedDict()
_MAX_OVERRIDE_NORMALIZERS = 8


def _get_normalizer(text_overrides: Optional[Mapping[str, str]] = None) -> PuncNormalizer:
    """The shared normalizer, or with ``text_overrides`` the one built for that set."""
    global _normalizer
    if not text_overrides:
        if _normalizer is None:
            _normalizer = PuncNormalizer()
        return _normalizer
    try:
        key = tuple(sorted(text_overrides.items()))
    except TypeError:  # keys that cannot be sorted: let sea-g2p raise a clear error
        return PuncNormalizer(overrides=text_overrides)
    norm = _OVERRIDE_NORMALIZERS.get(key)
    if norm is None:
        norm = PuncNormalizer(overrides=text_overrides)  # sea-g2p checks types and empty keys
        _OVERRIDE_NORMALIZERS[key] = norm
        if len(_OVERRIDE_NORMALIZERS) > _MAX_OVERRIDE_NORMALIZERS:
            _OVERRIDE_NORMALIZERS.popitem(last=False)
    else:
        _OVERRIDE_NORMALIZERS.move_to_end(key)
    return norm

# ---------------------------------------------------------------------------
# Public API  (same signatures as before — callers don't need to change)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1024)
def _phonemize_cached(text: str, punc_norm: bool = True) -> str:
    """Cached single-text phonemization (normalize + G2P), punc_norm bật mặc định."""
    normalized = _get_normalizer().normalize(text, punc_norm=punc_norm)
    return _g2p_with_overrides(normalized, _get_default_phoneme_dict())


def phonemize_text(text: str) -> str:
    """Normalize and phonemize a single Vietnamese/bilingual text string."""
    return _phonemize_cached(text)


# ---------------------------------------------------------------------------
# User phoneme overrides (phoneme_dict)
# ---------------------------------------------------------------------------
# sea-g2p's G2P.phonemize_batch accepts phoneme_dict but has ignored it since
# its Rust port (sea-g2p e1a88c4), so overrides are spliced in here instead:
# words matching a key (whole word, case-insensitive, NFC; keys are matched
# against the NORMALIZED text) get the user's phonemes, every other span goes
# through sea-g2p unchanged. <en>…</en> spans from the normalizer are left alone.
def _compile_entries(raw_dict: Mapping[str, str]):
    entries = {}
    for k, v in raw_dict.items():
        key = " ".join(unicodedata.normalize("NFC", k).lower().split())
        if key and v.strip():
            entries[key] = v.strip()
    if not entries:
        return None
    keys = sorted(entries, key=len, reverse=True)  # longest first: "chánh niệm" before "chánh"
    alts = "|".join(r"\s+".join(map(re.escape, k.split())) for k in keys)
    # "word'word" is one token for sea-g2p, so "google" must not match in "Google's".
    pattern = rf"(<en>.*?</en>)|(?<!\w)(?<!\w['’])({alts})(?!['’]?\w)"
    return re.compile(pattern, re.IGNORECASE), entries


_default_phoneme_dict_compiled = None


def _get_default_phoneme_dict():
    global _default_phoneme_dict_compiled
    if _default_phoneme_dict_compiled is None:
        _default_phoneme_dict_compiled = _compile_entries(merge_phoneme_dict())
    return _default_phoneme_dict_compiled


def _compile_phoneme_dict(phoneme_dict: Optional[dict]):
    """``{word: phonemes}`` -> ``(pattern, {normalized_key: phonemes})`` or ``None``."""
    if not phoneme_dict:
        return None
    has_user_entry = any(
        " ".join(unicodedata.normalize("NFC", k).lower().split()) and v.strip()
        for k, v in phoneme_dict.items()
    )
    if not has_user_entry:
        return None
    return _compile_entries(merge_phoneme_dict(phoneme_dict))


def _g2p_with_overrides(text: str, compiled, punc_norm_: bool = False) -> str:
    """G2P an already-normalized ``text``, splicing user phonemes for dict words."""
    pattern, entries = compiled
    text = unicodedata.normalize("NFC", text)
    if punc_norm_:
        text = punc_norm(text)  # same as G2P(punc_norm=True), applied before splitting
    pieces, pos = [], 0  # (is_override, text_or_phonemes)
    for m in pattern.finditer(text):
        # <en>…</en>, or an IGNORECASE-only match such as "İ" for key "i": leave to sea-g2p
        ph = m.group(2) and entries.get(" ".join(m.group(2).lower().split()))
        if not ph:
            continue
        pieces.append((False, text[pos:m.start()]))
        pieces.append((True, ph))
        pos = m.end()
    pieces.append((False, text[pos:]))
    spans = [p for is_ov, p in pieces if not is_ov and p.strip()]
    phoned = iter(_get_g2p().phonemize_batch(spans, punc_norm=False) if spans else [])
    out = ""
    for is_ov, p in pieces:
        ph = p if is_ov else (next(phoned) if p.strip() else "")
        if not ph:
            continue
        if not out:
            out = ph
        elif ph[0] in _ATTACHING_PUNCT:
            out += ph  # "XXX" + ", nˈiɛ6m." -> "XXX, nˈiɛ6m." (sea-g2p spacing)
        else:
            out += " " + ph
    return out


def _phonemize_one(text: str, punc_norm_: bool, compiled) -> str:
    """Normalize + G2P one text; identical to ``_phonemize_cached`` when ``compiled`` is None."""
    if compiled is None:  # same call forms as before -> shares lru_cache entries
        return _phonemize_cached(text) if punc_norm_ else _phonemize_cached(text, punc_norm=False)
    return _g2p_with_overrides(_get_normalizer().normalize(text, punc_norm=punc_norm_), compiled)


# Chốt dấu câu cuối cho MỘT chunk = đúng quy tắc punc_norm của sea-g2p (single
# source of truth, không tự viết lại): câu < 5 từ ép về một ".", câu dài thêm
# "." nếu chưa kết thúc bằng , . ! ?. Áp dụng đồng nhất cho chunk text & phoneme
# (kể cả chunk kết thúc bằng emotion token "<|emotion_k|>" -> "<|emotion_k|>.").


def phonemize_text_with_emotions(text: str, *, phoneme_dict: Optional[dict] = None) -> str:
    """Phonemize ``text`` while preserving inline non-verbal cues as emotion tokens.

    Same as :func:`phonemize_text`, but inline cues ``[cười]``/``[thở dài]``/
    ``[hắng giọng]`` (or the English ``[chuckle]``/``[sigh]``/``[clear throat]``,
    or an explicit ``<|emotion_k|>``) are kept as ``<|emotion_1|>``/``<|emotion_2|>``/
    ``<|emotion_3|>`` in the phoneme stream instead of being spelled out. Used by the
    v3 Turbo emotion checkpoint. Spacing matches the training data exactly: one
    space before the token, with following punctuation attached.

    ``phoneme_dict`` (optional) maps words to phonemes that replace sea-g2p's
    output, e.g. ``{"chánh": "tʃˈeɜɲ"}``. Keys are whole words (or space-separated
    phrases) matched case-insensitively against the normalized text; values are
    inserted verbatim. ``None``/``{}`` gives exactly the default output.
    """
    compiled = _compile_phoneme_dict(phoneme_dict)
    if "[" not in text and "<|emotion_" not in text:
        return _phonemize_one(text, True, compiled)  # fast path: no cues (cached w/o dict)
    out = ""
    for i, part in enumerate(_EMOTION_SPLIT_RE.split(text)):
        token = _emotion_tag_token(part) if i % 2 == 1 else None
        if token is not None:
            out = (out + " " + token) if out else token
            continue
        # Fragment giữa các emotion token: KHÔNG ép punc_norm để tránh chèn "."
        # vào giữa câu — giữ đúng spacing/format khớp dữ liệu train của checkpoint
        # emotion. (Toàn chunk đã được split sentence-aware trước đó.)
        ph = _phonemize_one(part, False, compiled) if part and part.strip() else ""
        if not ph:
            continue
        if not out:
            out = ph
        elif ph[0] in _ATTACHING_PUNCT:
            out += ph          # punctuation attaches to the previous token/phones
        else:
            out += " " + ph
    # Chốt dấu cuối ở mức cả chunk (fragment bên trong đã punc_norm=False).
    return punc_norm(out)


def phonemize_batch(
    texts: list[str],
    skip_normalize: bool = False,
    phoneme_dict: dict = None,
    **kwargs,
) -> list[str]:
    """
    Phonemize multiple texts with bilingual support.

    Args:
        texts:          List of input strings.
        skip_normalize: If True, assume the texts are already normalized
                        (i.e. only run G2P, not the normalizer).
        phoneme_dict:   Optional custom {word: phoneme} dict that overrides
                        the built-in dictionary for specific words (whole-word,
                        case-insensitive, matched after normalization; see
                        :func:`phonemize_text_with_emotions`).
    """
    if not texts:
        return []

    g2p = _get_g2p()
    compiled = _compile_phoneme_dict(phoneme_dict)

    # punc_norm LUÔN bật ở tầng G2P: kể cả text đã normalize sẵn (skip_normalize)
    # hay thiếu dấu câu, chuỗi phones vẫn kết thúc bằng "." hợp lệ.
    if not skip_normalize:
        # Full pipeline: normalize (punc_norm) then G2P (punc_norm)
        normalizer = _get_normalizer()
        texts = [normalizer.normalize(t) for t in texts]
    active = compiled if compiled is not None else _get_default_phoneme_dict()
    if active is None:
        return g2p.phonemize_batch(texts, punc_norm=True)
    return [_g2p_with_overrides(t, active, punc_norm_=True) for t in texts]


def phonemize_with_dict(
    text: str,
    phoneme_dict: dict = None,
    skip_normalize: bool = False,
) -> str:
    """
    Phonemize a single text, optionally with a custom word→phoneme mapping.

    When phoneme_dict is None and skip_normalize is False, the result is
    cached via lru_cache for performance.
    """
    if phoneme_dict is not None:
        # Custom dict supplied — skip cache to avoid cross-contamination
        return phonemize_batch(
            [text], skip_normalize=skip_normalize, phoneme_dict=phoneme_dict
        )[0]
    if skip_normalize:
        # punc_norm vẫn bật ở tầng G2P dù text đã normalize sẵn.
        default_dict = _get_default_phoneme_dict()
        if default_dict is not None:
            return _g2p_with_overrides(text, default_dict, punc_norm_=True)
        return _get_g2p().phonemize_batch([text], punc_norm=True)[0]
    return _phonemize_cached(text)


def _normalize_sentence_keep_cues(sentence: str, normalizer) -> str:
    """Normalize MỘT câu, giữ nguyên inline emotion cue thành ``<|emotion_k|>``."""
    if "[" not in sentence and "<|emotion_" not in sentence:
        return normalizer.normalize(sentence, punc_norm=False)
    parts = []
    for i, part in enumerate(_EMOTION_SPLIT_RE.split(sentence)):
        if i % 2 == 1:                       # emotion tag
            tok = _emotion_tag_token(part)
            parts.append(tok if tok is not None else part)
        elif part.strip():
            parts.append(normalizer.normalize(part, punc_norm=False))
    return " ".join(p for p in parts if p)


def _normalized_sentences_by_para(
    text: str,
    skip_normalize: bool = False,
    keep_cues: bool = False,
    text_overrides: Optional[Mapping[str, str]] = None,
) -> list[list[str]]:
    """Text thô -> list ĐOẠN, mỗi đoạn là list CÂU đã normalize.

    Thứ tự CỐ Ý là *tách câu trước, normalize sau*: normalizer xoá sạch dấu ngoặc
    (``"…"``/``(…)`` -> ``,``) nên nếu tách câu sau normalize thì dấu ``?`` trong
    câu trích dẫn bị nhầm là kết câu, đẻ ra mảnh vụn kiểu ``", đúng không anh?"``.
    Độ dài để đóng gói chunk vẫn được đo SAU normalize (ở
    :func:`~vieneu_utils.core_utils.pack_sentences_into_chunks`), nên chunk không
    phình khi normalizer nở text ("100$" -> "một trăm u s d").

    ``punc_norm`` KHÔNG bật ở tầng câu: luật "câu < 5 từ ép dấu cuối về ``.``" sẽ
    biến "Thế à?" thành "thế à." ngay giữa chunk, mất ngữ điệu hỏi. Dấu câu cuối
    chỉ được chốt một lần ở tầng CHUNK.

    ``text_overrides`` is applied here, at the FIRST normalization: after this step the
    original token (e.g. ``BTC``) has become words, so later stages never see it.
    """
    from vieneu_utils.core_utils import split_into_sentences

    paragraphs = [p for p in RE_NEWLINE_SPLIT.split(text) if p.strip()]
    if not paragraphs:
        return []

    normalizer = None if skip_normalize else _get_normalizer(text_overrides)
    out: list[list[str]] = []
    for para in paragraphs:
        sentences = split_into_sentences(para)
        if not sentences:
            continue
        if skip_normalize:
            out.append(sentences)
        elif keep_cues:
            out.append([_normalize_sentence_keep_cues(s, normalizer) for s in sentences])
        else:
            out.append(normalizer.normalize_batch(sentences, punc_norm=False))
    return out


def normalize_to_chunks(
    text: str,
    max_chars: int = 256,
    skip_normalize: bool = False,
) -> list[str]:
    """Split text thành chunks <= max_chars, cắt ở ranh giới CÂU.

    Tách câu trên text THÔ (nhận biết ngoặc/trích dẫn) -> normalize từng câu ->
    đóng gói theo độ dài ĐÃ chuẩn hoá -> chốt dấu câu cuối mỗi chunk. Xem
    :func:`_normalized_sentences_by_para` để biết vì sao thứ tự phải là vậy.

    Normalize theo từng câu cũng giữ input cho bộ regex backtracking của
    normalizer ở mức an toàn với văn bản cỡ DOCX.
    """
    from vieneu_utils.core_utils import pack_sentences_into_chunks

    if not text:
        return []

    chunks: list[str] = []
    for sentences in _normalized_sentences_by_para(text, skip_normalize=skip_normalize):
        chunks.extend(pack_sentences_into_chunks(sentences, max_chars=max_chars))
    return [punc_norm(c) for c in chunks]


def normalize_to_chunks_v3(
    text: str, max_chars: int = 256, min_chunk_chars: int = 20,
    text_overrides: Optional[Mapping[str, str]] = None,
) -> list[str]:
    """Chia chunk cho đường v3 GIỐNG HỆT v2-gpu: cắt theo độ dài TEXT ĐÃ normalize.

    Đường v3 trước đây cắt ở tầng PHONEME (``chunk_phonemes``), mà phoneme dài hơn
    text ~1.2-1.4x nên cùng ``max_chars`` lại cắt vụn hơn v2-gpu. Hàm này cắt theo
    text-length như ``normalize_to_chunks`` (v2-gpu) để số chunk khớp nhau, ĐỒNG
    THỜI giữ inline emotion cue (``[cười]``/``<|emotion_k|>`` -> ``<|emotion_k|>``)
    mà ``normalize_to_chunks`` thường sẽ nuốt mất (dấu ``[...]`` bị xoá khi normalize).

    Chunk ngắn hơn ``min_chunk_chars`` được gộp vào chunk kề (xem
    :func:`_merge_short_chunks`) — chunk 1-2 từ đứng riêng làm model AR dễ ảo giác.

    Trả về list TEXT chunk (mỗi chunk có thể chứa ``<|emotion_k|>``); caller
    phonemize từng chunk bằng :func:`phonemize_text_with_emotions`.
    """
    return normalize_to_chunks_v3_with_gaps(
        text, max_chars=max_chars, min_chunk_chars=min_chunk_chars,
        text_overrides=text_overrides,
    )[0]


_EMOTION_TOKEN_RE = re.compile(r"<\|emotion_\d+\|>")


def _effective_len(chunk: str) -> int:
    """Độ dài "đọc được" của chunk: emotion token chiếm ký tự nhưng không phải chữ."""
    return len(_EMOTION_TOKEN_RE.sub("", chunk).strip())


def _merge_short_chunks(
    chunks: list[str], gaps: list[str], min_chars: int
) -> tuple[list[str], list[str]]:
    """Gộp chunk ngắn hơn ``min_chars`` vào chunk kề, cập nhật ``gaps`` tương ứng.

    Chunk 1-2 từ (thường là dòng tiêu đề/thoại cụt sau khi tách theo newline) đứng
    một mình làm model AR thiếu điều kiện text, stop token bắn trượt -> ảo giác.
    Gộp ưu tiên: ranh giới KHÔNG phải ngắt đoạn trước, rồi hàng xóm ngắn hơn, rồi
    bên phải (tiêu đề dính vào nội dung theo sau nghe tự nhiên hơn). Khi buộc phải
    gộp xuyên ngắt đoạn, khoảng nghỉ ``para`` 0.35s của ranh giới đó nhường chỗ cho
    ngắt câu do dấu chấm quyết định — đánh đổi có chủ đích để tránh ảo giác.

    Chunk gộp có thể vượt ``max_chars`` tối đa ``min_chars + 1`` ký tự. Chunk đơn
    độc (toàn văn bản quá ngắn) giữ nguyên — trần frame theo phoneme lo phần đó.
    """
    while len(chunks) > 1:
        short = [i for i, c in enumerate(chunks) if _effective_len(c) < min_chars]
        if not short:
            break
        i = min(short, key=lambda k: _effective_len(chunks[k]))
        sides = []                                   # (ưu_tiên, side)
        if i < len(chunks) - 1:
            sides.append(((gaps[i] != "para", -len(chunks[i + 1])), "R"))
        if i > 0:
            sides.append(((gaps[i - 1] != "para", -len(chunks[i - 1])), "L"))
        side = max(sides, key=lambda t: t[0])[1]     # hoà -> "R" (đứng trước)
        if side == "R":
            chunks[i] = chunks[i] + " " + chunks.pop(i + 1)
            gaps.pop(i)
        else:
            chunks[i - 1] = chunks[i - 1] + " " + chunks.pop(i)
            gaps.pop(i - 1)
    return chunks, gaps


def normalize_to_chunks_v3_with_gaps(
    text: str, max_chars: int = 256, min_chunk_chars: int = 20,
    text_overrides: Optional[Mapping[str, str]] = None,
) -> tuple[list[str], list[str]]:
    """Như :func:`normalize_to_chunks_v3` nhưng trả kèm loại ranh giới GIỮA các
    chunk để ghép audio nghỉ dài/ngắn theo ngữ cảnh.

    Trả về ``(chunks, gaps)`` với ``gaps[i] in {"para","sentence","minor"}`` là
    ranh giới giữa ``chunks[i]`` và ``chunks[i+1]`` (``len(gaps) == len(chunks)-1``).
    Dùng với :func:`vieneu_utils.core_utils.gaps_to_silence` +
    ``join_audio_chunks(..., silence_ps=...)``.

    Ranh giới ``sentence``/``minor`` được phân loại LẠI trên chunk ĐÃ ``punc_norm``
    (punc_norm có thể ép dấu cuối cho câu ngắn) để khớp intonation audio thật;
    ``para`` (ngắt đoạn) giữ nguyên — kể cả trên đường có emotion cue.

    ``text_overrides`` (optional): ``{token: reading}`` passed to sea-g2p's ``overrides``,
    e.g. ``{"BTC": "bitcoin", "đ/c": "đồng chí"}``. Whole tokens only, case-sensitive;
    ``None``/``{}`` gives exactly the default output.
    """
    from vieneu_utils.core_utils import pack_sentences_into_chunks, _classify_gap

    if not text:
        return [], []

    keep_cues = "[" in text or "<|emotion_" in text
    chunks: list[str] = []
    gaps: list[str] = []
    for sentences in _normalized_sentences_by_para(
        text, keep_cues=keep_cues, text_overrides=text_overrides
    ):
        para_chunks = pack_sentences_into_chunks(sentences, max_chars=max_chars)
        if not para_chunks:
            continue
        if chunks:                   # ranh giới với đoạn TRƯỚC đó là ngắt đoạn
            gaps.append("para")
        for j, ch in enumerate(para_chunks):
            if j > 0:                # ranh giới trong CÙNG đoạn: phân loại lại sau
                gaps.append("sentence")
            chunks.append(ch)

    chunks = [punc_norm(c) for c in chunks]
    gaps = [g if g == "para" else _classify_gap(chunks[i]) for i, g in enumerate(gaps)]
    # Gộp SAU punc_norm: từng mảnh đã chốt dấu câu cuối nên text gộp giữ nguyên
    # ngữ điệu ("Chương một. Nội dung..."); gap của các ranh giới còn lại không đổi.
    return _merge_short_chunks(chunks, gaps, min_chunk_chars)


def phonemize_to_chunks(
    text: str,
    max_chars: int = 256,
    min_chunk_size: int = 10,
    source_max_chars: Optional[int] = None,
    skip_normalize: bool = False,
    phoneme_dict: dict = None,
):
    """
    Convert long raw text into bounded phoneme chunks.

    Thứ tự (chia chunk SAU normalize): normalize theo từng ĐOẠN (punc_norm=True)
    -> phonemize -> split ở tầng PHONEME (``split_into_chunks_v2``). Vì chunk
    được cắt sau khi đã normalize + phonemize nên độ dài chunk phản ánh đúng
    chuỗi phoneme thật và luôn <= ``max_chars`` (không bị phình như khi cắt trước
    norm). Mỗi chunk luôn có dấu câu kết thúc hợp lệ.

    Normalize theo đoạn (tách newline) giữ input cho bộ regex backtracking ở mức
    an toàn với văn bản cỡ lớn. ``source_max_chars`` được giữ cho tương thích chữ
    ký nhưng không còn dùng (việc cắt theo độ dài giờ làm ở tầng phoneme).
    """
    from vieneu_utils.core_utils import split_into_chunks_v2

    if not text:
        return []

    if skip_normalize:
        normalized_units = [text]
    else:
        normalizer = _get_normalizer()
        paragraphs = [p for p in RE_NEWLINE_SPLIT.split(text) if p.strip()] or [text]
        normalized_units = normalizer.normalize_batch(paragraphs, punc_norm=True)

    phonemes = phonemize_batch(
        normalized_units,
        skip_normalize=True,
        phoneme_dict=phoneme_dict,
    )

    phone_chunks = []
    for chunk_phonemes in phonemes:
        phone_chunks.extend(
            split_into_chunks_v2(
                chunk_phonemes,
                max_chunk_size=max_chars,
                min_chunk_size=min_chunk_size,
            )
        )
    return phone_chunks


# ---------------------------------------------------------------------------
# CLI helper (python -m vieneu_utils.phonemize_text "some text")
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    test_text = (
        " ".join(sys.argv[1:])
        if len(sys.argv) > 1
        else "Giá SP500 hôm nay là 4.200,5 điểm."
    )
    print(f"Output: {phonemize_text(test_text)}")