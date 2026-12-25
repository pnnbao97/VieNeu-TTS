"""Tests for English-in-Vietnamese code-switching preprocessing and IPA lexicon."""

import pytest

from vieneu_utils.en_codeswitch import (
    DEFAULT_EN_PHONEME_DICT,
    merge_phoneme_dict,
    preprocess_en_codeswitch,
)
from vieneu_utils.phonemize_text import (
    PuncNormalizer,
    normalize_to_chunks_v3,
    phonemize_batch,
    phonemize_text,
    phonemize_text_with_emotions,
    phonemize_with_dict,
)


@pytest.mark.parametrize(
    "raw, expected_sub",
    [
        ("Dùng HTTPS và TLS an toàn.", "ˈeɪtʃ tˈiː tˈiː pˈiː ˈɛs"),
        ("Dùng HTTPS và TLS an toàn.", "tˈiː ˈɛl ˈɛs"),
        ("Kết nối SSH qua URL mới.", "ˈɛs ˈɛs ˈeɪtʃ"),
        ("Kết nối SSH qua URL mới.", "jˈuː ˈɑːɹ ˈɛl"),
        ("Mở VSCode, chạy CLI, tạo PR và nhờ QA review.", "vˈiː ˈɛs kˈoʊd"),
        ("Mở VSCode, chạy CLI, tạo PR và nhờ QA review.", "sˈiː ˈɛl ˈaɪ"),
        ("Mở VSCode, chạy CLI, tạo PR và nhờ QA review.", "pˈiː ˈɑːɹ"),
        ("Mở VSCode, chạy CLI, tạo PR và nhờ QA review.", "kjˈuː ˈeɪ"),
        ("Dùng GUI hoặc IDE để làm CRUD.", "dʒˈiː jˈuː ˈaɪ"),
        ("Dùng GUI hoặc IDE để làm CRUD.", "ˈaɪ dˈiː ˈiː"),
        ("Dùng GUI hoặc IDE để làm CRUD.", "sˈiː ˈɑːɹ jˈuː dˈiː"),
        ("Xuất file WAV, PNG, JPG và PDF.", "dˈʌbəljˌuː ˈeɪ vˈiː"),
        ("Xuất file WAV, PNG, JPG và PDF.", "pˈiː ˈɛn dʒˈiː"),
        ("Xuất file WAV, PNG, JPG và PDF.", "dʒˈeɪ pˈiː dʒˈiː"),
        ("Xuất file WAV, PNG, JPG và PDF.", "pˈiː dˈiː ˈɛf"),
        ("Kết nối OAuth, JWT, GraphQL và gRPC.", "ˈoʊ ˈɔːθ"),
        ("Kết nối OAuth, JWT, GraphQL và gRPC.", "ɡɹˈæf kjˈuː ˈɛl"),
        ("Kết nối OAuth, JWT, GraphQL và gRPC.", "dʒˈiː ˈɑːɹ pˈiː sˈiː"),
        ("Đo độ lớn -14.02 LUFS trên ổ NVMe 1TB.", "ˈɛl jˈuː ˈɛf ˈɛs"),
        ("Đo độ lớn -14.02 LUFS trên ổ NVMe 1TB.", "ˈɛn vˈiː ˈɛm ˈiː"),
        ("Viết Node.js, Next.js và Vue.js trên GitHub.", "nˈoʊd dʒˈeɪ ˈɛs"),
        ("Viết Node.js, Next.js và Vue.js trên GitHub.", "nˈɛkst dʒˈeɪ ˈɛs"),
        ("Viết Node.js, Next.js và Vue.js trên GitHub.", "vjˈuː dʒˈeɪ ˈɛs"),
        ("Chạy G2P, E2E, I2V và B2C trên GPU.", "dʒˈiː tˈuː pˈiː"),
        ("Chạy G2P, E2E, I2V và B2C trên GPU.", "ˈiː tˈuː ˈiː"),
        ("Chạy G2P, E2E, I2V và B2C trên GPU.", "ˈaɪ tˈuː vˈiː"),
        ("Chạy G2P, E2E, I2V và B2C trên GPU.", "bˈiː tˈuː sˈiː"),
        ("Dùng FFmpeg với SQLite, WebGL và OpenGL.", "ˌɛfˌɛfˈɛmpˈɛɡ"),
        ("Dùng FFmpeg với SQLite, WebGL và OpenGL.", "ˈɛs kjˈuː lˈaɪt"),
        ("Dùng FFmpeg với SQLite, WebGL và OpenGL.", "wˈɛb dʒˈiː ˈɛl"),
        ("Dùng FFmpeg với SQLite, WebGL và OpenGL.", "ˈoʊpən dʒˈiː ˈɛl"),
        ("Đọc README và CHANGELOG trước khi tạo PR.", "ɹˈiːd mˈiː"),
        ("Đọc README và CHANGELOG trước khi tạo PR.", "tʃˈeɪndʒ lˈɔɡ"),
    ],
)
def test_en_acronyms_and_compounds_phonemized_in_english(raw, expected_sub):
    phones = phonemize_text(raw)
    assert expected_sub in phones, f'{expected_sub!r} not in {phones!r}'


@pytest.mark.parametrize(
    "word, expected_ipa",
    [
        ("ONNX", "ˈɑːnɪks"),
        ("PyTorch", "pˈaɪtɔːɹtʃ"),
        ("PyPI", "pˈaɪpaɪ"),
        ("Postgres", "pˈoʊstɡɹɛs"),
        ("PostgreSQL", "pˈoʊstɡɹɛs ˈɛs kjˈuː ˈɛl"),
        ("Redis", "ɹˈɛdɪs"),
        ("pytest", "pˈaɪtɛst"),
        ("vlogger", "vlˈɑːɡɚ"),
        ("YAML", "jˈæməl"),
        ("TOML", "tˈɑːməl"),
        ("FLAC", "flˈæk"),
        ("CUDA", "kjˈuːdə"),
        ("LoRA", "lˈɔːɹə"),
        ("JSON", "dʒˈeɪsən"),
    ],
)
def test_builtin_en_ipa_overrides(word, expected_ipa):
    phones = phonemize_text(f"Dùng {word} mỗi ngày.")
    assert expected_ipa in phones, f'{expected_ipa!r} not in {phones!r}'


@pytest.mark.parametrize(
    "sentence, expected_tokens",
    [
        ("Code gấp giữa đêm, thông báo đỏ báo ổ sắp đầy.", ["kˈoʊd"]),
        ("Mở Finder lục lọi mãi chẳng biết xóa gì.", ["fˈaɪndɚ"]),
        ("Hỏi Ask bằng tiếng Việt để tìm file thừa nhanh.", ["ˈæsk", "fˈaɪl"]),
        ("Tải ngay trên Mac App Store để dọn ổ đĩa an toàn.", ["mˈæk", "ˈæp", "stˈɔːɹ"]),
        ("Kiểm tra cache, build và server trên macOS mỗi ngày.", ["kˈæʃ", "bˈɪld", "sˈɜːvɚ", "mˈæk ˈoʊ ˈɛs"]),
        ("Kiểm tra CPU, RAM, GB, SSD, email và video.", ["sˈiː pˈiː jˈuː", "dʒˈiː bˈiː", "ˈɛs ˈɛs dˈiː", "ˈiːmeɪl", "vˈɪdɪoʊ"]),
    ],
)
def test_common_english_words_preserve_native_ipa(sentence, expected_tokens):
    phones = phonemize_text(sentence)
    for tok in expected_tokens:
        assert tok in phones, f'{tok!r} not in {phones!r}'


def test_pure_vietnamese_and_vn_acronyms_unchanged():
    pure_vi = [
        "Sa tế ớt nhà làm thơm lừng mùi sả ớt, cay nhẹ đầu lưỡi.",
        "UBND thành phố cùng BHXH và VTV thông báo về CCCD cho học sinh THPT.",
        "Công ty TNHH và BTC công bố mức thưởng bằng VNĐ.",
    ]
    raw_norm = PuncNormalizer(en_codeswitch=False)
    cs_norm = PuncNormalizer(en_codeswitch=True)
    for s in pure_vi:
        assert cs_norm.normalize(s) == raw_norm.normalize(s)


def test_user_text_overrides_take_precedence():
    chunks = normalize_to_chunks_v3("Dùng PR và URL ngay.", text_overrides={"PR": "quan hệ công chúng"})
    assert "quan hệ công chúng" in chunks[0]
    assert "<en>u r l</en>" in chunks[0]


def test_user_phoneme_dict_takes_precedence_over_builtin():
    custom = {"redis": "CUSTOM_REDIS"}
    ph_emo = phonemize_text_with_emotions("Dùng Redis và Postgres.", phoneme_dict=custom)
    assert "CUSTOM_REDIS" in ph_emo
    assert DEFAULT_EN_PHONEME_DICT["postgres"] in ph_emo
    ph_dict = phonemize_with_dict("Dùng Redis và Postgres.", phoneme_dict=custom)
    assert "CUSTOM_REDIS" in ph_dict
    assert DEFAULT_EN_PHONEME_DICT["postgres"] in ph_dict


def test_phonemize_batch_and_skip_normalize_apply_builtin_ipa():
    out = phonemize_batch(["Dùng ONNX và Redis."])
    assert "ˈɑːnɪks" in out[0]
    assert "ɹˈɛdɪs" in out[0]
    out_skip = phonemize_with_dict("dùng onnx và redis.", skip_normalize=True)
    assert "ˈɑːnɪks" in out_skip
    assert "ɹˈɛdɪs" in out_skip


def test_protected_spans_and_idempotency():
    s = "Thử [cười] <en>h t t p s</en> và $x^2 + PR$ với HTTPS."
    once = preprocess_en_codeswitch(s)
    twice = preprocess_en_codeswitch(once)
    assert once == twice
    assert "[cười]" in once
    assert "$x^2 + PR$" in once
    assert once.endswith("<en>h t t p s</en>.")


def test_merge_phoneme_dict_case_insensitive_override():
    merged = merge_phoneme_dict({"Redis": "CUSTOM"})
    assert merged["Redis"] == "CUSTOM"
    assert "redis" not in merged
    assert merged["onnx"] == DEFAULT_EN_PHONEME_DICT["onnx"]
