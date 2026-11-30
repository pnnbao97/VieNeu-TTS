"""User phoneme overrides (``phoneme_dict``) — issue #207.

sea-g2p ignores ``phoneme_dict`` since its Rust port, so VieNeu splices the
overrides itself. Expectations are built from the default output so the tests
do not pin sea-g2p's exact phoneme strings.
"""
import unicodedata

import numpy as np
import pytest

from vieneu_utils.phonemize_text import (
    phonemize_batch,
    phonemize_text_with_emotions,
    phonemize_with_dict,
)

D = {"chánh": "XXX"}


def _ph(word: str) -> str:
    return phonemize_text_with_emotions(word).rstrip(".")


@pytest.mark.parametrize("text", [
    "Chánh niệm là gì. Chánh kiến, chánh định.", "Thế à?", "[cười] chào bạn", "100$ chánh",
])
def test_no_or_empty_dict_output_unchanged(text):
    default = phonemize_text_with_emotions(text)
    assert phonemize_text_with_emotions(text, phoneme_dict=None) == default
    assert phonemize_text_with_emotions(text, phoneme_dict={}) == default
    assert phonemize_batch([text], phoneme_dict={}) == phonemize_batch([text])


def test_override_applied_on_all_entry_points():
    text = "Chánh niệm, chánh kiến."
    expected = phonemize_text_with_emotions(text).replace(_ph("chánh"), "XXX")
    assert expected.count("XXX") == 2
    assert phonemize_text_with_emotions(text, phoneme_dict=D) == expected
    assert phonemize_batch([text], phoneme_dict=D) == [expected]
    assert phonemize_with_dict(text, phoneme_dict=D) == expected
    assert phonemize_with_dict("chánh, niệm", phoneme_dict=D, skip_normalize=True) == (
        "XXX, " + _ph("niệm") + "."
    )


@pytest.mark.parametrize("key, text", [
    ("Chánh", "chánh niệm"),
    ("chánh", "CHÁNH niệm"),
    (unicodedata.normalize("NFD", "chánh"), "Chánh niệm"),
    ("chánh", unicodedata.normalize("NFD", "Chánh niệm")),
])
def test_override_is_case_and_unicode_form_insensitive(key, text):
    out = phonemize_text_with_emotions(text, phoneme_dict={key: "XXX"})
    assert out == "XXX " + _ph("niệm") + "."


def test_override_matches_whole_words_only():
    default = phonemize_text_with_emotions("anh an bản").rstrip(".").split()
    out = phonemize_text_with_emotions("anh an bản", phoneme_dict={"an": "XXX"})
    assert out.rstrip(".").split() == [default[0], "XXX", default[2]]


@pytest.mark.parametrize("text, key", [
    ("Tôi dùng AI", "a"),  # normalized to "<en>a i</en>": tag contents are never matched
    ("Google's product", "google"),  # sea-g2p reads "word'word" as one token
    ("Tôi don’t biết", "don"),
])
def test_key_inside_a_larger_token_is_not_overridden(text, key):
    assert phonemize_text_with_emotions(text, phoneme_dict={key: "X"}) == (
        phonemize_text_with_emotions(text)
    )


def test_key_with_apostrophe():
    text = "Google's app"
    expected = phonemize_text_with_emotions(text).replace(_ph("Google's"), "GS")
    assert expected.startswith("GS ")
    assert phonemize_text_with_emotions(text, phoneme_dict={"google's": "GS"}) == expected


def test_multi_word_key_wins_over_single_word_key():
    out = phonemize_text_with_emotions(
        "Chánh niệm và chánh kiến", phoneme_dict={"chánh": "XXX", "chánh niệm": "AAA BBB"}
    )
    assert out == f"AAA BBB {_ph('và')} XXX {_ph('kiến')}."


def test_override_with_emotion_tags():
    text = "[thở dài] Chánh niệm [cười]."
    expected = phonemize_text_with_emotions(text).replace(_ph("chánh"), "XXX")
    assert expected.startswith("<|emotion_2|> XXX ") and expected.endswith("<|emotion_1|>.")
    assert phonemize_text_with_emotions(text, phoneme_dict=D) == expected


def _fake_tts(monkeypatch, seen):
    """V3TurboVieNeuTTS with a fake engine that records the phonemes it gets."""
    from vieneu import v3turbo

    class FakeEngine:
        def infer(self, phonemes, **kw):
            seen.append(phonemes)
            return np.zeros(480, dtype=np.float32)

    tts = object.__new__(v3turbo.V3TurboVieNeuTTS)
    tts.engine, tts.sample_rate, tts.max_batch_size = FakeEngine(), 48_000, 1
    monkeypatch.setattr(tts, "_resolve_ref", lambda *a, **k: (None, None), raising=False)
    monkeypatch.setattr(tts, "_get_batch_engine", lambda: None, raising=False)
    return tts


def _run_all_entry_points(tts, **kw):
    tts.infer("Chánh niệm.", apply_watermark=False, **kw)
    list(tts.infer_stream("Chánh niệm.", apply_watermark=False, **kw))
    tts.infer_batch(["Chánh niệm."], apply_watermark=False, **kw)


def test_v3turbo_infer_passes_phoneme_dict(monkeypatch):
    seen = []
    tts = _fake_tts(monkeypatch, seen)
    _run_all_entry_points(tts, phoneme_dict=D)
    _run_all_entry_points(tts)
    assert seen[:3] == ["XXX " + _ph("niệm") + "."] * 3
    assert seen[3:] == [phonemize_text_with_emotions("chánh niệm.")] * 3


def test_v3turbo_one_arg_phonemizer_patch_still_works(monkeypatch):
    # #207's workaround patches vieneu.v3turbo.phonemize_text_with_emotions with a
    # one-argument wrapper; without a dict it must not receive phoneme_dict=.
    from vieneu import v3turbo

    seen = []
    tts = _fake_tts(monkeypatch, seen)
    monkeypatch.setattr(v3turbo, "phonemize_text_with_emotions", lambda text: "PATCHED")
    _run_all_entry_points(tts)
    assert seen == ["PATCHED"] * 3
