"""Content guards preserve requested speech and only trim a confirmed extra tail."""
import numpy as np
import pytest

from vieneu_utils.content_guard import trim_unrequested_tail


def _word(text, start, end):
    return {"text": text, "timestamp": (start, end)}


@pytest.fixture
def audio():
    wave = np.zeros(2000, np.float32)
    wave[:900] = 0.4
    wave[1200:1800] = 0.4
    return wave


def test_trims_extra_word_after_complete_text_and_silence(audio):
    chunks = [_word("Hello", 0, 0.4), _word("world.", 0.4, 0.9), _word("Sure.", 1.2, 1.8)]
    out = trim_unrequested_tail(audio, 1000, "Hello world.", chunks)
    assert 900 < len(out) < 1200
    np.testing.assert_array_equal(out[:900], audio[:900])
    assert out[-1] == 0


@pytest.mark.parametrize("text,chunks", [
    ("Hello world.", [_word("Hello", 0, 0.4), _word("world.", 0.4, 0.9)]),
    ("Hello world. Meanwhile,", [_word("Hello", 0, 0.4), _word("world.", 0.4, 0.9)]),
    ("Hello world.", [_word("Hello", 0, 0.4), _word("there.", 0.4, 0.9), _word("Sure", 1.2, 1.8)]),
    ("Hello world.", [_word("Hello", 0, 0.4), _word("world. Sure.", 0.4, 1.8)]),
    ("Hello world.", [_word("Hello", 0, 0.4), _word("world.", 0.4, None), _word("Sure", 1.2, 1.8)]),
    ("Hello world.", [_word("Hello", 0, 0.4), _word("world.", 0.4, 1.25), _word("Sure", 1.2, 1.8)]),
])
def test_preserves_audio_when_completion_or_boundary_is_not_established(audio, text, chunks):
    assert trim_unrequested_tail(audio, 1000, text, chunks) is audio


def test_does_not_cut_a_gap_containing_speech(audio):
    audio[900:1200] = 0.4
    chunks = [_word("Hello world.", 0, 0.9), _word("Sure.", 1.2, 1.8)]
    assert trim_unrequested_tail(audio, 1000, "Hello world", chunks) is audio


def test_hyphenated_transcript_word_matches_separate_requested_words(audio):
    chunks = [_word("cheap-looking", 0, 0.5), _word("sword", 0.5, 0.9), _word("Sure", 1.2, 1.8)]
    assert len(trim_unrequested_tail(audio, 1000, "Cheap looking sword.", chunks)) < len(audio)


@pytest.mark.parametrize("timestamps", [(float("nan"), 1.2), (0.9, float("inf")), (0.9, 20)])
def test_invalid_or_out_of_range_timestamps_do_not_trim(audio, timestamps):
    end, start = timestamps
    chunks = [_word("Hello world", 0, end), _word("Sure", start, 1.8)]
    assert trim_unrequested_tail(audio, 1000, "Hello world", chunks) is audio


def test_curly_apostrophes_and_case_preserve_the_complete_reference(audio):
    chunks = [_word("He's", 0, 0.4), _word("HERE.", 0.4, 0.9), _word("Sure", 1.2, 1.8)]
    assert len(trim_unrequested_tail(audio, 1000, "He’s here.", chunks)) < len(audio)


def test_integer_audio_is_rejected():
    with pytest.raises(ValueError, match="floating-point"):
        trim_unrequested_tail(np.zeros(10, np.int16), 1000, "Hello", [])
