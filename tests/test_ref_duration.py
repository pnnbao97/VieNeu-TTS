import logging

import numpy as np
import pytest

from vieneu_utils.core_utils import warn_ref_duration

SR = 16000
LOG = logging.getLogger("Vieneu.test_ref_duration")
SHORT_MSG = "Reference audio is only {} s; cloning quality may degrade (3–8 s of clean speech recommended)."
TRIM_MSG = "Reference audio is {} s; only the first 8 s will be used for cloning."


def _warnings(caplog, n_samples, sr=SR, max_seconds=8.0):
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=LOG.name):
        warn_ref_duration(n_samples, sr, max_seconds, LOG)
    return [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize("seconds", [3.0, 5.0, 8.0])
def test_clip_in_range_does_not_warn(caplog, seconds):
    assert _warnings(caplog, int(seconds * SR)) == []


@pytest.mark.parametrize("n_samples, shown", [(0, "0.0"), (int(1.5 * SR), "1.5"),
                                              (int(2.96 * SR), "2.9"), (3 * SR - 1, "2.9")])
def test_short_clip_warns(caplog, n_samples, shown):
    # rounded down, so a clip under 3 s never prints as "3.0 s"
    assert _warnings(caplog, n_samples) == [SHORT_MSG.format(shown)]


@pytest.mark.parametrize("n_samples, shown", [(8 * SR + 1, "8.1"), (20 * SR, "20.0")])
def test_long_clip_warns_about_trimming(caplog, n_samples, shown):
    # rounded up, so a clip over 8 s never prints as "8.0 s"
    assert _warnings(caplog, n_samples) == [TRIM_MSG.format(shown)]


def test_odd_sample_rate_matches_trim_rule(caplog):
    # 44.1 kHz: trimming kicks in strictly above int(8.0 * sr) samples
    assert _warnings(caplog, int(8.0 * 44100), sr=44100) == []
    assert _warnings(caplog, int(8.0 * 44100) + 1, sr=44100) == [TRIM_MSG.format("8.1")]


def test_no_short_warning_when_max_below_min(caplog):
    # max_seconds=2 < 3 s floor: would read "(3–2 s ... recommended)", so skip it
    assert _warnings(caplog, int(1.5 * SR), max_seconds=2.0) == []


def test_onnx_prepare_reference_warns_once_and_still_trims(caplog):
    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine
    eng = OnnxV3LiteEngine.__new__(OnnxV3LiteEngine)   # no model files needed
    eng.denoiser, eng.use_speaker_embedding = None, False
    eng._encode_ref_wav = lambda wav, sr: wav          # expose the enrolled waveform
    with caplog.at_level(logging.WARNING, logger="Vieneu.V3Turbo.ONNX"):
        _, wav = eng.prepare_reference(np.zeros(12 * SR, np.float32), sr=SR)
    assert wav.shape == (8 * SR,)
    assert [r.getMessage() for r in caplog.records] == [TRIM_MSG.format("12.0")]


def test_torch_prepare_reference_warns_once_and_still_trims(caplog):
    # Same reason as test_rep_history: test_base_utils leaves a MagicMock "torch" in
    # sys.modules, so importorskip would not skip. Drop the mock, then import for real.
    import sys
    from unittest.mock import MagicMock
    for k in [k for k in sys.modules if (k == "torch" or k.startswith("torch.")) and isinstance(sys.modules[k], MagicMock)]:
        del sys.modules[k]
    try:
        import torch  # noqa: F401
        from vieneu._v3_turbo_engine.inference_v3_turbo import VieNeuTTSv3Turbo
    except (ImportError, ModuleNotFoundError):
        pytest.skip("PyTorch not available")
    eng = VieNeuTTSv3Turbo.__new__(VieNeuTTSv3Turbo)   # no model files needed
    eng.denoiser, eng.speaker_encoder = None, None
    eng._encode_ref_wav = lambda wav, sr: wav          # expose the enrolled waveform
    with caplog.at_level(logging.WARNING, logger="Vieneu.V3Turbo"):
        _, wav = eng.prepare_reference(np.zeros(12 * SR, np.float32), sr=SR)
    assert tuple(wav.shape) == (1, 8 * SR)
    assert [r.getMessage() for r in caplog.records] == [TRIM_MSG.format("12.0")]
