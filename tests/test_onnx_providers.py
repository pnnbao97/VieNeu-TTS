"""Provider-policy tests for issue #167 (pure, no ORT distribution needed)."""
import pytest

from vieneu_utils.onnx import select_onnx_providers


def test_auto_cuda_keeps_cpu_fallback():
    avail = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers(avail, device="cuda") == avail


def test_auto_mps_maps_to_coreml():
    avail = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers(avail, device="mps") == avail


def test_auto_cpu_only_when_accelerator_missing():
    assert select_onnx_providers(["CPUExecutionProvider"], device="cuda") == ["CPUExecutionProvider"]


def test_auto_unknown_device_falls_back_to_first_available():
    assert select_onnx_providers(["OpenVINOExecutionProvider"], device="unknown") == ["OpenVINOExecutionProvider"]


def test_explicit_list_verbatim_no_cpu_fallback():
    avail = ["DmlExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers(avail, requested_providers=["DmlExecutionProvider"]) == ["DmlExecutionProvider"]


def test_explicit_unavailable_fails_early():
    with pytest.raises(ValueError, match="CoreMLExecutionProvider"):
        select_onnx_providers(["CPUExecutionProvider"], requested_providers=["CoreMLExecutionProvider"])


def test_explicit_empty_rejected():
    with pytest.raises(ValueError):
        select_onnx_providers(["CPUExecutionProvider"], requested_providers=[])


def test_no_providers_raises():
    with pytest.raises(RuntimeError):
        select_onnx_providers([], device="cpu")


# ── Pure-helper edge cases (review follow-ups) ──────────────────────────────
import logging
import sys
from unittest.mock import MagicMock, patch

import numpy as np


def test_auto_migraphx_device():
    avail = ["MIGraphXExecutionProvider", "ROCMExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers(avail, device=" migraphx ") == avail


def test_auto_unknown_device_warns_even_with_cpu(caplog):
    with caplog.at_level(logging.WARNING, logger="Vieneu.ONNX"):
        result = select_onnx_providers(
            ["CUDAExecutionProvider", "CPUExecutionProvider"], device="corerml"
        )
    assert result == ["CPUExecutionProvider"]
    assert "No preferred ONNX Runtime provider" in caplog.text


def test_auto_unknown_device_fallback_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="Vieneu.ONNX"):
        result = select_onnx_providers(["OpenVINOExecutionProvider"], device="unknown")
    assert result == ["OpenVINOExecutionProvider"]
    assert "No preferred ONNX Runtime provider" in caplog.text
    assert "falling back to OpenVINOExecutionProvider" in caplog.text


def test_explicit_string_rejected():
    with pytest.raises(TypeError, match="not a string"):
        select_onnx_providers(
            ["CoreMLExecutionProvider"], requested_providers="CoreMLExecutionProvider"
        )


# ── Engine-level integration (maintainer Note #3 on PR #181) ────────────────
COREML_CHAIN = ["CoreMLExecutionProvider", "CPUExecutionProvider"]


def _install_heavy_mocks(monkeypatch):
    """Mock torch/llama/transformers so engine constructors run anywhere.

    MPS reports unavailable, so normalize_device("mps") -> "cpu": the tests
    below then prove the raw device still reaches provider selection.
    """
    torch = MagicMock()
    torch.backends.mps.is_available.return_value = False
    torch.cuda.is_available.return_value = False
    for name in ("torch", "torch.backends", "torch.backends.mps",
                 "llama_cpp", "transformers", "lmdeploy"):
        monkeypatch.setitem(sys.modules, name, torch if name.startswith("torch") else MagicMock())
    return torch


def _turbo_session_providers(monkeypatch, cls_name, available, **kwargs):
    _install_heavy_mocks(monkeypatch)
    from vieneu import turbo as turbo_mod

    cls = getattr(turbo_mod, cls_name)
    with patch("onnxruntime.InferenceSession") as mock_ort, \
            patch("onnxruntime.get_available_providers", return_value=available), \
            patch("huggingface_hub.hf_hub_download", return_value="dummy_path"), \
            patch("llama_cpp.Llama"), \
            patch("transformers.AutoTokenizer.from_pretrained"), \
            patch("transformers.AutoModelForCausalLM.from_pretrained") as mock_model:
        mock_model.return_value.to.return_value = mock_model.return_value
        tts = cls(backbone_repo="dummy", **kwargs)
    assert tts.decoder_sess is not None and tts.encoder_sess is not None
    # decoder + speaker encoder sessions
    assert mock_ort.call_count == 2
    return [call.kwargs["providers"] for call in mock_ort.call_args_list]


@pytest.mark.parametrize("cls_name", ["TurboVieNeuTTS", "TurboGPUVieNeuTTS"])
def test_turbo_auto_mps_uses_coreml(monkeypatch, cls_name):
    providers = _turbo_session_providers(
        monkeypatch, cls_name, COREML_CHAIN, device="mps"
    )
    assert providers == [COREML_CHAIN, COREML_CHAIN]


@pytest.mark.parametrize("cls_name", ["TurboVieNeuTTS", "TurboGPUVieNeuTTS"])
def test_turbo_explicit_providers(monkeypatch, cls_name):
    providers = _turbo_session_providers(
        monkeypatch, cls_name, COREML_CHAIN,
        device="cpu", onnx_providers=["CoreMLExecutionProvider"],
    )
    assert providers == [["CoreMLExecutionProvider"]] * 2


def _make_v3turbo(monkeypatch, available, **kwargs):
    _install_heavy_mocks(monkeypatch)
    from vieneu.v3turbo import V3TurboVieNeuTTS

    # setattr (not patch) for the PyTorch engine: the package resolves it
    # lazily via __getattr__, which patch() would trigger, importing torch.
    import vieneu._v3_turbo_engine as engine_pkg

    mock_torch_engine = MagicMock()
    engine_pkg.VieNeuTTSv3Turbo = mock_torch_engine
    try:
        with patch("onnxruntime.get_available_providers", return_value=available), \
                patch(
                    "vieneu._v3_turbo_engine.onnx_runtime_lite.OnnxV3LiteEngine"
                ) as mock_onnx_engine:
            tts = V3TurboVieNeuTTS(**kwargs)
    finally:
        del engine_pkg.VieNeuTTSv3Turbo
    return tts, mock_onnx_engine, mock_torch_engine


def test_v3turbo_auto_coreml_forwards_providers(monkeypatch):
    # backend="auto" + ONNX-only device alias must pick the ONNX engine.
    tts, mock_onnx_engine, mock_torch_engine = _make_v3turbo(
        monkeypatch, COREML_CHAIN, backend="auto", device="coreml"
    )
    assert tts.backend == "onnx"
    mock_torch_engine.assert_not_called()
    assert mock_onnx_engine.call_args.kwargs["providers"] == COREML_CHAIN


def test_v3turbo_explicit_providers(monkeypatch):
    tts, mock_onnx_engine, _ = _make_v3turbo(
        monkeypatch, COREML_CHAIN, backend="onnx", device="cpu",
        onnx_providers=["CoreMLExecutionProvider"],
    )
    assert tts.backend == "onnx"
    assert mock_onnx_engine.call_args.kwargs["providers"] == ["CoreMLExecutionProvider"]


def test_v3turbo_pytorch_warns_onnx_providers_ignored(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger="Vieneu.V3Turbo"):
        tts, mock_onnx_engine, mock_torch_engine = _make_v3turbo(
            monkeypatch, COREML_CHAIN, backend="pytorch", device="cuda",
            onnx_providers=["CoreMLExecutionProvider"],
        )
    assert tts.backend == "pytorch"
    mock_onnx_engine.assert_not_called()
    mock_torch_engine.assert_called_once()
    assert "onnx_providers is ignored on the PyTorch backend." in caplog.text


def test_onnx_v3_lite_engine_providers_reach_every_session(monkeypatch, tmp_path):
    import json

    _install_heavy_mocks(monkeypatch)
    vd, cd, ckpt = tmp_path / "graphs", tmp_path / "codec", tmp_path / "ckpt"
    for d in (vd, cd, ckpt):
        d.mkdir()
    (vd / "config.json").write_text(json.dumps({
        "n_vq": 2, "hidden_size": 4, "num_hidden_layers": 1,
        "audio_pad_token_id": 0, "text_prompt_start_token_id": 1,
        "text_prompt_end_token_id": 2, "speech_generation_start_token_id": 3,
        "speech_generation_end_token_id": 4, "audio_ref_slot_token_id": 5,
        "text_vocab_size": 16,
    }))
    np.savez(vd / "vieneu_v3_heads.npz",
             text_emb=np.zeros((16, 4), np.float32),
             audio_emb=np.zeros((2, 8, 4), np.float32))
    (vd / "tokenizer.json").write_text("{}")
    (cd / "codec_browser_onnx_meta.json").write_text(
        json.dumps({"streaming_decode": {}}))
    (ckpt / "denoiser.onnx").write_bytes(b"")
    (ckpt / "speaker_encoder.onnx").write_bytes(b"")

    from vieneu._v3_turbo_engine.onnx_runtime_lite import OnnxV3LiteEngine

    session = MagicMock()
    session.get_outputs.return_value = [MagicMock(name="out")]
    session.get_inputs.return_value = [MagicMock(name="in")]
    session.run.return_value = [np.zeros((1, 2, 8), np.int64)]
    with patch("onnxruntime.InferenceSession", return_value=session) as mock_ort, \
            patch("tokenizers.Tokenizer.from_file", return_value=MagicMock()):
        engine = OnnxV3LiteEngine(
            checkpoint_path=str(ckpt), onnx_dir=str(vd), codec_dir=str(cd),
            providers=COREML_CHAIN,
        )
        # prefill, decode, acoustic, codec decode, codec step, denoiser
        assert mock_ort.call_count == 6
        engine._ensure_speaker_encoder()          # lazy speaker encoder
        engine._encode_ref_wav(np.zeros(3840, np.float32), 48_000)  # lazy codec enc
    assert mock_ort.call_count == 8
    assert all(
        call.kwargs["providers"] == COREML_CHAIN
        for call in mock_ort.call_args_list
    )


def test_neu_codec_onnx_provider_validation():
    from vieneu.utils import NeuCodecOnnx

    with patch("onnxruntime.InferenceSession") as mock_ort, \
            patch("onnxruntime.get_available_providers", return_value=COREML_CHAIN):
        NeuCodecOnnx("model.onnx")  # default stays CPU
        assert mock_ort.call_args.kwargs["providers"] == ["CPUExecutionProvider"]
        NeuCodecOnnx("model.onnx", device="coreml")
        assert mock_ort.call_args.kwargs["providers"] == COREML_CHAIN
        NeuCodecOnnx("model.onnx", providers=("CoreMLExecutionProvider",))
        assert mock_ort.call_args.kwargs["providers"] == ["CoreMLExecutionProvider"]
        with pytest.raises(ValueError):
            NeuCodecOnnx("model.onnx", providers=[])
        with pytest.raises(ValueError, match="CUDAExecutionProvider"):
            NeuCodecOnnx("model.onnx", providers=["CUDAExecutionProvider"])
