"""Regression tests for Custom v3 Turbo models loaded through the Gradio Web UI."""
import json
import os
import sys
import types

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("gradio")


class _FakeV3Engine:
    device = types.SimpleNamespace(type="cpu")

    def __init__(self):
        self.calls = []

    def infer(self, **kwargs):
        self.calls.append(kwargs)
        # 1.0 second of 48 kHz audio
        return np.full(48_000, 0.1, dtype=np.float32)


class _FakeV3TurboTTS:
    sample_rate = 48_000

    def __init__(self):
        self.engine = _FakeV3Engine()
        self.legacy_infer_calls = []
        self.encode_calls = []
        self._default_voice = "Voice A"
        self._preset_voices = {
            "Voice A": {
                "speaker_emb": np.full(192, 1.0, dtype=np.float32),
                "codes": np.array([1, 2, 3], dtype=np.int64),
                "podcast": True,
            },
            "Voice B": {
                "speaker_emb": np.full(192, 2.0, dtype=np.float32),
                "codes": np.array([4, 5, 6], dtype=np.int64),
                "podcast": True,
            },
        }

    def list_preset_voices(self):
        return [("Voice A (desc)", "Voice A"), ("Voice B (desc)", "Voice B")]

    def get_preset_voice(self, voice_id=None):
        return self._preset_voices[voice_id or self._default_voice]

    def encode_reference(self, ref_audio, denoise=True):
        self.encode_calls.append((ref_audio, denoise))
        return np.full(192, 3.0, dtype=np.float32), np.array([7, 8, 9], dtype=np.int64)

    def infer(self, text, **kwargs):
        self.legacy_infer_calls.append((text, kwargs))
        return np.full(48_000, 0.1, dtype=np.float32)


class _FakeLegacyTTS:
    sample_rate = 24_000

    def __init__(self, **kwargs):
        self._default_voice = "Legacy"
        self._preset_voices = {
            "Legacy": {"codes": np.array([1, 2], dtype=np.int64), "text": "ref", "podcast": False}
        }

    def list_preset_voices(self):
        return [("Legacy", "Legacy")]


@pytest.fixture
def gradio_mod(monkeypatch):
    import apps.gradio_main as gm

    monkeypatch.setattr(gm, "tts", None)
    monkeypatch.setattr(gm, "current_backbone", None)
    monkeypatch.setattr(gm, "current_codec", None)
    monkeypatch.setattr(gm, "model_loaded", False)
    monkeypatch.setattr(gm, "using_lmdeploy", False)
    monkeypatch.setattr(gm, "PRESET_VOICES_CACHE", [])
    monkeypatch.setattr(gm, "CONV_VOICES_CACHE", [])
    monkeypatch.setattr(gm, "load_user_voices", lambda _tts: [])
    monkeypatch.setattr(gm, "cleanup_gpu_memory", lambda: None)
    return gm


def _drain(gen):
    return list(gen)


def test_custom_v3_turbo_local_checkpoint_uses_v3_pipeline_and_48khz(gradio_mod, monkeypatch, tmp_path):
    ckpt_dir = tmp_path / "my_custom_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "vieneu_v3_turbo"}), encoding="utf-8")

    fake_tts = _FakeV3TurboTTS()
    created = {}

    def fake_vieneu(**kwargs):
        created.update(kwargs)
        return fake_tts

    monkeypatch.setattr(gradio_mod, "Vieneu", fake_vieneu)
    monkeypatch.setattr(gradio_mod, "normalize_to_chunks_v3_with_gaps", lambda text, max_chars=256: ([text], []))
    monkeypatch.setattr("vieneu_utils.phonemize_text.phonemize_text_with_emotions", lambda chunk: f"ph:{chunk}")

    codec_choice = next(iter(gradio_mod.CODEC_CONFIGS))
    updates = _drain(
        gradio_mod.load_model(
            "Custom Model",
            codec_choice,
            "CPU",
            False,
            custom_model_id=str(ckpt_dir),
        )
    )
    final = updates[-1]

    assert created["mode"] == "v3turbo"
    assert created["backbone_repo"] == str(ckpt_dir)
    assert "v3" in (gradio_mod.current_backbone or "").lower()
    # Output indices: 6 = tab_custom, 7 = conv_tab
    assert final[6]["visible"] is True
    assert final[7]["visible"] is True

    synth_updates = _drain(
        gradio_mod.synthesize_speech(
            text="Xin chào",
            voice_choice="Voice B",
            custom_audio=None,
            custom_text="",
            mode_tab="preset_mode",
            generation_mode="Standard (Một lần)",
            use_batch=False,
            max_batch_size_run=1,
            temperature=0.8,
            max_chars_chunk=256,
        )
    )
    audio_path, status = synth_updates[-1]
    assert audio_path is not None, status
    try:
        assert not fake_tts.legacy_infer_calls
        assert len(fake_tts.engine.calls) == 1
        call = fake_tts.engine.calls[0]
        assert np.allclose(call["speaker_emb"], fake_tts._preset_voices["Voice B"]["speaker_emb"])

        wav, sr = sf.read(audio_path)
        assert sr == 48_000
        assert len(wav) == 48_000
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


def test_custom_v3_turbo_cloning_does_not_require_transcript(gradio_mod, monkeypatch, tmp_path):
    fake_tts = _FakeV3TurboTTS()
    monkeypatch.setattr(gradio_mod, "Vieneu", lambda **kwargs: fake_tts)
    monkeypatch.setattr(gradio_mod, "normalize_to_chunks_v3_with_gaps", lambda text, max_chars=256: ([text], []))
    monkeypatch.setattr("vieneu_utils.phonemize_text.phonemize_text_with_emotions", lambda chunk: f"ph:{chunk}")

    codec_choice = next(iter(gradio_mod.CODEC_CONFIGS))
    _drain(
        gradio_mod.load_model(
            "Custom Model",
            codec_choice,
            "CPU",
            False,
            custom_model_id="org/my-v3-turbo-voice",
        )
    )

    ref_wav = tmp_path / "ref.wav"
    sf.write(ref_wav, np.zeros(16_000, dtype=np.float32), 16_000)

    synth_updates = _drain(
        gradio_mod.synthesize_speech(
            text="Thử clone giọng",
            voice_choice=None,
            custom_audio=str(ref_wav),
            custom_text="",
            mode_tab="custom_mode",
            generation_mode="Standard (Một lần)",
            use_batch=False,
            max_batch_size_run=1,
            temperature=0.8,
            max_chars_chunk=256,
            denoise_ref=False,
        )
    )
    audio_path, status = synth_updates[-1]
    assert audio_path is not None, status
    try:
        assert fake_tts.encode_calls == [(str(ref_wav), False)]
        assert len(fake_tts.engine.calls) == 1
        assert np.allclose(fake_tts.engine.calls[0]["speaker_emb"], np.full(192, 3.0, dtype=np.float32))
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


def test_custom_non_v3_model_keeps_legacy_routing(gradio_mod, monkeypatch):
    fake_standard = types.ModuleType("vieneu.standard")
    fake_standard.VieNeuTTS = _FakeLegacyTTS
    monkeypatch.setitem(sys.modules, "vieneu.standard", fake_standard)

    codec_choice = next(iter(gradio_mod.CODEC_CONFIGS))
    updates = _drain(
        gradio_mod.load_model(
            "Custom Model",
            codec_choice,
            "CPU",
            False,
            custom_model_id="org/my-legacy-custom-model",
        )
    )
    final = updates[-1]

    assert gradio_mod.current_backbone == "Custom Model"
    assert final[6]["visible"] is False
    assert final[7]["visible"] is False


def test_selecting_custom_model_keeps_cloning_group_ready_for_v3_load(gradio_mod):
    handlers = [
        dep.fn for dep in gradio_mod.demo.fns.values()
        if getattr(dep, "fn", None) is not None and getattr(dep.fn, "__name__", "") == "on_backbone_change"
    ]
    assert len(handlers) == 1
    result = handlers[0]("Custom Model")
    # Index 5 = cloning_elements_group, Index 6 = tab_custom
    assert result[5]["visible"] is True
    assert result[6]["visible"] is False
