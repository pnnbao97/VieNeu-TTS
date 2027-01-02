"""No loader may hardcode ``trust_remote_code=True`` (GHSA-v89x-433c-4w5r).

A caller-supplied model repo must run its own Python only when the operator opts in
with ``VIENEU_TRUST_REMOTE_CODE=1`` (``trust_remote_code_enabled()``). The v3 Turbo
PyTorch engine used to pass ``True`` unconditionally, bypassing that switch.
"""
import ast
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_hardcoded_trust_remote_code_true():
    bad = []
    for d in ("src", "apps"):
        for path in (ROOT / d).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.keyword) and node.arg == "trust_remote_code" \
                        and isinstance(node.value, ast.Constant) and node.value.value is True:
                    bad.append(f"{path.relative_to(ROOT)}:{node.value.lineno}")
    assert not bad, f"hardcoded trust_remote_code=True: {bad}"


def _engine_module():
    # test_base_utils may leave a MagicMock "torch" in sys.modules; drop it first.
    for k in [k for k in sys.modules if (k == "torch" or k.startswith("torch.")) and isinstance(sys.modules[k], MagicMock)]:
        del sys.modules[k]
    try:
        import torch  # noqa: F401
        from vieneu._v3_turbo_engine import inference_v3_turbo
    except (ImportError, ModuleNotFoundError):
        pytest.skip("PyTorch not available")
    return inference_v3_turbo


def test_moss_tokenizer_trust_is_limited_to_official_repo(monkeypatch):
    m = _engine_module()
    monkeypatch.delenv("VIENEU_TRUST_REMOTE_CODE", raising=False)
    assert m.moss_trust_remote_code("OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano") is True
    assert m.moss_trust_remote_code("attacker/MOSS-Audio-Tokenizer-Nano") is False
    assert m.moss_trust_remote_code("/tmp/some/local/dir") is False
    monkeypatch.setenv("VIENEU_TRUST_REMOTE_CODE", "1")
    assert m.moss_trust_remote_code("attacker/MOSS-Audio-Tokenizer-Nano") is True


def test_moss_tokenizer_trusts_existing_local_directory(monkeypatch, tmp_path):
    # A local codec copy (offline / air-gapped setups) must load without the env opt-in.
    m = _engine_module()
    monkeypatch.delenv("VIENEU_TRUST_REMOTE_CODE", raising=False)
    local = tmp_path / "moss-codec"
    local.mkdir()
    assert m.moss_trust_remote_code(str(local)) is True
    assert m.moss_trust_remote_code(local) is True


def test_moss_tokenizer_does_not_trust_files_or_missing_paths(monkeypatch, tmp_path):
    m = _engine_module()
    monkeypatch.delenv("VIENEU_TRUST_REMOTE_CODE", raising=False)
    f = tmp_path / "config.json"
    f.write_text("{}", encoding="utf-8")
    assert m.moss_trust_remote_code(str(f)) is False
    assert m.moss_trust_remote_code(str(tmp_path / "missing")) is False
    # A remote repo id is never mistaken for a directory, even one that looks local.
    assert m.moss_trust_remote_code("attacker/MOSS-Audio-Tokenizer-Nano") is False
