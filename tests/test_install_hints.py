"""Every `vieneu[<extra>]` install hint in the code must name a real pip extra.

Regression: messages used to say `pip install vieneu[gpu]`, but `gpu` is only a
uv dependency group, which pip cannot install.
"""
import re
from pathlib import Path

import pytest

tomllib = pytest.importorskip("tomllib")  # stdlib on Python >= 3.11

ROOT = Path(__file__).resolve().parents[1]


def test_install_hints_use_existing_extras():
    extras = set(tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"])
    hint = re.compile(r"vieneu\[([^\]]+)\]")
    bad = [
        f"{path.relative_to(ROOT)}: vieneu[{m}]"
        for d in ("src", "apps")
        for path in (ROOT / d).rglob("*.py")
        for m in hint.findall(path.read_text(encoding="utf-8"))
        if not set(e.strip() for e in m.split(",")) <= extras
    ]
    assert not bad, f"unknown extras in install hints: {bad}"
