"""Replay CLI paths stay inside the selected working directory."""
import argparse
from pathlib import Path
import runpy

import pytest

# The replay is a source-checkout tool, outside the installed package.
replay = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "replay_v3turbo_batch.py"))
_workspace_path = replay["_workspace_path"]
main = replay["main"]


def test_workspace_paths_accept_inputs_and_new_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    inputs = tmp_path / "evidence" / "inputs.json"
    inputs.parent.mkdir()
    inputs.write_text("{}")
    assert _workspace_path("evidence/inputs.json") == inputs
    assert _workspace_path(str(inputs)) == inputs
    assert _workspace_path("outputs/replay") == tmp_path / "outputs" / "replay"


@pytest.mark.parametrize("absolute", [False, True])
def test_workspace_paths_reject_parent_escape(tmp_path, monkeypatch, absolute):
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    target = tmp_path / "outside.json"
    target.write_text("{}")
    value = str(target) if absolute else "../outside.json"
    with pytest.raises(argparse.ArgumentTypeError, match="inside"):
        _workspace_path(value)


def test_workspace_paths_reject_symlink_escape(tmp_path, monkeypatch):
    work, outside = tmp_path / "work", tmp_path / "outside"
    work.mkdir()
    outside.mkdir()
    (outside / "inputs.json").write_text("{}")
    (work / "link").symlink_to(outside, target_is_directory=True)
    monkeypatch.chdir(work)
    for value in ("link/inputs.json", "link/new-output"):
        with pytest.raises(argparse.ArgumentTypeError, match="inside"):
            _workspace_path(value)


def test_replay_refuses_existing_results_before_loading_models(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "inputs.json").write_text("{}")
    results = tmp_path / "results"
    results.mkdir()
    sentinel = results / "report.json"
    sentinel.write_text("previous result")
    monkeypatch.setattr("sys.argv", ["replay", "--inputs", "inputs.json", "--out", "results"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "new directory" in capsys.readouterr().err
    assert sentinel.read_text() == "previous result"
