"""Fresh hardening commands reject output overrides outside their own artifact tree."""

import sys
from pathlib import Path

import pytest

from competition.patchproof.advisory import bwrap_revalidate, pipeline, rekey
from competition.patchproof.advisory.paths import confine_fresh_paths

pytestmark = pytest.mark.cpu


@pytest.fixture
def hardening_paths(tmp_path, monkeypatch):
    fresh = tmp_path / "generated" / "advisory-fresh"
    fresh.mkdir(parents=True)
    source = tmp_path / "read-only-input.jsonl"
    source.write_text("", encoding="utf-8")
    data = tmp_path / "data" / "advisory-fresh.jsonl"
    monkeypatch.setattr(pipeline, "FRESH_OUTPUT", fresh)
    monkeypatch.setattr(pipeline, "FRESH_DATA", data)
    for module in (rekey, bwrap_revalidate):
        monkeypatch.setattr(module, "FRESH_OUTPUT", fresh)
        monkeypatch.setattr(module, "write_tasks", lambda *args: None)
    monkeypatch.setattr(rekey, "BACKEND", rekey.BACKEND)
    monkeypatch.setattr(bwrap_revalidate, "_bwrap_version", lambda: "test")
    # Even the unfixed commands cannot write to or remove a real first-set artifact.
    monkeypatch.setattr(Path, "mkdir", lambda *args, **kwargs: None)
    monkeypatch.setattr(Path, "rmdir", lambda *args, **kwargs: None)
    monkeypatch.setattr(Path, "write_text", lambda *args, **kwargs: None)
    return fresh, data, source


@pytest.mark.parametrize("module", [rekey, bwrap_revalidate])
@pytest.mark.parametrize("flag", ["--output", "--report", "--sample", "--workdir"])
@pytest.mark.parametrize("destination", ["dataset", "backup", "outside", "traversal"])
def test_fresh_hardening_rejects_explicit_path_overrides(module, flag, destination, hardening_paths, monkeypatch):
    fresh, _, source = hardening_paths
    paths = {
        "dataset": pipeline.ROOT / "competition" / "patchproof" / "generated" / "datasets" / "advisory.jsonl",
        "backup": pipeline.FIRST_SET_BACKUP / "cache" / "drafts" / "must-not-write.json",
        "outside": fresh.parent / "unrelated.jsonl",
        "traversal": fresh / ".." / "datasets" / "advisory.jsonl",
    }
    monkeypatch.setattr(
        sys, "argv", [module.__name__, "--input", str(source), "--fresh", flag, str(paths[destination])]
    )
    with pytest.raises(SystemExit, match="refusing to write"):
        module.main()


def test_fresh_rekey_rejects_split_override(hardening_paths, monkeypatch):
    _, _, source = hardening_paths
    target = pipeline.ROOT / "competition" / "patchproof" / "generated" / "datasets" / "advisory.jsonl"
    monkeypatch.setattr(sys, "argv", ["rekey", "--input", str(source), "--fresh", "--split", str(target)])
    with pytest.raises(SystemExit, match="refusing to write"):
        rekey.main()


@pytest.mark.parametrize("module", [rekey, bwrap_revalidate])
def test_fresh_hardening_accepts_read_only_input_outside_fresh_tree(module, hardening_paths, monkeypatch):
    _, _, source = hardening_paths
    monkeypatch.setattr(sys, "argv", [module.__name__, "--input", str(source), "--fresh"])
    module.main()


@pytest.mark.parametrize("module", [rekey, bwrap_revalidate])
def test_fresh_hardening_accepts_final_data_output(module, hardening_paths, monkeypatch):
    _, data, source = hardening_paths
    monkeypatch.setattr(sys, "argv", [module.__name__, "--input", str(source), "--fresh", "--output", str(data)])
    module.main()


@pytest.mark.parametrize("module", [rekey, bwrap_revalidate])
def test_fresh_hardening_accepts_nested_explicit_paths(module, hardening_paths, monkeypatch):
    fresh, _, source = hardening_paths
    flags = ["--input", str(source), "--fresh"]
    for flag in ("--output", "--report", "--sample", "--workdir"):
        flags.extend([flag, str(fresh / "nested" / flag[2:])])
    if module is rekey:
        flags.extend(["--split", str(fresh / "nested" / "split.jsonl")])
    monkeypatch.setattr(sys, "argv", [module.__name__, *flags])
    module.main()


@pytest.mark.parametrize("module", [rekey, bwrap_revalidate])
def test_fresh_hardening_rejects_final_data_as_workdir(module, hardening_paths, monkeypatch):
    _, data, source = hardening_paths
    monkeypatch.setattr(sys, "argv", [module.__name__, "--input", str(source), "--fresh", "--workdir", str(data)])
    with pytest.raises(SystemExit, match="refusing to write"):
        module.main()


@pytest.mark.parametrize("module", [rekey, bwrap_revalidate])
def test_nonfresh_hardening_preserves_explicit_outputs(module, hardening_paths, monkeypatch):
    fresh, _, source = hardening_paths
    monkeypatch.setattr(
        sys, "argv", [module.__name__, "--input", str(source), "--output", str(fresh.parent / "old.jsonl")]
    )
    module.main()


@pytest.mark.parametrize("kind", ["root", "output", "workdir", "data"])
def test_confinement_rejects_resolved_path_redirection(tmp_path, monkeypatch, kind):
    fresh = tmp_path / "generated" / "advisory-fresh"
    data = tmp_path / "data" / "advisory-fresh.jsonl"
    alias = {"root": fresh, "output": fresh / "alias.jsonl", "workdir": fresh / "work", "data": data}[kind]
    original = Path.resolve

    def redirected(path, *args, **kwargs):
        if path == alias:
            return tmp_path / "outside"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirected)
    with pytest.raises(SystemExit, match="refusing to write"):
        confine_fresh_paths(
            *(() if kind == "workdir" else (alias,)),
            fresh_output=fresh,
            fresh_data=data,
            workdirs=(alias,) if kind == "workdir" else (),
        )
