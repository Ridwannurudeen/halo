"""generate.py keeps the advisory split: it never empties it and writes its dataset rows."""

import json
import shutil
import sys
from pathlib import Path

import pytest

import competition.patchproof.generate as generate_module
from competition.patchproof.split import split_for_family
from competition.patchproof.tasks import load_tasks

pytestmark = pytest.mark.cpu

ADVISORY_SAMPLE = Path(__file__).resolve().parents[1] / "advisory" / "samples" / "advisory-sample.jsonl"


def _generate(monkeypatch, output: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["generate", "--output", str(output), "--sample", "--skip-validation"])
    generate_module.main()


def test_advisory_families_split_to_advisory():
    assert split_for_family("advisory_sql_injection") == "advisory"
    assert split_for_family("sql_injection") == "train"


def test_generate_leaves_the_advisory_split_alone_without_a_master(monkeypatch, tmp_path):
    tasks_file = tmp_path / "tasks" / "advisory.jsonl"
    tasks_file.parent.mkdir(parents=True)
    tasks_file.write_text("kept\n", encoding="utf-8")
    _generate(monkeypatch, tmp_path)
    assert tasks_file.read_text(encoding="utf-8") == "kept\n"
    assert not (tmp_path / "datasets" / "advisory.jsonl").exists()


def test_generate_writes_advisory_tasks_and_dataset_from_the_master(monkeypatch, tmp_path):
    master = tmp_path / "advisory" / "advisory.jsonl"
    master.parent.mkdir(parents=True)
    shutil.copyfile(ADVISORY_SAMPLE, master)
    expected = load_tasks(master)
    _generate(monkeypatch, tmp_path)
    assert load_tasks(tmp_path / "tasks" / "advisory.jsonl") == expected
    rows = [
        json.loads(line)
        for line in (tmp_path / "datasets" / "advisory.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["task_id"] for row in rows] == [task["task_id"] for task in expected]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["advisory"]["total"] == len(expected)
    assert manifest["advisory_families"] == sorted({task["family"] for task in expected})
