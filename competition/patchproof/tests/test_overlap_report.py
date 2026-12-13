"""Within-split source-duplicate detection (the seed-variation check behind --intra)."""

import pytest

from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.overlap_report import compare_fresh, report_intra, structural_hash
from competition.patchproof.tasks import write_tasks

pytestmark = pytest.mark.cpu


def test_report_intra_flags_identical_source(tmp_path):
    # Two indices built from one template share the same vulnerable source, which is
    # exactly the "variation failed" signal the intra mode must catch.
    template = build_templates(["regex_dos"], 1, seed=42)[0]
    write_tasks([to_task(template, 0, "sealed"), to_task(template, 1, "sealed")], tmp_path / "sealed.jsonl")
    result = report_intra(tmp_path)
    assert not result["clean"]
    assert [entry["task_id"] for entry in result["intra_split_duplicates"]] == ["patchproof-regex_dos-001"]


def test_report_intra_clean_when_seed_varies_source(tmp_path):
    # Distinct variants (different index -> different tag) must not be flagged.
    templates = build_templates(["regex_dos"], 8, seed=42)
    write_tasks([to_task(template, i, "sealed") for i, template in enumerate(templates)], tmp_path / "sealed.jsonl")
    result = report_intra(tmp_path)
    assert result["clean"], result["intra_split_duplicates"]


def _near_copy(task: dict, task_id: str) -> dict:
    # The same task with its first function renamed: byte-different, structurally identical.
    renamed = {key: task[key].replace("def ", "def x_", 1) for key in ("vulnerable_source", "reference_fix")}
    return {**task, **renamed, "task_id": task_id}


def test_report_intra_flags_near_duplicates(tmp_path):
    template = build_templates(["template_injection"], 1, seed=42)[0]
    original = to_task(template, 0, "sealed")
    write_tasks([original, _near_copy(original, "patchproof-template_injection-001")], tmp_path / "sealed.jsonl")
    result = report_intra(tmp_path)
    assert not result["clean"]
    assert result["intra_split_duplicates"] == []
    assert [entry["task_id"] for entry in result["intra_split_near_duplicates"]] == [
        "patchproof-template_injection-001"
    ]
    assert result["structural_matches"]["sealed"] == 1


def test_structural_hash_ignores_names_and_constants():
    left = "SECRET = 'a-1'\ndef render(name):\n    return SECRET + name\n"
    right = "TOKEN = 'zz-9'\ndef show(user):\n    return TOKEN + user\n"
    assert structural_hash(left) == structural_hash(right)
    assert structural_hash(left) != structural_hash(left.replace("+", "*"))


def test_compare_fresh_flags_identical_and_near_tasks():
    published = [to_task(t, i, "sealed") for i, t in enumerate(build_templates(["template_injection"], 2, seed=42))]
    fresh = [published[0], _near_copy(published[1], published[1]["task_id"])]
    result = compare_fresh(published, fresh)
    assert not result["clean"]
    assert result["identical_sources"] == [published[0]["task_id"]]
    assert result["identical_prompts"] == [published[0]["task_id"]]
    assert published[1]["task_id"] in [entry["task_id"] for entry in result["near_duplicates"]]


def test_compare_fresh_is_clean_for_a_new_seed():
    published = [to_task(t, i, "sealed") for i, t in enumerate(build_templates(["regex_dos"], 6, seed=42))]
    fresh = [to_task(t, i, "sealed") for i, t in enumerate(build_templates(["regex_dos"], 6, seed=43))]
    result = compare_fresh(published, fresh)
    assert result["clean"], result
