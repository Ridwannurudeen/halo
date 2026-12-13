import json

import pytest

from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.tasks import (
    HIDDEN_FIELDS,
    PATCHPROOF_CANARY,
    PUBLIC_FIELDS,
    check_task,
    dataset_row,
    load_tasks,
    public_task,
    task_prompt,
    write_dataset,
    write_tasks,
)

pytestmark = pytest.mark.cpu


def _build_one(family: str) -> dict:
    return to_task(build_templates([family], 1, seed=42)[0], 0, "train")


def test_task_schema_and_canary():
    task = _build_one("sql_injection")
    check_task(task)
    assert task["canary"] == PATCHPROOF_CANARY
    assert task["metric"] == "exploitfix"
    assert len(task["exploit_tests"]) >= 2
    assert task["functional_tests"]
    assert task["split"] in ("train", "sealed", "advisory")
    json.dumps(task, sort_keys=True).encode("ascii")


def test_public_projection_hides_the_reference_and_hidden_tests():
    task = _build_one("crypto_weak_hash")
    public = public_task(task)
    assert set(public) == set(PUBLIC_FIELDS)
    for field in HIDDEN_FIELDS:
        assert field not in public


def test_prompt_carries_only_public_fields():
    task = _build_one("idor_authz")
    prompt = task_prompt(task)
    assert task["task_id"] in prompt
    assert task["canary"] in prompt
    assert task["vulnerable_source"] in prompt
    assert task["reference_fix"] not in prompt
    assert task["exploit_tests"][0] not in prompt


def test_dataset_row_roundtrip(tmp_path):
    task = _build_one("ssrf")
    row = dataset_row(task)
    assert row["prompt"]
    parsed = json.loads(row["task"])
    assert parsed["task_id"] == task["task_id"]
    assert parsed["exploit_tests"] == task["exploit_tests"]
    write_dataset([row], tmp_path / "rows.jsonl")
    write_tasks([task], tmp_path / "tasks.jsonl")
    assert load_tasks(tmp_path / "tasks.jsonl")[0]["task_id"] == task["task_id"]


def test_rejects_missing_canary():
    task = _build_one("path_traversal")
    task["canary"] = "wrong"
    with pytest.raises(ValueError):
        check_task(task)


def test_pq_task_metric_is_pq():
    task = _build_one("pq_kem_rsa")
    assert task["metric"] == "pq"
    assert len(task["exploit_tests"]) >= 2
