"""SFT prep: trajectories -> conversational rows, filtered by the hidden grader."""

import json

import pytest

from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.prepare_sft import (
    extract_task_id,
    hidden_grader_passes,
    prepare,
    to_sft_messages,
)
from competition.patchproof.tasks import write_tasks
from competition.patchproof.teacher_smoke import SYSTEM_PROMPT
from competition.patchproof.tool_schemas import PATCHPROOF_TOOL_NAMES, PATCHPROOF_TOOL_SCHEMAS

pytestmark = pytest.mark.cpu


def _episode(task_id: str, submission: str, reward: float = 1.0, info_extra=None) -> dict:
    info = {"patch_submission": submission, "exploitfix": reward, "patchproof_reason": "all hidden checks passed"}
    info.update(info_extra or {})
    return {
        "type": "episode",
        "id": None,
        "messages": [
            {"role": "user", "content": f"Repair service.py.\nTask: {task_id}\nCanary: x\n..."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "submit_patch", "arguments": '{"path": "service.py"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": "Submission recorded: N characters",
                "name": "submit_patch",
            },
            {"role": "assistant", "content": "Final answer: patched.", "thinking": "SECRET CHAIN OF THOUGHT"},
        ],
        "info": info,
        "total_reward": reward,
    }


def _write_tasks(tmp_path, templates):
    tasks = [to_task(template, index, "train") for index, template in enumerate(templates)]
    write_tasks(tasks, tmp_path / "train.jsonl")
    return tasks


def test_extract_task_id_reads_the_prompt():
    assert extract_task_id(_episode("patchproof-sql_injection-000", "x")) == "patchproof-sql_injection-000"


def test_to_sft_messages_keeps_the_last_answers_reasoning_and_prepends_system():
    episode = {
        "messages": [
            {"role": "assistant", "content": "done", "thinking": "why", "reasoning_content": "why"},
            {"role": "system", "content": "stray system"},
        ]
    }
    messages = to_sft_messages(episode, "SYSTEM")
    assert messages[0] == {"role": "system", "content": "SYSTEM"}
    # The last answer renders on the final channel with its reasoning; the stray system turn is dropped.
    assert messages[1] == {"role": "assistant", "content": "done", "thinking": "why"}


def test_prepare_keeps_only_hidden_grader_passes(tmp_path):
    template = build_templates(["idor_authz"], 1, seed=3)[0]
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    task = _write_tasks(tasks_dir, [template])[0]
    good = _episode(task["task_id"], task["reference_fix"])
    bad = _episode(task["task_id"], task["vulnerable_source"])
    no_task = _episode("patchproof-unknown-000", task["reference_fix"])
    no_submission = _episode(task["task_id"], None)
    no_submission["info"] = {}

    trajectories = tmp_path / "traj.jsonl"
    with trajectories.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "meta", "system_prompt": "SYSTEM", "tools": []}) + "\n")
        for episode in (good, bad, no_task, no_submission):
            handle.write(json.dumps(episode) + "\n")

    summary = prepare(trajectories, tasks_dir, tmp_path / "out" / "train.jsonl")

    assert summary["episodes"] == 4
    assert summary["kept"] == 2  # D1: one row per assistant turn (submit_patch call, then the final answer)
    assert summary["no_task"] == 1
    assert summary["no_submission"] == 1
    assert summary["grader_fail"] == 1
    assert summary["dropped"] == 3

    rows = [json.loads(line) for line in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert [row["turn_index"] for row in rows] == [0, 1]
    assert rows[0]["task_id"] == rows[1]["task_id"] == task["task_id"]
    for row in rows:
        # The environment's own system prompt, never the one the trajectory's meta line records.
        assert row["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        # Every kept row carries the environment's full tool list for `tools_field: tools`.
        assert row["tools"] == PATCHPROOF_TOOL_SCHEMAS
    # The submit_patch turn is row 0, closed by its tool reply; the final answer is row 1 with the call bare.
    assert any(m.get("role") == "assistant" and m.get("tool_calls") for m in rows[0]["messages"])
    assert rows[0]["messages"][-1]["role"] == "tool"
    assert rows[1]["messages"][-1] == {
        "role": "assistant",
        "content": "Final answer: patched.",
        "thinking": "SECRET CHAIN OF THOUGHT",
    }
    # The submit_patch turn is bare in the final-answer row: its call kept, its content emptied.
    assert rows[1]["messages"][2]["role"] == "assistant"
    assert rows[1]["messages"][2]["content"] == "" and rows[1]["messages"][2]["tool_calls"]


def test_prepare_drops_a_final_turn_row_without_reasoning_and_keeps_the_tool_call_rows(tmp_path):
    template = build_templates(["idor_authz"], 1, seed=3)[0]
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    task = _write_tasks(tasks_dir, [template])[0]
    silent = _episode(task["task_id"], task["reference_fix"])
    del silent["messages"][-1]["thinking"]
    trajectories = tmp_path / "traj.jsonl"
    with trajectories.open("w", encoding="utf-8") as handle:
        for episode in (_episode(task["task_id"], task["reference_fix"]), silent):
            handle.write(json.dumps(episode) + "\n")

    summary = prepare(trajectories, tasks_dir, tmp_path / "out" / "train.jsonl")

    assert summary["final_turn_no_reasoning"] == 1
    assert summary["kept"] == 3  # the reasoned episode's 2 rows, the silent episode's submit_patch row
    assert summary["dropped"] == 0
    rows = [json.loads(line) for line in (tmp_path / "out" / "train.jsonl").read_text().splitlines()]
    assert [row["turn_index"] for row in rows] == [0, 1, 0]
    assert rows[2]["messages"][-1]["role"] == "tool"


def test_tool_schemas_are_the_environment_tools():
    # The environment registers exactly these six tools (see environment.py's __init__):
    # three workspace file tools, one code tool, and run_tests + submit_patch.
    assert PATCHPROOF_TOOL_NAMES == (
        "read_file",
        "write_file",
        "list_files",
        "run_code",
        "run_tests",
        "submit_patch",
    )
    for schema in PATCHPROOF_TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert schema["function"]["name"]
        assert "parameters" in schema["function"]
        assert schema["function"]["parameters"]["type"] == "object"


def test_hidden_grader_passes_paths_exploitfix_and_pq():
    exploitfix = to_task(build_templates(["idor_authz"], 1, seed=3)[0], 0, "train")
    assert hidden_grader_passes(exploitfix, exploitfix["reference_fix"])
    assert not hidden_grader_passes(exploitfix, exploitfix["vulnerable_source"])
    pq = to_task(build_templates(["pq_kem_rsa"], 1, seed=3)[0], 0, "train")
    assert hidden_grader_passes(pq, pq["reference_fix"])
    assert not hidden_grader_passes(pq, pq["vulnerable_source"])


@pytest.mark.parametrize("stored_split", ["sealed", "train"])
def test_prepare_drops_sealed_tasks_and_counts_leak(tmp_path, stored_split):
    # A sealed-family task (ssrf is sealed-only) referenced by an episode must be dropped and
    # counted, never kept as an SFT row: also when its record predates the seal and says "train".
    sealed_task = to_task(build_templates(["ssrf"], 1, seed=5)[0], 0, stored_split)
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    write_tasks([sealed_task], tasks_dir / "sealed.jsonl")
    episode = _episode(sealed_task["task_id"], sealed_task["reference_fix"])

    trajectories = tmp_path / "traj.jsonl"
    with trajectories.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "meta", "system_prompt": "SYSTEM"}) + "\n")
        handle.write(json.dumps(episode) + "\n")

    summary = prepare(trajectories, tasks_dir, tmp_path / "out" / "train.jsonl")
    assert summary["sealed_leak"] == 1
    assert summary["kept"] == 0
    assert summary["dropped"] == 1
    assert not (tmp_path / "out" / "train.jsonl").exists() or (tmp_path / "out" / "train.jsonl").stat().st_size == 0
