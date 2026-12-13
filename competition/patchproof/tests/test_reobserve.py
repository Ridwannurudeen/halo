"""Replay saved teacher observations without requesting a new assistant response."""

import copy
import json
from pathlib import Path

import pytest

from competition.patchproof import reobserve as ro
from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.tasks import task_prompt, write_tasks

pytestmark = pytest.mark.cpu


def episode(task, calls, submission):
    messages = [{"role": "user", "content": task_prompt(task)}]
    for index, (name, arguments) in enumerate(calls):
        messages.extend(
            [
                {
                    "role": "assistant",
                    "thinking": "unchanged reasoning",
                    "tool_calls": [{"id": str(index), "function": {"name": name, "arguments": json.dumps(arguments)}}],
                },
                {"role": "tool", "tool_call_id": str(index), "name": name, "content": "old reply"},
            ]
        )
    messages.append({"role": "assistant", "thinking": "done reasoning", "content": "done"})
    return {"type": "episode", "messages": messages, "info": {"patch_submission": submission}}


@pytest.fixture
def task():
    return to_task(build_templates(["idor_authz"], 1, 3)[0], 0, "train")


def test_replay_uses_fresh_jailed_workspace_and_preserves_assistant(task, monkeypatch):
    original = episode(
        task,
        [("write_file", {"path": "service.py", "content": task["reference_fix"]}), ("submit_patch", {})],
        task["reference_fix"],
    )
    before = copy.deepcopy(original)
    monkeypatch.setattr(ro, "chat", lambda *a, **k: pytest.fail("no API calls"), raising=False)
    replayed, changes = ro.reobserve_episode(original, task)
    assert original == before
    assert [m for m in replayed["messages"] if m["role"] == "assistant"] == [
        m for m in original["messages"] if m["role"] == "assistant"
    ]
    assert changes == {"write_file": 1, "submit_patch": 1}
    assert not replayed.get("reobserve_submit_refused")
    assert not replayed.get("reobserve_submission_changed")
    assert task["reference_fix"] in replayed["messages"][-2]["content"]
    fresh = episode(task, [("submit_patch", {})], task["vulnerable_source"])
    assert not ro.reobserve_episode(fresh, task)[0].get("reobserve_submission_changed")


@pytest.mark.parametrize("code", ["   ", "def broken(:"])
def test_refused_submission_is_flagged(task, code):
    original = episode(task, [("write_file", {"path": "service.py", "content": code}), ("submit_patch", {})], code)
    replayed, _ = ro.reobserve_episode(original, task)
    assert replayed["reobserve_submit_refused"] is True
    assert replayed["reobserve_submission_changed"] is True
    assert replayed["messages"][-2]["content"].startswith("Error:")


def test_empty_submit_path_never_silently_captures_service(task):
    original = episode(task, [("submit_patch", {"path": ""})], task["vulnerable_source"])
    replayed, _ = ro.reobserve_episode(original, task)
    assert replayed["reobserve_submit_refused"] and replayed["reobserve_submission_changed"]
    assert replayed["messages"][-2]["content"] == "Error: unsafe session file path: ''"


def test_tool_calls_run_in_order_in_the_jail(task):
    original = episode(
        task,
        [
            (
                "run_code",
                {
                    "code": "import os, pathlib; print(pathlib.Path('/etc/hostname').exists()); print(any('KEY' in k for k in os.environ)); pathlib.Path('marker').write_text('ok')"
                },
            ),
            ("read_file", {"path": "marker"}),
            ("submit_patch", {}),
        ],
        "recorded differently",
    )
    replayed, changes = ro.reobserve_episode(original, task)
    replies = [m["content"] for m in replayed["messages"] if m["role"] == "tool"]
    assert replies[0] == "False\nFalse" and replies[1] == "ok"
    assert replayed["reobserve_submission_changed"]
    assert changes == {"run_code": 1, "read_file": 1, "submit_patch": 1}


def test_run_preserves_records_and_counts_flags(tmp_path, task):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    write_tasks([task], tasks / "train.jsonl")
    good = episode(task, [("submit_patch", {})], task["vulnerable_source"])
    bad = episode(task, [("submit_patch", {"path": ""})], task["vulnerable_source"])
    records = [{"type": "meta", "model": "saved"}, good, {"type": "meta", "model": "saved2"}, bad]
    source, output = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    source.write_text("".join(json.dumps(r) + "\n" for r in records))
    summary = ro.reobserve(source, tasks, output, workers=2)
    assert summary["episodes"] == 2
    assert summary["tool_messages_changed"] == 2
    assert summary["tool_messages_changed_by_tool"] == {"submit_patch": 2}
    assert summary["reobserve_submit_refused"] == summary["reobserve_submission_changed"] == 1
    written = [json.loads(line) for line in output.read_text().splitlines()]
    assert written[0] == records[0] and written[2] == records[2]
    assert json.loads(Path(str(output) + ".summary.json").read_text()) == summary


def test_mismatched_tool_reply_is_an_error(task):
    original = episode(task, [("submit_patch", {})], task["vulnerable_source"])
    original["messages"][2]["tool_call_id"] = "wrong"
    with pytest.raises(ValueError, match="tool_call_id"):
        ro.reobserve_episode(original, task)
