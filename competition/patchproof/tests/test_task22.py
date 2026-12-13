"""Live teacher parity and refused SFT target regressions."""

import json
import re

import pytest

from competition.patchproof import teacher_smoke as ts
from competition.patchproof.environment import PatchProofEnvironment
from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.prepare_sft import prepare
from competition.patchproof.tasks import write_tasks
from halo.environments.tools.definitions import NativeToolCall

pytestmark = pytest.mark.cpu


def test_teacher_tools_match_live_environment(tmp_path):
    task = to_task(build_templates(["idor_authz"], 1, 3)[0], 0, "train")
    (tmp_path / "service.py").write_text(task["vulnerable_source"])
    env = PatchProofEnvironment(sandbox_backend="local", allow_unsafe_for_tests=True, code_timeout=30)
    trajectory = env._reset_single("", context={"task": task})
    trajectory.info["episode_id"] = 22
    calls = [
        ("read_file", {"path": "service.py"}),
        ("read_file", {"path": "missing.py"}),
        ("read_file", {"path": "../escape.py"}),
        ("write_file", {"path": "../escape.py", "content": "x"}),
        ("write_file", {"path": "nested/tmp.txt", "content": "hello"}),
        ("list_files", {"directory": "nested/"}),
        ("list_files", {"directory": "absent/"}),
        ("run_code", {"code": "print(42)"}),
        ("run_code", {"code": "pass"}),
        ("run_code", {"code": "import os; os.write(1, bytes([255, 13, 10, 65]))"}),
        ("run_code", {"code": "import sys; print('out'); sys.stderr.write('bad'); sys.exit(2)"}),
        ("run_code", {"code": "import sys; sys.exit(2)"}),
        ("run_code", {"code": "import sys; sys.stderr.write('ignored')"}),
        ("run_code", {"code": "print('x' * 20000)"}),
        ("run_tests", {}),
        ("write_file", {"path": "service.py", "content": "def broken(:"}),
        ("submit_patch", {}),
        ("write_file", {"path": "service.py", "content": "   "}),
        ("submit_patch", {}),
        ("write_file", {"path": "service.py", "content": task["reference_fix"]}),
        ("run_tests", {}),
        ("submit_patch", {}),
        ("submit_patch", {"path": ""}),
        ("submit_patch", {"path": "../escape.py"}),
        ("write_file", {"path": "service.py", "content": task["reference_fix"] + "\nglobal forbidden\n"}),
        ("run_tests", {}),
        ("list_files", {}),
    ]
    try:
        assert env.get_tools_schema() == ts.TOOLS
        for name, arguments in calls:
            call = NativeToolCall.from_openai_format(
                {"id": "c", "function": {"name": name, "arguments": json.dumps(arguments)}}
            )
            expected = env._execute_tool_calls([call], trajectory)[0][0].content
            actual = ts.call_tool(name, arguments, tmp_path, task, jail=False)
            # Visible-test workers have independent random directory names in each workspace.
            assert re.sub(r"patchproof-visible-[^/\n]+", "patchproof-visible-TEMP", actual) == re.sub(
                r"patchproof-visible-[^/\n]+", "patchproof-visible-TEMP", expected
            ), (name, arguments, actual, expected)
    finally:
        env.close()


def test_prepare_drops_only_malformed_targets_and_keeps_recovery(tmp_path, monkeypatch):
    task = to_task(build_templates(["idor_authz"], 1, 3)[0], 0, "train")
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    write_tasks([task], tasks / "train.jsonl")
    messages = [{"role": "user", "content": f"Task: {task['task_id']}"}]
    calls = [
        ("run_code", "{not json"),
        ("run_code", "{}"),
        ("hack_tool", "{}"),
        ("run_code", "[]"),
        ("run_code", '{"code": []}'),
        ([], "{}"),
        ({}, "{}"),
        ("run_code", '{"code":"pass"}'),
        ("submit_patch", "{}"),
    ]
    for index, (name, arguments) in enumerate(calls):
        messages += [
            {
                "role": "assistant",
                "thinking": "reason",
                "tool_calls": [{"id": str(index), "function": {"name": name, "arguments": arguments}}],
            },
            {"role": "tool", "tool_call_id": str(index), "content": "reply"},
        ]
    messages.append({"role": "assistant", "content": "done", "thinking": "reason"})
    episode = {"type": "episode", "messages": messages, "info": {"patch_submission": task["reference_fix"]}}
    source, output = tmp_path / "episodes.jsonl", tmp_path / "train.jsonl"
    source.write_text(json.dumps(episode) + "\n")
    monkeypatch.setattr("competition.patchproof.prepare_sft.hidden_grader_passes", lambda *a: True)
    summary = prepare(source, tasks, output)
    assert summary["malformed_tool_call"] == 7
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["turn_index"] for row in rows] == [7, 8, 9]
    assert rows[0]["messages"][2]["tool_calls"][0]["function"]["arguments"] == "{not json"
    for flag in ("reobserve_submit_refused", "reobserve_submission_changed"):
        episode[flag] = True
        source.write_text(json.dumps(episode) + "\n")
        summary = prepare(source, tasks, output)
        assert summary[flag] == 1 and summary["kept"] == 0
        del episode[flag]
