"""D7 SFT prep: the teacher's reasoning lands where the harmony template renders it, only short hidden-grader passes
become rows, the grades run in parallel, and the teacher-only prompt addendum never reaches a row."""

import json
import threading

import pytest

from competition.patchproof import prepare_sft
from competition.patchproof import teacher_smoke as ts
from competition.patchproof.environment import PATCHPROOF_SYSTEM_PROMPT
from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.prepare_sft import prepare, to_sft_messages
from competition.patchproof.tasks import task_prompt, write_tasks

pytestmark = pytest.mark.cpu


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def _passing_episode(task: dict, extra_reads: int = 0) -> dict:
    """read_file (``extra_reads`` more times), write_file with the reference fix, submit_patch, a final answer."""
    messages = [{"role": "user", "content": task_prompt(task)}]
    for index in range(1 + extra_reads):
        messages += [
            {
                "role": "assistant",
                "content": "",
                "thinking": f"read {index}",
                "reasoning_content": f"read {index}",
                "tool_calls": [_call(f"r{index}", "read_file", {"path": "service.py"})],
            },
            {"role": "tool", "tool_call_id": f"r{index}", "name": "read_file", "content": task["vulnerable_source"]},
        ]
    messages += [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [_call("w", "write_file", {"path": "service.py", "content": task["reference_fix"]})],
        },
        {"role": "tool", "tool_call_id": "w", "name": "write_file", "content": "wrote service.py"},
        {"role": "assistant", "content": "", "tool_calls": [_call("s", "submit_patch", {"path": "service.py"})]},
        {"role": "tool", "tool_call_id": "s", "name": "submit_patch", "content": "Submission recorded."},
        {"role": "assistant", "content": "Patched.", "thinking": "Submitted."},
    ]
    return {"type": "episode", "messages": messages, "info": {"patch_submission": task["reference_fix"]}}


def _write(tmp_path, task: dict, episodes: list[dict], system_prompt: str = "STALE META PROMPT"):
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir(exist_ok=True)
    write_tasks([task], tasks_dir / "train.jsonl")
    trajectories = tmp_path / "traj.jsonl"
    with trajectories.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"type": "meta", "system_prompt": system_prompt}) + "\n")
        for episode in episodes:
            handle.write(json.dumps(episode) + "\n")
    return trajectories, tasks_dir


def _rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def task():
    return to_task(build_templates(["idor_authz"], 1, seed=3)[0], 0, "train")


def test_tool_call_turns_carry_the_reasoning_as_content_and_the_last_answer_as_thinking():
    read, write = (
        _call("1", "read_file", {"path": "service.py"}),
        _call("2", "write_file", {"path": "a", "content": "b"}),
    )
    episode = {
        "messages": [
            {"role": "system", "content": "teacher system"},
            {"role": "user", "content": "Task: t"},
            {"role": "assistant", "content": "", "thinking": "R1", "reasoning_content": "R1", "tool_calls": [read]},
            {"role": "tool", "tool_call_id": "1", "name": "read_file", "content": "src"},
            # Only the SGLang spelling, beside text the call turn carried itself.
            {"role": "assistant", "content": "Note.", "reasoning_content": "R2", "tool_calls": [write]},
            {"role": "tool", "tool_call_id": "2", "name": "write_file", "content": "wrote"},
            {"role": "assistant", "content": "Done.", "thinking": "R3", "reasoning_content": "R3"},
        ]
    }
    messages = to_sft_messages(episode, "SYSTEM")
    assert messages == [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "Task: t"},
        {"role": "assistant", "content": "R1", "tool_calls": [read]},
        {"role": "tool", "tool_call_id": "1", "name": "read_file", "content": "src"},
        {"role": "assistant", "content": "R2\n\nNote.", "tool_calls": [write]},
        {"role": "tool", "tool_call_id": "2", "name": "write_file", "content": "wrote"},
        {"role": "assistant", "content": "Done.", "thinking": "R3"},
    ]


def test_a_last_answer_without_reasoning_still_renders_on_the_final_channel():
    messages = to_sft_messages(
        {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]}, "SYSTEM"
    )
    assert messages[-1] == {"role": "assistant", "content": "a", "thinking": ""}


def test_a_row_ending_on_a_tool_reply_gets_no_thinking():
    call = _call("1", "submit_patch", {})
    episode = {
        "messages": [
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "thinking": "R", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "1", "name": "submit_patch", "content": "ok"},
        ]
    }
    messages = to_sft_messages(episode, "SYSTEM")
    assert messages[2] == {"role": "assistant", "content": "R", "tool_calls": [call]}
    assert not any("thinking" in message for message in messages)


def test_only_passes_within_the_turn_limit_become_rows(tmp_path, task):
    over = _passing_episode(task, extra_reads=7)  # 8 reads + write + submit + answer = 11 assistant turns
    exact = _passing_episode(task, extra_reads=6)  # 10 assistant turns
    trajectories, tasks_dir = _write(tmp_path, task, [over, exact])

    summary = prepare(trajectories, tasks_dir, tmp_path / "out.jsonl")
    # D1: one row per assistant turn, so the 10-turn pass yields 10 rows and the 11-turn pass is dropped whole.
    assert (summary["kept"], summary["over_max_turns"], summary["dropped"]) == (10, 1, 1)
    rows = _rows(tmp_path / "out.jsonl")
    assert [row["turn_index"] for row in rows] == list(range(10))
    assert sum(m["role"] == "assistant" for m in rows[-1]["messages"]) == 10

    summary = prepare(trajectories, tasks_dir, tmp_path / "out.jsonl", max_turns=11)
    assert (summary["kept"], summary["over_max_turns"]) == (10 + 11, 0)


def test_a_turn_with_two_calls_drops_the_episode(tmp_path, task):
    split = _passing_episode(task)
    messages = split["messages"]
    # write_file and submit_patch in one turn: the harmony template renders only the first call, and the
    # "Submission recorded." reply would render as a second write_file reply.
    joint_turn = dict(messages[3], tool_calls=messages[3]["tool_calls"] + messages[5]["tool_calls"])
    joint = dict(split, messages=messages[:3] + [joint_turn, messages[4], messages[6], messages[7]])
    trajectories, tasks_dir = _write(tmp_path, task, [joint, split])

    summary = prepare(trajectories, tasks_dir, tmp_path / "out.jsonl")
    assert (summary["kept"], summary["multi_call"], summary["dropped"]) == (4, 1, 1)
    rows = _rows(tmp_path / "out.jsonl")
    assert [row["turn_index"] for row in rows] == [0, 1, 2, 3]
    assert sum(m["role"] == "assistant" for m in rows[-1]["messages"]) == 4


def _insert_after_first_tool_reply(episode: dict, message: dict) -> dict:
    messages = episode["messages"]
    first_tool = next(index for index, m in enumerate(messages) if m.get("role") == "tool")
    return dict(episode, messages=messages[: first_tool + 1] + [message] + messages[first_tool + 1 :])


def test_a_recovered_cut_turn_or_its_nudge_drops_the_episode(tmp_path, task):
    good = _passing_episode(task)
    cut = _insert_after_first_tool_reply(good, {"role": "assistant", "content": ""})
    nudged = _insert_after_first_tool_reply(good, {"role": "user", "content": "Your previous reply was cut off."})
    trajectories, tasks_dir = _write(tmp_path, task, [cut, nudged, good])

    summary = prepare(trajectories, tasks_dir, tmp_path / "out.jsonl")
    # A non-final assistant turn without a tool call, and an extra user turn, are both recovery noise (D1).
    assert summary["recovered"] == 2 and summary["dropped"] == 2
    rows = _rows(tmp_path / "out.jsonl")
    assert [row["turn_index"] for row in rows] == [0, 1, 2, 3]  # only the clean pass yields rows


def test_the_turn_limit_defaults_to_ten_on_the_command_line(monkeypatch):
    seen = {}
    monkeypatch.setattr(prepare_sft, "prepare", lambda *args, **kwargs: seen.update(kwargs) or {})
    monkeypatch.setattr("sys.argv", ["prepare_sft", "--trajectories", "t", "--tasks_dir", "d"])
    prepare_sft.main()
    assert seen["max_turns"] == 10
    monkeypatch.setattr("sys.argv", ["prepare_sft", "--trajectories", "t", "--tasks_dir", "d", "--max_turns", "6"])
    prepare_sft.main()
    assert seen["max_turns"] == 6


def test_episodes_are_graded_in_parallel_and_rows_keep_file_order(tmp_path, task, monkeypatch):
    # Two grades must be in flight at once to pass the barrier; a serial loop breaks it after its timeout.
    barrier = threading.Barrier(2, timeout=20)
    graded = []

    def grade_both(task, submission, backend):
        barrier.wait()
        graded.append(backend)
        return True

    monkeypatch.setattr(prepare_sft, "hidden_grader_passes", grade_both)
    first, second = _passing_episode(task), _passing_episode(task, extra_reads=1)
    trajectories, tasks_dir = _write(tmp_path, task, [first, second])
    summary = prepare(trajectories, tasks_dir, tmp_path / "out.jsonl")
    assert summary["kept"] == 9 and graded == ["bubblewrap", "bubblewrap"]
    rows = _rows(tmp_path / "out.jsonl")
    assert [sum(m["role"] == "assistant" for m in row["messages"]) for row in rows] == [1, 2, 3, 4, 1, 2, 3, 4, 5]


def test_the_hidden_grade_runs_in_its_own_process(task, monkeypatch):
    calls = []
    monkeypatch.setattr(
        prepare_sft,
        "grade_in_process",
        lambda function, task, source, backend: calls.append((function, backend)) or {"passed": True},
    )
    assert prepare_sft.hidden_grader_passes(task, "src")
    assert calls == [("grade", "bubblewrap")]


def test_the_teacher_addendum_reaches_the_teacher_and_never_an_sft_row(tmp_path, task, monkeypatch):
    replies = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "reasoning": "Two routes reach the lookup; patch both.",
                            "tool_calls": [
                                _call("1", "write_file", {"path": "service.py", "content": task["reference_fix"]})
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "reasoning_content": "Attack checks pass on both routes.",
                            "tool_calls": [_call("2", "submit_patch", {})],
                        }
                    }
                ]
            },
            {"choices": [{"message": {"content": "Patched both routes.", "reasoning": "Submitted."}}]},
        ]
    )
    sent = []

    def chat(base_url, api_key, model, messages):
        sent.append(json.loads(json.dumps(messages)))
        return next(replies)

    monkeypatch.setattr(ts, "chat", chat)
    record, _usage = ts.play_task("u", "k", "m", task)
    assert record["total_reward"] == 1.0

    # The teacher's own instructions carry the addendum; the parity-tested prompt does not.
    assert ts.TEACHER_ADDENDUM not in ts.SYSTEM_PROMPT
    assert sent[0][0] == {"role": "system", "content": ts.SYSTEM_PROMPT + "\n\n" + ts.TEACHER_ADDENDUM}
    for needle in ("every route", "run_code", "submit_patch", "inspect.signature", "round trip"):
        assert needle in ts.TEACHER_ADDENDUM, needle
    # The reasoning is recorded for SFT and, as before, never sent back to the teacher.
    assert not any("thinking" in message or "reasoning_content" in message for turn in sent for message in turn)

    trajectories, tasks_dir = _write(tmp_path, task, [dict(record, index=0)], system_prompt=ts.SYSTEM_PROMPT)
    assert prepare(trajectories, tasks_dir, tmp_path / "out.jsonl")["kept"] == 3  # D1: one row per assistant turn
    text = (tmp_path / "out.jsonl").read_text(encoding="utf-8")
    assert ts.TEACHER_ADDENDUM not in text and "Teacher method" not in text
    rows = _rows(tmp_path / "out.jsonl")
    assert [row["turn_index"] for row in rows] == [0, 1, 2]
    # The final row carries the whole trajectory: earlier tool turns bare, the final answer with its reasoning.
    messages = rows[-1]["messages"]
    assert messages[0] == {"role": "system", "content": PATCHPROOF_SYSTEM_PROMPT}
    assert [m["content"] for m in messages if m["role"] == "assistant"] == ["", "", "Patched both routes."]
    assert all(
        m.get("tool_calls") and m.get("content") == ""
        for m in messages
        if m["role"] == "assistant" and m is not messages[-1]
    )
    assert messages[-1]["thinking"] == "Submitted."


def test_the_pq_hint_is_teacher_only_and_never_an_sft_row(tmp_path, task, monkeypatch):
    pq_task = dict(task, family="pq_kem_rsa")
    sent = []

    def chat(base_url, api_key, model, messages):
        sent.append(json.loads(json.dumps(messages)))
        return {"choices": [{"message": {"content": "No patch.", "reasoning": "Stop."}}]}

    monkeypatch.setattr(ts, "chat", chat)
    ts.play_task("u", "k", "m", pq_task)
    system = sent[0][0]["content"]
    assert system == ts.teacher_system_prompt(pq_task)
    assert system == "\n\n".join([ts.SYSTEM_PROMPT, ts.TEACHER_ADDENDUM, ts.PQ_TEACHER_ADDENDA["pq_kem_rsa"]])
    for needle in ("MLKEM768PrivateKey.from_seed_bytes", "public_bytes_raw", "1088", "ValueError"):
        assert needle in system, needle
    # Other families get no hint, and each PQ family gets its own; the hint is in no shared prompt.
    assert ts.teacher_system_prompt(task) == ts.SYSTEM_PROMPT + "\n\n" + ts.TEACHER_ADDENDUM
    assert ts.PQ_TEACHER_ADDENDA["pq_kem_ecdh"] != ts.PQ_TEACHER_ADDENDA["pq_kem_rsa"]
    for hint in ts.PQ_TEACHER_ADDENDA.values():
        assert hint not in ts.SYSTEM_PROMPT and hint not in PATCHPROOF_SYSTEM_PROMPT
        assert hint not in ts.TEACHER_ADDENDUM

    # An episode recorded with the hint in its system message becomes rows that carry only the standard prompt.
    episode = _passing_episode(task)
    episode["messages"].insert(0, {"role": "system", "content": system})
    trajectories, tasks_dir = _write(tmp_path, task, [episode], system_prompt=ts.SYSTEM_PROMPT)
    assert prepare(trajectories, tasks_dir, tmp_path / "out.jsonl")["kept"] > 0
    text = (tmp_path / "out.jsonl").read_text(encoding="utf-8")
    assert "Post-quantum hint" not in text and "from_seed_bytes" not in text and "Teacher method" not in text
    for row in _rows(tmp_path / "out.jsonl"):
        assert row["messages"][0] == {"role": "system", "content": PATCHPROOF_SYSTEM_PROMPT}
