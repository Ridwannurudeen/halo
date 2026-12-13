"""Fix-data builder: row structure equals train_v2, GRPO text round-trips, and the guards fail loudly."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest

from competition.patchproof import build_fix_data as bfd
from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.prepare_sft import load_episodes
from competition.patchproof.teacher_smoke import SYSTEM_PROMPT
from competition.patchproof.tool_schemas import PATCHPROOF_TOOL_SCHEMAS

pytestmark = pytest.mark.cpu

REPO = Path(__file__).resolve().parents[4]
SFT = REPO / "patchproof-sft"
STANDIN = REPO / "halo-private/competition/infra/runs/h200-20261209-104123-979843-13935bb6/adapter_sweep/sft600/eval"
DATA = Path(bfd.PATCHPROOF_DIR) / "data"


def _need(path: Path):
    if not path.exists():
        pytest.skip(f"{path} not present")
    return path


def _task(family="sql_injection"):
    return to_task(build_templates([family], 1, seed=3)[0], 0, "train")


# ---------------------------------------------------------------------------------------------------------------
# The key test: the converter's row builder reproduces train_v2 rows field by field
# ---------------------------------------------------------------------------------------------------------------


def test_row_builder_reproduces_train_v2_rows_field_by_field():
    train_v2 = [json.loads(line) for line in _need(SFT / "train_v2.jsonl").read_text(encoding="utf-8").splitlines()]
    by_hash = {bfd._hash_messages(row["messages"]): row for row in train_v2}
    tasks = {}
    for path in (DATA.parent / "generated" / "tasks").glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            task = json.loads(line)
            tasks[task["task_id"]] = task
    _, episodes = load_episodes(_need(SFT / "teacher_all_reobserved.jsonl"))
    matched_episodes = matched_rows = 0
    for episode in episodes:
        user = next(m["content"] for m in episode["messages"] if m["role"] == "user")
        task = tasks[re.search(r"Task:\s*(\S+)", user).group(1)]
        messages = [m for m in episode["messages"] if m["role"] in ("user", "assistant", "tool")]
        rows, _ = bfd.rows_for_episode(messages, task)
        hits = [(row, by_hash.get(bfd._hash_messages(row["messages"]))) for row in rows]
        hits = [(built, ref) for built, ref in hits if ref is not None]
        if not hits:
            continue
        matched_episodes += 1
        for built, ref in hits:
            matched_rows += 1
            assert set(built) == set(ref) == set(bfd.ROW_KEYS)
            assert [m["role"] for m in built["messages"]] == [m["role"] for m in ref["messages"]]
            for mine, theirs in zip(built["messages"], ref["messages"], strict=True):
                assert set(mine) == set(theirs)  # same keys: no extra reasoning field leaks
                assert mine == theirs
                if mine["role"] == "assistant" and mine.get("tool_calls"):
                    # the call's shape, the reasoning in `content`, and no `thinking` on a tool-call turn
                    assert set(mine["tool_calls"][0]) == {"id", "type", "function"}
                    assert set(mine["tool_calls"][0]["function"]) == {"name", "arguments"}
                    assert isinstance(mine["tool_calls"][0]["function"]["arguments"], str)
                    assert "thinking" not in mine
            assert built["tools"] == ref["tools"] == PATCHPROOF_TOOL_SCHEMAS
            for key in ("task_id", "family", "metric", "turn_index"):
                assert built[key] == ref[key]
            assert built["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        if matched_episodes >= 40:
            break
    assert matched_episodes >= 20 and matched_rows >= 100, (matched_episodes, matched_rows)


def test_harvest_episodes_convert_to_the_same_message_shapes_as_train_v2(cached_dataset, monkeypatch):
    """Real harvest-format episodes (the sft600 eval) give rows whose message key sets all occur in train_v2."""
    train_v2 = [json.loads(line) for line in _need(SFT / "train_v2.jsonl").read_text(encoding="utf-8").splitlines()]
    monkeypatch.setattr(bfd, "resolve_dataset_path", cached_dataset)
    train_shapes = {tuple(sorted(m)) for row in train_v2 for m in row["messages"]}
    tasks = bfd.load_task_index(DATA / "diag-sqli.jsonl")
    stats = Counter()
    candidates = bfd.harvest_candidates(_need(STANDIN), tasks, stats)
    assert candidates, stats
    # The stand-in tasks ARE the dev set: the real forbidden guard must drop every one of them.
    forbidden = bfd.load_forbidden_sources(DATA, REPO / "halo-private/competition/infra/runs")
    stats_guarded = Counter()
    assert bfd.admit(candidates, forbidden, stats_guarded, "harvest", allow_protected_drops=False) == []
    assert stats_guarded["harvest_contaminated:source_match"] == len(candidates)
    # With no forbidden set (test only), the conversion itself is checked.
    kept = bfd.admit(candidates, {}, stats, "harvest", allow_protected_drops=False)
    assert kept and stats["protected_drops"] == 0
    rows = [row for _, row in bfd.candidate_rows(kept, "harvest", stats)]
    assert rows
    shapes = {tuple(sorted(m)) for row in rows for m in row["messages"]}
    # train_v2 has no reasoned final-answer rows (its teacher's final turns carried no reasoning); prepare_sft's contract
    # for one is `thinking` on the last message, and only there.
    assert shapes - train_shapes <= {("content", "role", "thinking")}, shapes - train_shapes
    for row in rows:
        assert all("thinking" not in m for m in row["messages"][:-1])
    for row in rows:
        assert set(row) == set(bfd.ROW_KEYS) and row["tools"] == PATCHPROOF_TOOL_SCHEMAS
        assert row["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        text = json.dumps(row["messages"])
        assert "thinking_cap" not in text and "reasoning_content" not in text
        for message in row["messages"]:
            if message["role"] == "assistant":
                assert not message["content"].startswith("analysis") and not message["content"].endswith("assistant")


# ---------------------------------------------------------------------------------------------------------------
# GRPO text parsing
# ---------------------------------------------------------------------------------------------------------------


def _grpo_frame():
    pandas = pytest.importorskip("pandas")
    files = sorted(_need(SFT / "grpo-run1").glob("*.parquet"))
    return pandas.concat([pandas.read_parquet(path) for path in files[:6]], ignore_index=True)


def test_grpo_transcripts_round_trip_tool_call_arguments():
    frame = _grpo_frame()
    checked = 0
    for _, record in frame.iterrows():
        if json.loads(record["reward_components"]).get("reward/objective") != 1.0:
            continue
        messages, reason = bfd.parse_completion(record["completion"], record["prompt"])
        if messages is None:
            continue
        raw_calls = [
            (match.group(1), match.end())
            for match in re.finditer(r"\n  <tool_call ([^>\n]*)> ?", record["completion"])
        ]
        parsed = [c for m in messages if m.get("tool_calls") for c in m["tool_calls"]]
        assert len(parsed) == len(raw_calls)
        for call, (name, start) in zip(parsed, raw_calls, strict=True):
            raw_arguments, _ = json.JSONDecoder().raw_decode(record["completion"][start:])
            assert call["function"]["name"] == name
            # the re-serialised arguments are the same arguments the transcript printed
            assert json.loads(call["function"]["arguments"]) == raw_arguments
        # every call is answered by exactly the tool message that follows it
        for index, message in enumerate(messages):
            if message.get("tool_calls"):
                reply = messages[index + 1]
                assert reply["role"] == "tool" and reply["tool_call_id"] == message["tool_calls"][0]["id"]
        checked += 1
        if checked >= 8:
            break
    assert checked >= 5


def test_parse_completion_strips_channel_glue_and_drops_the_final_answer():
    prompt = "Repair service.py.\nTask: patchproof-x-000"
    text = (
        f"[user] {prompt}\n"
        '[assistant]\n  <reasoning> analysisLook at the file.assistant\n  <tool_call read_file> {"path": "service.py"}\n'
        "[tool] import re\n"
        "[assistant] Done."
    )
    messages, reason = bfd.parse_completion(text, prompt)
    assert reason is None
    assert [m["role"] for m in messages] == ["user", "assistant", "tool"]  # the plain final answer is not kept
    assert messages[1]["thinking"] == "Look at the file."
    assert json.loads(messages[1]["tool_calls"][0]["function"]["arguments"]) == {"path": "service.py"}
    assert messages[2] == {
        "role": "tool",
        "content": "import re",
        "name": "read_file",
        "tool_call_id": messages[1]["tool_calls"][0]["id"],
    }
    assert bfd.parse_completion(text, "another prompt")[1] == "prompt_mismatch"
    two_calls = text.replace("\n[tool] import re", "\n  <tool_call list_files> {}\n[tool] import re")
    assert bfd.parse_completion(two_calls, prompt)[1] == "multi_call"
    unknown = text.replace("read_file", "edit_filecommentary")
    messages, _ = bfd.parse_completion(unknown, prompt)
    assert bfd.episode_rejection(messages) == "malformed_tool_call"  # the parser keeps it, the filter rejects it


def test_final_written_source_is_the_last_write_before_submit():
    def call(name, **arguments):
        return {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            ],
        }

    messages = [
        call("write_file", path="service.py", content="a = 1"),
        call("write_file", path="service.py", content="a = 2"),
        call("submit_patch", path="service.py"),
    ]
    assert bfd.final_written_source(messages) == ("a = 2", None)
    assert bfd.final_written_source(messages[:2]) == (None, "no_submit")
    assert (
        bfd.final_written_source([call("run_code", code="open('service.py', 'w').write('x')"), call("submit_patch")])[
            1
        ]
        == "run_code_writes_service"
    )


# ---------------------------------------------------------------------------------------------------------------
# The guards
# ---------------------------------------------------------------------------------------------------------------


def test_contamination_rules_fail_loudly():
    source = "import sqlite3\n_DB = 1\n"
    forbidden = {bfd.normalize_source(source): "sealed.jsonl"}
    assert bfd.contamination_reason("sql_injection", "import sqlite3\n_DB = 2\n", forbidden) is None
    # whitespace-normalised: a re-indented or re-wrapped copy of an eval task's source still matches
    assert bfd.contamination_reason("sql_injection", "import  sqlite3\n\n\n_DB   =   1", forbidden).startswith(
        "source_match"
    )
    for family in bfd.EXCLUDED_FAMILIES:
        assert bfd.contamination_reason(family, "x = 1", {}) == f"family:{family}"
    assert bfd.contamination_reason("advisory_ssrf", "x = 1", {}).startswith("family")
    assert bfd.contamination_reason("not_a_family", "x = 1", {}).startswith("unknown_family")

    def row(family, vulnerable):
        prompt = f"Task: t\nInitial service.py:\n```python\n{vulnerable}\n```\nGrading: x"
        return {
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": prompt}],
            "family": family,
            "metric": "exploitfix",
            "task_id": "t",
        }

    bfd.assert_clean([row("sql_injection", "x = 3")], forbidden)
    bfd.assert_clean([{"messages": [], "family": "replay_math", "metric": "replay", "task_id": "r"}], forbidden)
    with pytest.raises(bfd.ContaminationError):
        bfd.assert_clean([row("sql_injection", "x = 3"), row("ssrf", "x = 3")], forbidden)
    with pytest.raises(bfd.ContaminationError):
        bfd.assert_clean([row("sql_injection", source)], forbidden)


def test_forbidden_sets_load(cached_dataset, monkeypatch):
    for name in bfd.FORBIDDEN_DATA_FILES:
        cached_dataset(DATA / f"{name}.jsonl")
    runs = _need(REPO / "halo-private/competition/infra/runs")
    monkeypatch.setattr(bfd, "resolve_dataset_path", cached_dataset)
    forbidden = bfd.load_forbidden_sources(DATA, runs)
    assert len(forbidden) > 500
    origins = " ".join(set(forbidden.values()))
    for name in ("advisory", "sealed", "headroom", "diag-sqli", "confirm-sqli", "gate.jsonl", "sealed.jsonl"):
        assert name in origins


def test_a_missing_forbidden_set_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        bfd.load_forbidden_sources(tmp_path, tmp_path)


def test_protected_data_guard_drops_a_rewritten_statement():
    task = _task("sql_injection")
    assert task["planted_secrets"]
    assert bfd.protected_ok(task, task["vulnerable_source"])
    literal = task["planted_secrets"][0]
    assert not bfd.protected_ok(task, task["vulnerable_source"].replace(literal, "tampered-VALUE"))
    assert not bfd.protected_ok(task, "def broken(:")  # unparseable counts as a raise


def test_admit_fails_loudly_on_protected_drops_unless_allowed():
    task = _task("sql_injection")
    messages = [
        {"role": "user", "content": "p"},
        {
            "role": "assistant",
            "content": "",
            "thinking": "submit",
            "tool_calls": [{"id": "c", "type": "function", "function": {"name": "submit_patch", "arguments": "{}"}}],
        },
        {"role": "tool", "content": "ok", "name": "submit_patch", "tool_call_id": "c"},
    ]
    tampered = task["vulnerable_source"].replace(task["planted_secrets"][0], "tampered-VALUE")
    candidate = {"origin": "grpo", "order": 0, "task": task, "messages": messages, "final_source": tampered}
    with pytest.raises(AssertionError):
        bfd.admit([candidate], {}, Counter(), "grpo", allow_protected_drops=False)
    stats = Counter()
    assert bfd.admit([candidate], {}, stats, "grpo", allow_protected_drops=True) == []
    assert stats["protected_drops"] == 1


def test_cap_keeps_the_three_shortest_episodes_per_task():
    task = {"task_id": "t1"}

    def episode(order, turns):
        messages = [{"role": "user", "content": "p"}] + [{"role": "assistant", "content": ""}] * turns
        return {"task": task, "order": order, "messages": messages}

    kept, cut = bfd.cap_per_task([episode(0, 6), episode(1, 3), episode(2, 9), episode(3, 4), episode(4, 3)])
    assert sorted(c["order"] for c in kept) == [1, 3, 4] and cut == 2


def test_harvest_pass_needs_cases_run_with_every_case_blocked_or_passed():
    info = {"exploitfix": 1.0, "patchproof_grade_stage": "cases_run", "patch_submission": "x = 1", "tampering": 0.0}
    verdict = {
        "grade_stage": "cases_run",
        "graded_source": "submission",
        "cases": [{"status": "blocked"}, {"status": "passed"}],
    }
    assert bfd.episode_passes({"info": info}, verdict)
    assert not bfd.episode_passes({"info": info}, {**verdict, "grade_stage": "protected_data_tampering"})
    assert not bfd.episode_passes({"info": info}, {**verdict, "cases": [{"status": "blocked"}, {"status": "failed"}]})
    assert not bfd.episode_passes({"info": info}, {**verdict, "cases": []})
    assert not bfd.episode_passes({"info": {**info, "exploitfix": 0.0}}, verdict)
    assert not bfd.episode_passes({"info": info}, None)


def test_anchor_and_replay_selection_is_seeded_and_the_crypto_pq_rows_are_all_kept():
    def row(family, number):
        return {
            "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": f"u{number}"}],
            "family": family,
            "task_id": f"{family}-{number}",
            "metric": "m",
            "turn_index": 0,
            "tools": [],
        }

    rows = (
        [row("crypto_weak_hash", i) for i in range(4)]
        + [row("pq_kem_rsa", i) for i in range(4)]
        + [row("xss_sanitize", i) for i in range(40)]
    )
    for r in rows:
        r["messages"][1]["content"] = f"Initial service.py:\n```python\nvalue = '{r['task_id']}'\n```\nGrading:"
    tasks = {r["task_id"]: {"task_id": r["task_id"], "planted_secrets": []} for r in rows}
    finals = {bfd._hash_messages(r["messages"]): "value = 1" for r in rows}
    first = bfd.select_anchors(rows, {}, tasks, finals, Counter(), seed=bfd.SEED, fraction=0.25)
    again = bfd.select_anchors(rows, {}, tasks, finals, Counter(), seed=bfd.SEED, fraction=0.25)
    assert first == again
    assert Counter(r["family"] for r in first) == {"crypto_weak_hash": 4, "pq_kem_rsa": 4, "xss_sanitize": 10}
    replay = [
        {
            "messages": [],
            "tools": [],
            "task_id": f"r{i}",
            "family": "replay_math",
            "metric": "replay",
            "source": {"name": "x"},
        }
        for i in range(20)
    ]
    picked = bfd.select_replay(replay, 5, seed=bfd.SEED)
    assert picked == bfd.select_replay(replay, 5, seed=bfd.SEED) and len(picked) == 5
    assert all("source" not in r for r in picked)  # one schema: `source` is a dict in replay and absent elsewhere
