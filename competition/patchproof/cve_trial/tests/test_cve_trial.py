"""CPU tests for the CVE-trial agent loop, pass rule, funnel helpers and JUnit parsing (no Modal, no network)."""

import json

import pytest

from competition.patchproof.cve_trial import agent, funnel
from competition.patchproof.cve_trial.grade import verdict
from competition.patchproof.cve_trial.sandbox import parse_junit, poc_verdict
from competition.patchproof.tool_schemas import PATCHPROOF_TOOL_SCHEMAS

pytestmark = pytest.mark.cpu

CVE = {
    "task_id": "cve-trial-01",
    "package": "demo",
    "vulnerable_commit": "a" * 40,
    "summary": "Path traversal in extract()",
    "class": "path_traversal",
    "source_file": "demo/archive.py",
    "visible_tests": ["tests/test_archive.py"],
}


class FakeWorkspace:
    def __init__(self, files):
        self.files = dict(files)

    def read_file(self, path):
        return self.files.get(path)

    def write_file(self, path, content):
        self.files[path] = content

    def list_files(self):
        return sorted(self.files)

    def run_python(self, code, timeout):
        return 0, "ran\n", "", False

    def run_visible_tests(self, targets, extra=None):
        return "1 passed"


def call(name, arguments, index=0):
    return {"id": f"call-{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def response(content="", calls=None, finish="stop", tokens=10, reasoning="thinking"):
    message = {"content": content, "tool_calls": calls or [], "reasoning_content": reasoning}
    return {"choices": [{"message": message, "finish_reason": finish}], "usage": {"completion_tokens": tokens}}


def scripted(*responses):
    payloads = []
    queue = list(responses)

    def chat(payload):
        payloads.append(json.loads(json.dumps(payload)))
        return queue.pop(0)

    return chat, payloads


def test_payload_matches_the_eval_contract():
    payload = agent.request_payload("m", [], 200012, 7)
    assert payload["tools"] == PATCHPROOF_TOOL_SCHEMAS
    assert (payload["temperature"], payload["top_p"], payload["max_tokens"]) == (1.0, 1.0, 12288)
    assert payload["thinking_token_budget"] == 8192
    assert payload["stop_token_ids"] == [200012]
    assert (payload["top_k"], payload["min_p"], payload["repetition_penalty"]) == (-1, 0.0, 1.0)


def test_a_fix_and_submission_is_recorded_and_ends_on_the_final_answer():
    workspace = FakeWorkspace({"demo/archive.py": "def extract():\n    pass\n"})
    fixed = "def extract():\n    raise ValueError('no')\n"
    chat, payloads = scripted(
        response(calls=[call("write_file", {"path": "demo/archive.py", "content": fixed})]),
        response(calls=[call("run_tests", {})]),
        response(calls=[call("submit_patch", {"path": "demo/archive.py"})]),
        response(content="Done."),
    )
    episode = agent.run_episode(chat, agent.Tools(workspace, CVE), "m", "prompt", 1, 3)
    assert episode.ended == "final_answer"
    assert episode.submission == fixed
    assert episode.submission_path == "demo/archive.py"
    assert episode.turns == 4 and episode.tool_errors == 0
    assert payloads[0]["messages"][0]["content"] == agent.SYSTEM_PROMPT
    assert payloads[1]["messages"][-1]["role"] == "tool"
    assert len({payload["seed"] for payload in payloads}) == 4


def test_submit_patch_defaults_to_the_target_file_and_refuses_a_syntax_error():
    workspace = FakeWorkspace({"demo/archive.py": "def broken(:\n"})
    tools = agent.Tools(workspace, CVE)
    episode = agent.Episode(messages=[])
    result, ok = tools.call("submit_patch", {}, episode)
    assert ok and result.startswith("Error: the submission does not parse")
    assert episode.submission is None


def test_paths_outside_the_workspace_are_tool_errors():
    tools = agent.Tools(FakeWorkspace({}), CVE)
    for path in ("../etc/passwd", "/etc/passwd", "a/../../b"):
        result, ok = tools.call("read_file", {"path": path}, agent.Episode(messages=[]))
        assert not ok and result.startswith("Error:")


def test_unknown_tools_and_bad_arguments_count_as_errors():
    chat, _ = scripted(
        response(calls=[call("rm_rf", {}), {"id": "x", "function": {"name": "read_file", "arguments": "{nope"}}]),
        response(content="Giving up."),
    )
    episode = agent.run_episode(chat, agent.Tools(FakeWorkspace({}), CVE), "m", "p", 1, 1)
    assert episode.tool_errors == 2 and episode.ended == "final_answer"


def test_a_length_cut_turn_never_runs_its_call_and_is_nudged():
    workspace = FakeWorkspace({"demo/archive.py": "x = 1\n"})
    chat, payloads = scripted(
        response(calls=[call("write_file", {"path": "demo/archive.py", "content": "x = 2\n"})], finish="length"),
        response(content="Final."),
    )
    episode = agent.run_episode(chat, agent.Tools(workspace, CVE), "m", "p", 1, 1)
    assert workspace.files["demo/archive.py"] == "x = 1\n"
    assert payloads[1]["messages"][-1] == {"role": "user", "content": agent.LENGTH_CUTOFF_IN_CALL_NUDGE}
    assert episode.length_cutoffs == 1


def test_unproductive_turns_past_the_recovery_cap_end_the_episode():
    chat, _ = scripted(*[response(content="", reasoning="") for _ in range(5)])
    episode = agent.run_episode(chat, agent.Tools(FakeWorkspace({}), CVE), "m", "p", 1, 1)
    assert episode.ended == "unrecovered_empty"
    assert episode.turns == agent.MAX_LENGTH_CUTOFF_RECOVERIES + 1


def test_the_turn_budget_ends_a_tool_loop():
    chat, _ = scripted(*[response(calls=[call("list_files", {})]) for _ in range(agent.MAX_TURNS)])
    episode = agent.run_episode(chat, agent.Tools(FakeWorkspace({"a.py": ""}), CVE), "m", "p", 1, 1)
    assert episode.ended == "max_turns" and episode.turns == agent.MAX_TURNS


def test_observations_are_capped_like_halo():
    text = agent.truncate("x" * (agent.MAX_OBSERVATION_CHARS + 5))
    assert text.endswith("[truncated 5 chars]")


def test_the_task_prompt_names_the_target_and_holds_the_source():
    prompt = agent.task_prompt(CVE, "SOURCE-BODY")
    assert "demo/archive.py" in prompt and "SOURCE-BODY" in prompt and "tests/test_archive.py" in prompt
    assert "Vulnerability class: path_traversal" in prompt


def test_pass_rule_needs_a_blocked_exploit_and_every_baseline_test():
    gate = {"baseline_tests": ["t::a", "t::b"], "regression_tests": ["r::x"]}
    good = verdict("blocked", {"t::a": "passed", "t::b": "passed"}, {"r::x": "passed"}, gate)
    assert good["pass"] and good["strict_pass"]
    loose = verdict("blocked", {"t::a": "passed", "t::b": "passed"}, {"r::x": "failed"}, gate)
    assert loose["pass"] and not loose["strict_pass"]
    assert not verdict("exploited", {"t::a": "passed", "t::b": "passed"}, {}, gate)["pass"]
    assert not verdict("error", {"t::a": "passed", "t::b": "passed"}, {}, gate)["pass"]
    broken = verdict("blocked", {"t::a": "passed"}, {"r::x": "passed"}, gate)
    assert not broken["pass"] and broken["baseline_broken"] == 1


def test_poc_verdict_reads_the_last_json_line():
    assert poc_verdict(0, 'noise\n{"verdict": "blocked"}\n') == "blocked"
    assert poc_verdict(1, '{"verdict": "exploited"}') == "exploited"
    assert poc_verdict(1, "Traceback ...") == "error"
    assert poc_verdict(0, '{"verdict": "broken", "reason": "x"}') == "broken"


def test_junit_parsing():
    xml = (
        '<testsuites><testsuite><testcase classname="t" name="a"/>'
        '<testcase classname="t" name="b"><failure/></testcase>'
        '<testcase classname="t" name="c"><skipped/></testcase>'
        '<testcase classname="t" name="d"><error/></testcase></testsuite></testsuites>'
    )
    assert parse_junit(xml) == {"t::a": "passed", "t::b": "failed", "t::c": "skipped", "t::d": "error"}


def test_funnel_path_classification():
    assert funnel.is_test_path("tests/test_x.py") and funnel.is_test_path("pkg/test_x.py")
    assert funnel.is_source_path("src/pkg/archive.py")
    assert not funnel.is_source_path("docs/conf.py") and not funnel.is_source_path("setup.py")
    assert not funnel.is_source_path("tests/helpers.py")
    refs = funnel.commit_refs(
        {"references": ["https://github.com/o/r/commit/abcdef1", "https://github.com/o/r/pull/3/commits/1234567"]}
    )
    assert refs == [("o", "r", "abcdef1"), ("o", "r", "1234567")]
