"""Replay rows: the mix fills each source's quota, sampling is seeded, rows match prepare_sft's shape and survive
Halo's concatenation with PatchProof rows, tools keep the parameter order the base model was sent, one user text is
one prompt, irrelevance rows never train a call, checks drop wrong and reasoning-less answers, the served reasoning
trains its analysis text only, a broken response costs one row and not the run, and the dry run calls no model. Every
dataset is an offline fixture; the endpoint is a fake ``chat``, the repo's vLLM plugins with vLLM stubbed, or a local
HTTP server that speaks the OpenAI wire format."""

import http.server
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

from competition.patchproof import build_replay
from competition.patchproof.build_replay import (
    CONFLICTS,
    SOLO_CONSTRAINTS,
    build,
    constraint_holds,
    glaive_functions,
    pick_constraints,
    quotas,
)
from competition.patchproof.prepare_sft import to_sft_messages
from competition.patchproof.teacher_smoke import SYSTEM_PROMPT
from competition.patchproof.tool_schemas import PATCHPROOF_TOOL_SCHEMAS

pytestmark = pytest.mark.cpu

PREPARE_SFT_KEYS = {"messages", "tools", "task_id", "family", "metric"}
SCRIPT = Path(build_replay.__file__)
FORMAT_SPECS = [{"key": "postscript"}, {"key": "no_commas"}]
FORMAT_ANSWER = "Some formatted text.\nP.S. That is the answer."
_GLAIVE_SYSTEM = "SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -\n"


def _function(index: int) -> dict:
    # Parameter shapes differ row to row (keys, enums, mixed-type defaults), as Glaive's do, and a third of them are
    # not in alphabetical order, so a sorted writer would change the rendered prompt.
    properties: dict = {}
    if index % 3 == 1:
        properties["mode"] = {"type": "string", "enum": ["fast", "slow"], "default": "fast"}
    properties[f"arg_{index % 5}"] = {
        "type": "string",
        "description": "a value",
        "default": index if index % 4 == 0 else "x",
    }
    if index % 3 == 0:
        properties["count"] = {"type": "integer", "default": 5}
    return {
        "name": f"get_thing_{index}",
        "description": f"Get thing {index}",
        "parameters": {"type": "object", "properties": properties, "required": [f"arg_{index % 5}"]},
    }


def _glaive_row(index: int, calls: bool) -> dict:
    functions = [_function(index)] + ([_function(index + 1000)] if index % 2 else [])
    system = _GLAIVE_SYSTEM + "\n\n".join(json.dumps(function, indent=4) for function in functions) + "\n"
    if calls and index % 4 == 2:
        # A preamble before the call, as 19% of Glaive's first answers have: still a call row.
        chat = (
            f"USER: Please use get_thing_{index} for item {index}.\n\n\nASSISTANT: Sure, let me do that. "
            f'<|endoftext|>\n\n\nASSISTANT: <functioncall> {{"name": "get_thing_{index}", "arguments": '
            f'\'{{"arg_{index % 5}": "x"}}\'}} <|endoftext|>\n\n\nFUNCTION RESPONSE: {{"ok": true}}\n\n\n'
            "ASSISTANT: Done. <|endoftext|>\n\n\nUSER: Thanks!\n\n\nASSISTANT: You're welcome. <|endoftext|>\n"
        )
    elif calls:
        chat = (
            f"USER: Please use get_thing_{index} for item {index}.\n\n\nASSISTANT: <functioncall> "
            f'{{"name": "get_thing_{index}", "arguments": \'{{"arg_{index % 5}": "x"}}\'}} '
            "<|endoftext|>\n\n\n"
            'FUNCTION RESPONSE: {"ok": true}\n\n\nASSISTANT: Done. <|endoftext|>\n\n\n'
        )
    else:
        # A later user turn's call does not make the first exchange a call row.
        chat = (
            f"USER: Can you book a flight number {index} for me?\n\n\nASSISTANT: I'm sorry, I can't book "
            f"flights. <|endoftext|>\n\n\nUSER: Then use get_thing_{index}.\n\n\nASSISTANT: <functioncall> "
            f'{{"name": "get_thing_{index}", "arguments": \'{{}}\'}} <|endoftext|>\n'
        )
    return {"system": system, "chat": chat}


FIXTURES: dict[str, tuple[dict, ...]] = {
    "openai/gsm8k": tuple(
        {
            "question": f"Tom has {index} apples and buys 1 more. How many apples does he have?",
            "answer": f"He has {index} + 1 = {index + 1} apples.\n#### {index + 1:,}",
        }
        for index in range(60)
    ),
    "cais/mmlu": tuple(
        {
            "train": {
                "question": f"Which option is right for question {index}?",
                "subject": "",
                "choices": [("right" if choice == index % 4 else "wrong") + f" {index}" for choice in range(4)],
                "answer": index % 4,
            }
        }
        for index in range(60)
    ),
    "databricks/databricks-dolly-15k": tuple(
        {
            "instruction": f"Describe topic number {index}.",
            "category": "open_qa" if index % 4 else "closed_qa",
            "context": "" if index % 5 else "Some passage.",
            "response": "...",
        }
        for index in range(80)
    ),
    "glaiveai/glaive-function-calling-v2": tuple(_glaive_row(index, calls=index % 2 == 0) for index in range(120)),
}


def _fake_load(dataset: str, config: str | None, split: str, revision: str) -> tuple[dict, ...]:
    assert split == "train" and len(revision) == 40, (dataset, split, revision)
    return FIXTURES[dataset]


def _response(
    content: str | None = None,
    tool_calls: list[dict] | None = None,
    total_tokens: int = 200,
    finish_reason: str | None = None,
    reasoning: str | None = "R",
) -> dict:
    """A served answer whose analysis text is ``reasoning``, sliced from the stream as the serving.py server returns
    it: the channel word first and, before a call, the call header's role word last."""
    message: dict = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = "analysis" + reasoning + ("assistant" if tool_calls else "")
    if tool_calls:
        message["tool_calls"] = tool_calls
    finish_reason = finish_reason or ("tool_calls" if tool_calls else "stop")
    return {"choices": [{"message": message, "finish_reason": finish_reason}], "usage": {"total_tokens": total_tokens}}


def _call(name: str, arguments: str = '{"arg": "x"}') -> dict:
    return {"id": "chatcmpl-tool-random", "type": "function", "function": {"name": name, "arguments": arguments}}


def good_endpoint(base_url, model, messages, tools, max_tokens):
    """A base model that answers every fixture correctly and calls a tool only when asked to."""
    text = messages[-1]["content"]
    if tools:
        asked = re.search(r"Please use (\w+)", text)
        return _response(tool_calls=[_call(asked.group(1))]) if asked else _response("I can't do that here.")
    apples = re.search(r"Tom has (\d+) apples", text)
    if apples:
        return _response(f"{apples.group(1)} + 1.\nAnswer: {int(apples.group(1)) + 1:,}")
    right = re.search(r"^([A-J])\. right", text, re.M)
    if right:
        return _response(f"It is the right one.\nAnswer: {right.group(1)}")
    return _response(FORMAT_ANSWER)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(build_replay, "load_source", _fake_load)
    # One pair of constraints the fake answers can meet, so check_format runs inside build; every constraint is
    # checked on its own below.
    monkeypatch.setattr(build_replay, "pick_constraints", lambda rng: [dict(spec) for spec in FORMAT_SPECS])


def _recording(endpoint, sent: dict):
    """``endpoint``, recording each request's tools as they went over the wire, by user text."""

    def record(base_url, model, messages, tools, max_tokens):
        sent[messages[-1]["content"]] = json.loads(json.dumps(tools))
        return endpoint(base_url, model, messages, tools, max_tokens)

    return record


def _rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _run(tmp_path, monkeypatch, endpoint=good_endpoint, name="replay.jsonl", **kwargs) -> tuple[dict, list[dict]]:
    monkeypatch.setattr(build_replay, "chat", endpoint)
    settings = {"total": 24, "oversample": 2.0, **kwargs}
    summary = build(tmp_path / name, base_url="http://fake/v1", model="base", **settings)
    return summary, _rows(tmp_path / name)


def test_quotas_follow_the_shares_and_sum_to_the_total():
    assert quotas(1500) == {
        "gsm8k": 375,
        "mmlu_auxiliary_train": 375,
        "dolly_format": 375,
        "glaive_call": 250,
        "glaive_no_call": 125,
    }
    for total in (7, 24, 1499):
        assert sum(quotas(total).values()) == total


def test_the_mix_fills_every_quota_in_proportion(tmp_path, monkeypatch):
    summary, rows = _run(tmp_path, monkeypatch)
    assert summary["short"] == []
    by_source: dict[str, int] = {}
    for row in rows:
        by_source[row["source"]["name"]] = by_source.get(row["source"]["name"], 0) + 1
    assert by_source == quotas(24)
    assert {row["family"] for row in rows} == {"replay_math", "replay_knowledge", "replay_format", "replay_tool_use"}
    for name, stats in summary["sources"].items():
        assert stats["kept"] == stats["quota"] == by_source[name]
        assert stats["candidates"] == 2 * stats["quota"]  # oversample 2.0; the surplus is counted over_quota
        assert stats["over_quota"] == stats["quota"]
    assert summary["sources"]["dolly_format"]["ineligible"] > 0  # closed_qa and context rows are never drawn
    assert all(row["source"]["split"] == "train" and len(row["source"]["revision"]) == 40 for row in rows)


def test_sampling_is_seeded(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, name="a.jsonl", seed=3)
    _run(tmp_path, monkeypatch, name="b.jsonl", seed=3)
    _run(tmp_path, monkeypatch, name="c.jsonl", seed=4)
    a, b, c = ((tmp_path / name).read_bytes() for name in ("a.jsonl", "b.jsonl", "c.jsonl"))
    assert a == b
    assert a != c


def test_rows_have_prepare_sft_shape_with_reasoning_where_harmony_renders_it(tmp_path, monkeypatch):
    _, rows = _run(tmp_path, monkeypatch)
    for row in rows:
        assert set(row) >= PREPARE_SFT_KEYS
        assert row["metric"] == "replay" and row["task_id"].startswith("replay/")
        assert row["source"]["answered_by"] == "base"
        assert [message["role"] for message in row["messages"]] == ["user", "assistant"]  # no system turn was sent
        assert not any("reasoning_content" in message or "reasoning" in message for message in row["messages"])
    calls = [row for row in rows if row["source"]["name"] == "glaive_call"]
    plain = [row for row in rows if row["source"]["name"] != "glaive_call"]
    for row in calls:
        turn = row["messages"][-1]
        assert turn["content"] == "R" and "thinking" not in turn  # C3: a call turn's reasoning renders as content
        assert len(turn["tool_calls"]) == 1 and turn["tool_calls"][0]["id"].startswith("call_")
        assert isinstance(turn["tool_calls"][0]["function"]["arguments"], str)
        assert [tool["function"]["name"] for tool in row["tools"]][0] == turn["tool_calls"][0]["function"]["name"]
    for row in plain:
        turn = row["messages"][-1]
        assert turn["thinking"] == "R" and "tool_calls" not in turn
        assert (row["tools"] is None) == (row["source"]["name"] != "glaive_no_call")
    # The same conversation through prepare_sft's own placement, minus the system prompt the replay never sent.
    episode = {
        "messages": [calls[0]["messages"][0], {**calls[0]["messages"][1], "content": None, "reasoning_content": "R"}]
    }
    assert to_sft_messages(episode, SYSTEM_PROMPT)[1:] == calls[0]["messages"]


def test_irrelevance_rows_never_train_a_call(tmp_path, monkeypatch):
    def always_calls(base_url, model, messages, tools, max_tokens):
        if tools:
            return _response(tool_calls=[_call(tools[0]["function"]["name"])])
        return good_endpoint(base_url, model, messages, tools, max_tokens)

    summary, rows = _run(tmp_path, monkeypatch, endpoint=always_calls)
    assert summary["short"] == ["glaive_no_call"]
    no_call = summary["sources"]["glaive_no_call"]
    assert no_call["called_on_no_call"] == no_call["candidates"]
    assert not [row for row in rows if row["source"]["name"] == "glaive_no_call"]

    summary, rows = _run(tmp_path, monkeypatch, name="good.jsonl")
    no_call = [row for row in rows if row["source"]["name"] == "glaive_no_call"]
    assert len(no_call) == quotas(24)["glaive_no_call"]
    for row in no_call:
        assert row["tools"] and not any(message.get("tool_calls") for message in row["messages"])
        assert row["messages"][-1]["content"] == "I can't do that here."


def test_wrong_answers_calls_and_overlong_answers_are_dropped(tmp_path, monkeypatch):
    def flawed(base_url, model, messages, tools, max_tokens):
        text = messages[-1]["content"]
        if tools:
            return _response(tool_calls=[_call("get_thing_99999"), _call("x")])
        if "apples" in text:
            return _response("Answer: 0")
        if "right" in text:
            return _response("Thinking...", finish_reason="length")
        return _response("long", total_tokens=build_replay.DEFAULT_MAX_LENGTH)

    summary, rows = _run(tmp_path, monkeypatch, endpoint=flawed)
    assert rows == []
    sources = summary["sources"]
    assert sources["gsm8k"]["wrong_answer"] == sources["gsm8k"]["candidates"]
    assert sources["mmlu_auxiliary_train"]["truncated"] == sources["mmlu_auxiliary_train"]["candidates"]
    assert sources["dolly_format"]["too_long"] == sources["dolly_format"]["candidates"]
    assert sources["glaive_call"]["multiple_calls"] == sources["glaive_call"]["candidates"]
    assert set(summary["short"]) == {source.name for source in build_replay.SOURCES}


def test_format_answers_that_break_a_constraint_are_dropped(tmp_path, monkeypatch):
    def commas(base_url, model, messages, tools, max_tokens):
        if "Do not use any commas" in messages[-1]["content"]:
            return _response("Some text, with a comma.\nP.S. note")
        return good_endpoint(base_url, model, messages, tools, max_tokens)

    summary, rows = _run(tmp_path, monkeypatch, endpoint=commas)
    stats = summary["sources"]["dolly_format"]
    assert stats["constraint_failed"] == stats["candidates"] and "kept" not in stats
    assert summary["short"] == ["dolly_format"]
    assert not [row for row in rows if row["source"]["name"] == "dolly_format"]


def test_answers_without_reasoning_are_dropped(tmp_path, monkeypatch):
    """A server without the reasoning parser leaves the analysis in ``content`` and sends no reasoning: no such answer
    may train, so every source ends short."""

    def no_reasoning(base_url, model, messages, tools, max_tokens):
        answer = good_endpoint(base_url, model, messages, tools, max_tokens)
        message = answer["choices"][0]["message"]
        del message["reasoning"]
        if message["content"] is not None:
            message["content"] = "analysisThe user asks. Compute.assistantfinal" + message["content"]
        return answer

    summary, rows = _run(tmp_path, monkeypatch, endpoint=no_reasoning)
    assert rows == []
    assert all(stats["no_reasoning"] == stats["candidates"] for stats in summary["sources"].values())
    assert set(summary["short"]) == {source.name for source in build_replay.SOURCES}
    assert build_replay.answer_row(
        build_replay.build_candidates(24, 0, 1.0, 16384, 4096)[0][0],
        _response("Answer: 1", reasoning=" \n"),
        "base",
        16384,
        4096,
    ) == (None, "no_reasoning")


def test_prompts_that_cannot_fit_max_length_are_never_sent(tmp_path):
    # 300 tokens leave 300 - 32 - 256 = 12 characters: every fixture prompt is longer.
    summary = build(
        tmp_path / "r.jsonl", base_url=None, model=None, total=24, max_length=300, max_new_tokens=32, dry_run=True
    )
    assert summary["rows"] == 0
    assert all(stats["too_long_prompt"] > 0 and stats["candidates"] == 0 for stats in summary["sources"].values())


def test_tools_keep_the_parameter_order_the_base_model_was_sent(tmp_path, monkeypatch):
    sent: dict = {}
    _, rows = _run(tmp_path, monkeypatch, endpoint=_recording(good_endpoint, sent))
    tool_rows = [row for row in rows if row["tools"] is not None]
    assert tool_rows
    unsorted = 0
    for row in tool_rows:
        recorded = sent[row["messages"][0]["content"]]
        assert json.dumps(row["tools"]) == json.dumps(recorded)  # same keys in the same order
        for tool in recorded:
            names = list(tool["function"]["parameters"]["properties"])
            unsorted += names != sorted(names)
    assert unsorted  # the fixture would catch a sorted writer


def test_one_user_text_with_different_functions_is_one_prompt(monkeypatch):
    rows = (_glaive_row(0, calls=True), {**_glaive_row(0, calls=True), "system": _glaive_row(3, calls=True)["system"]})
    assert glaive_functions(rows[0]["system"]) != glaive_functions(rows[1]["system"])
    fixtures = {**FIXTURES, "glaiveai/glaive-function-calling-v2": rows}
    monkeypatch.setattr(build_replay, "load_source", lambda dataset, *rest: fixtures[dataset])
    candidates, counts = build_replay.build_candidates(24, 0, 2.0, 16384, 4096)
    assert [candidate.source.name for candidate in candidates].count("glaive_call") == 1
    assert counts["glaive_call"]["duplicate"] == 1


def test_one_user_text_drawn_by_two_sources_is_one_prompt(monkeypatch):
    """Deduplication spans sources: a no-call row asking the call row's sentence is a duplicate, not a new prompt."""
    call_row = _glaive_row(0, calls=True)
    no_call_row = {
        "system": call_row["system"],
        "chat": "USER: Please use get_thing_0 for item 0.\n\n\nASSISTANT: I can't. <|endoftext|>\n",
    }
    assert build_replay.glaive_prompt(no_call_row, want_call=False) is not None
    fixtures = {**FIXTURES, "glaiveai/glaive-function-calling-v2": (call_row, no_call_row)}
    monkeypatch.setattr(build_replay, "load_source", lambda dataset, *rest: fixtures[dataset])
    candidates, counts = build_replay.build_candidates(24, 0, 2.0, 16384, 4096)
    names = [candidate.source.name for candidate in candidates]
    assert names.count("glaive_call") == 1 and names.count("glaive_no_call") == 0
    assert counts["glaive_no_call"]["duplicate"] == 1


def test_long_mmlu_questions_are_ineligible():
    def row(question: str) -> dict:
        return {"train": {"question": question, "subject": "", "choices": ["a", "b", "c", "d"], "answer": 1}}

    assert build_replay.mmlu_prompt(row("q" * build_replay.MMLU_MAX_QUESTION_CHARS)) is not None
    assert build_replay.mmlu_prompt(row("q" * (build_replay.MMLU_MAX_QUESTION_CHARS + 1))) is None


def test_prompts_are_deduplicated(tmp_path, monkeypatch):
    doubled = dict(FIXTURES)
    doubled["openai/gsm8k"] = FIXTURES["openai/gsm8k"] * 2
    monkeypatch.setattr(build_replay, "load_source", lambda dataset, *rest: doubled[dataset])
    summary = build(tmp_path / "r.jsonl", base_url=None, model=None, total=24, oversample=8.0, dry_run=True)
    rows = _rows(tmp_path / "r.jsonl")
    prompts = [row["messages"][0]["content"] for row in rows]
    assert len(prompts) == len(set(prompts))
    assert summary["sources"]["gsm8k"]["duplicate"] > 0


def test_the_dry_run_writes_prompts_only_and_calls_no_model(tmp_path, monkeypatch):
    def no_model(*args, **kwargs):
        raise AssertionError("the dry run called the model")

    monkeypatch.setattr(build_replay, "chat", no_model)
    summary = build(tmp_path / "prompts.jsonl", base_url=None, model=None, total=24, dry_run=True)
    rows = _rows(tmp_path / "prompts.jsonl")
    assert summary["dry_run"] and summary["short"] == []
    assert len(rows) == summary["rows"] == sum(stats["candidates"] for stats in summary["sources"].values())
    for row in rows:
        assert [message["role"] for message in row["messages"]] == ["user"]
        assert row["source"]["answered_by"] is None
    format_prompt = next(row for row in rows if row["source"]["name"] == "dolly_format")["messages"][0]["content"]
    assert format_prompt.startswith("Describe topic number") and "\n\n" in format_prompt


def test_answer_lines_read_the_final_number_and_letter_only():
    assert build_replay.check_math({"number": 1234.0}, "Answer: 1\nso\nAnswer: $1,234") is None
    assert build_replay.check_knowledge({"letter": "B"}, "Answer: (B)") is None
    assert build_replay.check_knowledge({"letter": "B"}, "Answer: Brooks only") == "no_answer_line"


def test_a_call_must_name_the_asked_function_with_object_arguments():
    check = {"call": True, "name": "get_weather"}

    def reason(name: str, arguments: str) -> str | None:
        return build_replay.check_tool_use(check, "", [_call(name, arguments)])

    assert reason("get_weather", '{"city": "Paris"}') is None
    assert reason("get_time", '{"city": "Paris"}') == "wrong_function"
    assert reason("get_weather", "{city: Paris}") == "bad_arguments"
    assert reason("get_weather", "[1]") == "bad_arguments"
    # The tool parser's wrapper for text it could not parse: the model never wrote this object.
    assert reason("get_weather", json.dumps({"_raw": "{city: Paris}"})) == "bad_arguments"
    assert reason("get_weather", json.dumps({"_raw": "x", "city": "Paris"})) is None


def test_a_cut_answer_is_dropped_whatever_its_label():
    """As Halo's reader: an engine cut (length, abort) or an answer that spent its whole budget is truncated, even when
    vLLM labels a salvaged call ``tool_calls``."""
    source, user_text, tools, check = _CALL
    candidate = build_replay.Candidate(source, 7, ({"role": "user", "content": user_text},), tuple(tools), check)

    def reason(finish_reason: str, completion_tokens: int | None) -> str:
        response = _response(tool_calls=[_call("get_weather", "{}")], finish_reason=finish_reason)
        response["usage"]["completion_tokens"] = completion_tokens
        return build_replay.answer_row(candidate, response, "base", 16384, 4096)[1]

    assert reason("tool_calls", 4095) == "kept"
    assert reason("tool_calls", None) == "kept"
    assert reason("tool_calls", 4096) == "truncated"
    assert reason("abort", 10) == "truncated"
    assert reason("length", 10) == "truncated"
    response = _response(tool_calls=[_call("get_weather", "{}")], finish_reason="tool_calls")
    response["choices"][0].update(finish_reason=None, stop_reason="length")  # SGLang's spelling of a cut
    assert build_replay.answer_row(candidate, response, "base", 16384, 4096) == (None, "truncated")


def test_a_null_token_count_reads_as_zero():
    """``total_tokens`` is read like ``completion_tokens``: a null count keeps the row instead of raising."""
    source, user_text, tools, check = _CALL
    candidate = build_replay.Candidate(source, 7, ({"role": "user", "content": user_text},), tuple(tools), check)
    response = _response(tool_calls=[_call("get_weather", "{}")], total_tokens=None)
    assert build_replay.answer_row(candidate, response, "base", 16384, 4096)[1] == "kept"


def test_blank_content_beside_a_call_trains_the_analysis_only():
    source, user_text, tools, check = _CALL
    candidate = build_replay.Candidate(source, 7, ({"role": "user", "content": user_text},), tuple(tools), check)
    response = _response(" \n", tool_calls=[_call("get_weather", "{}")])
    row, reason = build_replay.answer_row(candidate, response, "base", 16384, 4096)
    assert reason == "kept" and row["messages"][-1]["content"] == "R"


def test_glaive_rows_split_on_the_whole_first_exchange():
    preamble = build_replay.glaive_prompt(_glaive_row(2, calls=True), want_call=True)
    assert preamble is not None and preamble[2] == {"call": True, "name": "get_thing_2"}
    assert preamble[0] == [{"role": "user", "content": "Please use get_thing_2 for item 2."}]
    assert build_replay.glaive_prompt(_glaive_row(2, calls=True), want_call=False) is None
    later_call = _glaive_row(1, calls=False)
    assert build_replay.glaive_prompt(later_call, want_call=True) is None
    assert build_replay.glaive_prompt(later_call, want_call=False)[2] == {"call": False}


def test_glaive_functions_parse_every_declared_function_and_refuse_malformed_ones():
    row = _glaive_row(1, calls=True)
    tools = glaive_functions(row["system"])
    assert [tool["function"]["name"] for tool in tools] == ["get_thing_1", "get_thing_1001"]
    assert all(tool["type"] == "function" for tool in tools)
    assert glaive_functions(_GLAIVE_SYSTEM + '{"name": "broken",') is None
    assert glaive_functions("SYSTEM: You are a helpful assistant, with no access to external functions.") is None


@pytest.mark.parametrize(
    ("spec", "good", "bad"),
    [
        ({"key": "lowercase"}, "all lower here", "Not lower"),
        ({"key": "uppercase"}, "ALL UPPER", "Mixed Case"),
        ({"key": "max_words", "n": 5}, "four words right here", "this has far too many words in it"),
        ({"key": "min_words", "n": 3}, "one two three", "one two"),
        ({"key": "bullets", "n": 2}, "* a\n* b", "* a\n* b\n* c"),
        ({"key": "sections", "n": 2}, "SECTION 1\na\nSECTION 2\nb", "SECTION 1\na"),
        ({"key": "highlight", "n": 2}, "*one* and *two*", "*one* only"),
        ({"key": "end_phrase", "phrase": "That is all."}, "Done. That is all.\n", "That is all. More."),
        ({"key": "postscript"}, "Body.\nP.S. note", "Body only."),
        ({"key": "no_commas"}, "no commas here", "a, b"),
        ({"key": "title"}, "<<my title>>\nbody", "my title\nbody"),
        ({"key": "json"}, '```json\n{"a": 1}\n```', "{a: 1}"),
        ({"key": "quotation"}, '"quoted"', "not quoted"),
    ],
)
def test_each_format_constraint_is_checked(spec, good, bad):
    assert constraint_holds(spec, good)
    assert not constraint_holds(spec, bad)


def test_paired_constraints_never_conflict():
    rng = random.Random(0)
    for _ in range(2000):
        keys = [spec["key"] for spec in pick_constraints(rng)]
        if len(keys) == 2:
            assert keys[0] != keys[1] and frozenset(keys) not in CONFLICTS
            assert not SOLO_CONSTRAINTS & set(keys)


MODEL = "unsloth/gpt-oss-20b-BF16"


def _hub(loader):
    """From the local HF cache, else downloaded; a skip only when neither works."""
    for local_files_only in (True, False):
        try:
            return loader.from_pretrained(MODEL, local_files_only=local_files_only)
        except OSError as error:
            failure = error
    pytest.skip(f"{MODEL} {loader.__name__} is neither cached nor downloadable here: {failure}")


def _patchproof_row() -> dict:
    """A row as prepare_sft writes it: to_sft_messages after the environment's system prompt, its tool schemas."""
    return {
        "messages": to_sft_messages(
            {
                "messages": [
                    {"role": "user", "content": "Task: t-1"},
                    {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "read",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path": "service.py"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "code"},
                    {"role": "assistant", "content": "Patched.", "reasoning_content": "done"},
                ]
            },
            SYSTEM_PROMPT,
        ),
        "tools": PATCHPROOF_TOOL_SCHEMAS,
        "task_id": "t-1",
        "family": "idor_authz",
        "metric": "exploit_fix",
    }


def test_replay_rows_concatenate_with_prepare_sft_rows_in_halos_loader(tmp_path, monkeypatch):
    loading = pytest.importorskip("halo.data.sources.loading")
    from halo.data.conversation import resolve_row_tools

    _, replay = _run(tmp_path, monkeypatch)
    patchproof = tmp_path / "train.jsonl"
    patchproof.write_text(json.dumps(_patchproof_row()) + "\n", encoding="utf-8")  # as prepare_sft writes it
    dataset = loading.load_datasets(
        [str(patchproof), str(tmp_path / "replay.jsonl")],
        None,
        None,
        conversation_field="messages",
        template_columns={"tools_field": "tools", "reasoning_effort_field": None},
    )["train"]
    assert len(dataset) == 1 + len(replay)
    assert {"messages", "tools"} <= set(dataset.column_names)
    loaded = list(dataset)
    assert resolve_row_tools(loaded[0], "tools") == PATCHPROOF_TOOL_SCHEMAS
    for row, source_row in zip(loaded[1:], replay, strict=True):
        assert resolve_row_tools(row, "tools") == source_row["tools"]


def test_replay_rows_train_the_base_answer_through_the_sft_config(tmp_path, monkeypatch):
    """A call row trains its analysis and the call through ``<|call|>``; a plain row its analysis and answer through
    ``<|return|>``; the user turn stays masked. The path is the SFT warm-start's, as test_d7_sft_render.py runs it."""
    transformers_training_args = pytest.importorskip("transformers.training_args")
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from trl import SFTConfig

    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from halo.data.chat_render import render_chat_template
    from halo.data.collators.collator_rules import evaluation_batch_size
    from halo.data.collators.factory import select_data_collator
    from halo.data.conversation import template_column_kwargs
    from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
    from halo.data.sources.loading import load_datasets
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.model_loading.tokenizer_setup import load_chat_template, set_run_chat_template
    from tests.common.repo import REPO_ROOT
    from tests.common.trained_spans import trained_pieces

    sent: dict = {}
    _, replay = _run(tmp_path, monkeypatch, endpoint=_recording(good_endpoint, sent))
    monkeypatch.setattr(transformers_training_args, "is_torch_bf16_gpu_available", lambda: True)
    monkeypatch.chdir(REPO_ROOT)
    parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
    config = sorted((REPO_ROOT / "competition" / "patchproof" / "configs").glob("sft-warmstart-*.yaml"))[0]
    args, sft_config, model_config, _ = parser.parse_yaml_file(str(config))
    tokenizer, hf_config, generation_config = _hub(AutoTokenizer), _hub(AutoConfig), _hub(GenerationConfig)
    set_run_chat_template(tokenizer, load_chat_template(args.chat_template))
    hf_config._attn_implementation = model_config.attn_implementation
    eos_token_ids = resolve_eos_token_ids(tokenizer, hf_config, generation_config)
    # Both files, as the config lists them: the replay rows render after the concatenation retypes their columns.
    patchproof = tmp_path / "train.jsonl"
    patchproof.write_text(json.dumps(_patchproof_row()) + "\n", encoding="utf-8")  # as prepare_sft writes it

    def load(*paths):
        return load_datasets(
            [str(path) for path in paths],
            None,
            None,
            conversation_field=args.conversation_field,
            template_columns=template_column_kwargs(args),
        )["train"]

    dataset = load(patchproof, tmp_path / "replay.jsonl")
    process = build_chat_row_processor(
        tokenizer=tokenizer, max_length=sft_config.max_length, eos_token_ids=eos_token_ids, **text_render_kwargs(args)
    )
    collator = select_data_collator(
        tokenizer=tokenizer,
        padding_free=sft_config.padding_free,
        packing=sft_config.packing,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        pad_to_multiple_of=sft_config.pad_to_multiple_of,
        use_context_parallel=False,
        train_on_last_assistant_only=args.train_on_last_assistant_only,
        model_config=hf_config,
        generation_config=generation_config,
        per_device_train_batch_size=sft_config.per_device_train_batch_size,
        per_device_eval_batch_size=evaluation_batch_size(sft_config),
        keeps_packed_rows=False,
        allow_cross_document_linear_attention=args.allow_cross_document_linear_attention,
        emit_varlen_one_document=True,
    )
    analysis = "<|start|>assistant<|channel|>analysis<|message|>R<|end|>"
    seen = set()
    # The PatchProof row renders beside the replay rows exactly as it does alone.
    assert process(dataset[0])["input_ids"] == process(load(patchproof)[0])["input_ids"]
    for loaded, row in zip(list(dataset)[1:], replay, strict=True):
        # The whole render is the template's render of the row as written, and starts with the prompt the server
        # rendered for the base model's answer: the messages and tools of the request as it was sent.
        tools = {"tools": row["tools"]} if row["tools"] is not None else {}
        direct = render_chat_template(tokenizer, row["messages"], **tools)
        tokenized = process(loaded)
        assert tokenizer.decode(tokenized["input_ids"]) == direct
        request = sent[row["messages"][0]["content"]]
        assert direct.startswith(
            render_chat_template(
                tokenizer,
                row["messages"][:-1],
                add_generation_prompt=True,
                **({"tools": request} if request is not None else {}),
            )
        )
        name = row["source"]["name"]
        if name in seen:
            continue
        seen.add(name)
        batch = collator([tokenized])
        pieces = trained_pieces(tokenizer, batch["input_ids"][0].tolist(), batch["labels"][0].tolist())
        turn = row["messages"][-1]
        if name == "glaive_call":
            call = turn["tool_calls"][0]["function"]
            expected = (
                analysis + f"<|start|>assistant to=functions.{call['name']}<|channel|>commentary json"
                f"<|message|>{call['arguments']}<|call|>"
            )
        else:
            expected = analysis + f"<|start|>assistant<|channel|>final<|message|>{turn['content']}<|return|>"
        assert pieces == [expected], name
    assert seen == {source.name for source in build_replay.SOURCES}


# --- the server serving.py launches: reasoning parser openai_gptoss, tool parser gpt_oss_text, harmony off --------


class _Box:
    def __init__(self, **fields):
        self.__dict__.update(fields)


class _Registry:
    @staticmethod
    def register_module(names, force=False):
        return lambda cls: cls


class _BaseReasoningParser:
    def __init__(self, tokenizer, *args, **kwargs):
        pass


def _plugin(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def served(monkeypatch):
    """``served(raw, tools)``: the chat message the server returns for the harmony-disabled stream ``raw``, from the
    repo's two plugin files with vLLM stubbed (the plugins use it only for base classes and containers)."""
    pytest.importorskip("regex")
    from tests.common.repo import REPO_ROOT

    def stub(name: str, **attributes):
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)

    for name in (
        "vllm",
        "vllm.entrypoints",
        "vllm.entrypoints.generate",
        "vllm.entrypoints.generate.base",
        "vllm.entrypoints.openai",
        "vllm.entrypoints.openai.chat_completion",
        "vllm.tool_parsers",
    ):
        stub(name)
    stub(
        "vllm.entrypoints.generate.base.protocol",
        DeltaMessage=_Box,
        ExtractedToolCallInformation=_Box,
        FunctionCall=_Box,
        ToolCall=_Box,
    )
    stub("vllm.entrypoints.openai.chat_completion.protocol", ChatCompletionRequest=_Box)
    stub("vllm.logger", init_logger=lambda name: types.SimpleNamespace(warning=lambda *args, **kwargs: None))
    stub("vllm.tool_parsers.abstract_tool_parser", ToolParser=object, ToolParserManager=_Registry)
    stub("vllm.reasoning", ReasoningParserManager=_Registry)
    stub("vllm.reasoning.gptoss_reasoning_parser", GptOssReasoningParser=_BaseReasoningParser)
    plugins = REPO_ROOT / "docker" / "vllm" / "plugins"
    splitter = object.__new__(
        _plugin(plugins / "gpt_oss_reasoning_parser.py", "replay_reasoning_plugin").GptOssBudgetReasoningParser
    )
    tool_parser = object.__new__(
        _plugin(plugins / "gpt_oss_text_tool_parser.py", "replay_tool_plugin").GptOssTextToolParser
    )

    def message_for(raw: str, tools: list[dict] | None) -> dict:
        # vLLM's non-streaming chat path: the reasoning parser splits the text, then (with tools, tool_choice auto)
        # the tool parser reads the content.
        reasoning, content = splitter.extract_reasoning(raw, None)
        message = {"role": "assistant", "reasoning": reasoning, "content": content}
        if tools:
            info = tool_parser.extract_tool_calls(content if content is not None else "", _Box(tools=tools))
            if info.tools_called:
                message["content"] = info.content
                message["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.function.name, "arguments": call.function.arguments},
                    }
                    for call in info.tool_calls
                ]
            elif info.content:
                message["content"] = info.content
        return message

    return message_for


_WEATHER = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]
_SOURCES = {source.name: source for source in build_replay.SOURCES}
_MATH = (_SOURCES["gsm8k"], "What is 17*23?", None, {"number": 391.0})
_CALL = (_SOURCES["glaive_call"], "Weather in Paris?", _WEATHER, {"call": True, "name": "get_weather"})
_NO_CALL = (_SOURCES["glaive_no_call"], "Order a pizza.", _WEATHER, {"call": False})
_TIME = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Local time in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
_CALL_TWO_TOOLS = (
    _SOURCES["glaive_call"],
    "Weather in Paris?",
    [*_WEATHER, _TIME],
    {"call": True, "name": "get_weather"},
)
# (candidate parts, raw stream, kept turn (analysis, final answer, call arguments) or the drop reason)
SERVED_SHAPES = {
    "plain answer": (
        _MATH,
        "analysis17*20=340, 17*3=51. Sum 391.assistantfinal17*23 = 391\nAnswer: 391",
        ("17*20=340, 17*3=51. Sum 391.", "17*23 = 391\nAnswer: 391", None),
    ),
    "call, channel first": (
        _CALL,
        'analysisUser wants the weather.assistantcommentary to=functions.get_weather json{"city":"Paris"}',
        ("User wants the weather.", None, {"city": "Paris"}),
    ),
    "call, recipient first": (
        _CALL,
        'analysisCall get_weather.assistant to=functions.get_weathercommentary json{"city":"Paris"}',
        ("Call get_weather.", None, {"city": "Paris"}),
    ),
    "call, analysis says commentary": (
        _CALL,
        "analysisThe call goes on the commentary channel.assistantcommentary to=functions.get_weather "
        'json{"city":"Paris"}',
        ("The call goes on the commentary channel.", None, {"city": "Paris"}),
    ),
    "irrelevance": (
        _NO_CALL,
        "analysisNo function orders pizza.assistantfinalI can't order a pizza.",
        ("No function orders pizza.", "I can't order a pizza.", None),
    ),
    "preamble then call": (
        _CALL,
        "analysisLook it up.assistantcommentaryLet me check.assistantcommentary "
        'to=functions.get_weather json{"city":"Paris"}',
        "reasoning_shape",
    ),
    "preamble then final": (
        _NO_CALL,
        "analysisNo tool fits.assistantcommentaryLet me explain.assistantfinalI can't order a pizza.",
        "reasoning_shape",
    ),
    "recipient first, analysis says commentary": (
        _CALL,
        'analysisUse the commentary channel.assistant to=functions.get_weathercommentary json{"city":"Paris"}',
        "reasoning_shape",
    ),
    "two analysis messages": (
        _MATH,
        "analysisFirst pass.assistantanalysisSecond pass: 391.assistantfinalAnswer: 391",
        "reasoning_shape",
    ),
    "straight to final": (_MATH, "finalAnswer: 391", "no_reasoning"),
    "empty analysis": (_MATH, "analysisassistantfinalAnswer: 391", "no_reasoning"),
    "unparsed call on a no-call prompt": (
        _NO_CALL,
        'analysisI will order it.assistantcommentary to=functions.get_weather json{"city": "Paris"',
        "unparsed_call",
    ),
    "unparsed call on a call prompt": (
        _CALL,
        'analysisI will look.assistantcommentary to=functions.get_weather json{"city": "Paris"',
        "unparsed_call",
    ),
    "call with unparsable arguments": (
        _CALL,
        "analysisCall it.assistantcommentary to=functions.get_weather json{city: Paris}",
        "bad_arguments",
    ),
    "text after the call": (
        _CALL,
        'analysisCall get_weather.assistantcommentary to=functions.get_weather json{"city":"Paris"}'
        'functions.get_weather to=assistantcommentary{"temp": 20}assistantfinalIt is 20 degrees in Paris.',
        "text_after_call",
    ),
    "one call to another declared function": (
        _CALL_TWO_TOOLS,
        'analysisCheck the time.assistantcommentary to=functions.get_time json{"city":"Paris"}',
        "wrong_function",
    ),
    "second final message": (
        _MATH,
        "analysisSum 391.assistantfinalAnswer: 391assistantfinalAnswer: 391",
        "header_in_content",
    ),
}


def _served_answer(served, parts, raw: str) -> tuple[build_replay.Candidate, dict | None, str]:
    source, text, tools, check = parts
    candidate = build_replay.Candidate(
        source, 7, ({"role": "user", "content": text},), tuple(tools) if tools else None, check
    )
    message = served(raw, tools)
    response = {
        "choices": [{"message": message, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop"}],
        "usage": {"total_tokens": 200},
    }
    row, reason = build_replay.answer_row(candidate, response, "base", 16384, 4096)
    return candidate, row, reason


@pytest.mark.parametrize("label", list(SERVED_SHAPES))
def test_served_reasoning_trains_the_analysis_text_or_drops_the_row(served, label):
    parts, raw, expected = SERVED_SHAPES[label]
    _, row, reason = _served_answer(served, parts, raw)
    if isinstance(expected, str):
        assert (row, reason) == (None, expected)
        return
    assert reason == "kept"
    analysis, final, arguments = expected
    turn = row["messages"][-1]
    if arguments is None:
        assert (turn["thinking"], turn["content"]) == (analysis, final) and "tool_calls" not in turn
    else:
        assert turn["content"] == analysis and "thinking" not in turn
        assert json.loads(turn["tool_calls"][0]["function"]["arguments"]) == arguments


def test_a_clean_reasoning_server_drops_every_row():
    candidate = build_replay.Candidate(_MATH[0], 7, ({"role": "user", "content": _MATH[1]},), None, _MATH[3])
    response = {
        "choices": [
            {
                "message": {"role": "assistant", "reasoning": "17*23 is 391.", "content": "Answer: 391"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"total_tokens": 200},
    }
    assert build_replay.answer_row(candidate, response, "base", 16384, 4096) == (None, "reasoning_shape")


def test_a_run_against_the_served_shapes_trains_no_channel_words(tmp_path, monkeypatch, served):
    """Every fixture answered as the real server would return it: each quota fills and no turn keeps a channel or
    role word."""

    def stream_endpoint(base_url, model, messages, tools, max_tokens):
        answer = good_endpoint(base_url, model, messages, tools, max_tokens)["choices"][0]["message"]
        if answer.get("tool_calls"):
            name = answer["tool_calls"][0]["function"]["name"]
            raw = f'analysisCall {name}.assistantcommentary to=functions.{name} json{{"arg":"x"}}'
        else:
            raw = f"analysisWork it out.assistantfinal{answer['content']}"
        return {"choices": [{"message": served(raw, tools), "finish_reason": "stop"}], "usage": {"total_tokens": 200}}

    summary, rows = _run(tmp_path, monkeypatch, endpoint=stream_endpoint)
    assert summary["short"] == [] and len(rows) == 24
    for row in rows:
        turn = row["messages"][-1]
        if turn.get("tool_calls"):
            assert turn["content"] == f"Call {turn['tool_calls'][0]['function']['name']}."
        else:
            assert turn["thinking"] == "Work it out."
            assert not turn["content"].startswith(("analysis", "final", "assistant"))


def test_served_rows_render_the_stream_they_came_from(served):
    """The trained turn of each kept shape, through the SFT chat template, is the stream's own channels."""
    AutoTokenizer = pytest.importorskip("transformers").AutoTokenizer

    from halo.data.chat_render import render_chat_template
    from halo.model_loading.tokenizer_setup import load_chat_template, set_run_chat_template
    from tests.common.repo import REPO_ROOT

    tokenizer = _hub(AutoTokenizer)
    template = REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"
    set_run_chat_template(tokenizer, load_chat_template(str(template)))
    for label, (parts, raw, expected) in SERVED_SHAPES.items():
        if isinstance(expected, str):
            continue
        _, row, _ = _served_answer(served, parts, raw)
        tools = {"tools": row["tools"]} if row["tools"] is not None else {}
        text = render_chat_template(tokenizer, row["messages"], **tools)
        prompt = render_chat_template(tokenizer, row["messages"][:-1], add_generation_prompt=True, **tools)
        assert text.startswith(prompt), label
        trained = prompt[-len("<|start|>assistant") :] + text[len(prompt) :]
        analysis, final, arguments = expected
        head = f"<|start|>assistant<|channel|>analysis<|message|>{analysis}<|end|>"
        if arguments is None:
            assert trained == head + f"<|start|>assistant<|channel|>final<|message|>{final}<|return|>", label
        else:
            head += "<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>"
            assert trained.startswith(head) and trained.endswith("<|call|>"), label
            assert json.loads(trained[len(head) : -len("<|call|>")]) == arguments, label


# --- the CLI and the wire ------------------------------------------------------------------------------------------


class _Endpoint(http.server.BaseHTTPRequestHandler):
    """``GET /v1/models`` lists ``base``; ``POST /v1/chat/completions`` records the request and answers as
    ``good_endpoint``, or with the wire failure ``server.failure(text, tools)`` names."""

    def do_GET(self):
        self.server.model_lists += 1
        self._send(200, json.dumps({"object": "list", "data": [{"id": "base"}]}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        headers = {key.lower(): value for key, value in self.headers.items()}
        self.server.seen.append({"path": self.path, "headers": headers, "body": body})
        tools = body.get("tools")
        failure = self.server.failure(body["messages"][-1]["content"], tools)
        if failure == "disconnect":
            self.close_connection = True
            return
        if failure == "incomplete":
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b'{"choices"')
            self.close_connection = True
            return
        if failure == "not_json":
            self._send(200, b"<html>busy</html>")
            return
        if failure == "server_error":
            self.send_error(500)
            return
        if failure == "malformed":
            # An HTTP 200 whose body is not an OpenAI response (a proxy/gateway error payload).
            self._send(200, b'{"error": "upstream"}')
            return
        answer = good_endpoint(None, body["model"], body["messages"], tools, body["max_tokens"])
        if failure == "no_usage":
            answer["usage"] = None
        if failure == "no_reasoning":
            del answer["choices"][0]["message"]["reasoning"]
        self._send(200, json.dumps(answer).encode())

    def _send(self, status: int, payload: bytes):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


class _EndpointServer(http.server.ThreadingHTTPServer):
    # build() fires ``concurrency`` (32) connections at once; the stdlib default backlog of 5 drops a connection
    # under load and makes ``test_a_broken_response_costs_its_row_and_not_the_run`` flaky.
    request_queue_size = 64


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    httpd = _EndpointServer(("127.0.0.1", 0), _Endpoint)
    httpd.daemon_threads = True
    httpd.seen, httpd.model_lists, httpd.failure = [], 0, lambda text, tools: None
    httpd.url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def _main(monkeypatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["build_replay.py", *argv])
    return build_replay.main()


def test_the_script_runs_by_path_without_pythonpath(tmp_path):
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "--dry_run" in result.stdout


def test_the_script_folder_does_not_shadow_the_hub_datasets_package(tmp_path):
    # Run by path, Python puts the script's folder first on sys.path, where datasets.py would hide the Hub package
    # load_source imports.
    code = (
        "import runpy, sys; sys.path.insert(0, sys.argv[1]); runpy.run_path(sys.argv[2]); "
        "import datasets; print(hasattr(datasets, 'load_dataset'))"
    )
    environment = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    result = subprocess.run(
        [sys.executable, "-c", code, str(SCRIPT.parent), str(SCRIPT)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "True"


def test_a_model_run_sends_openai_requests_and_exits_0(tmp_path, monkeypatch, server, capsys):
    output = tmp_path / "replay.jsonl"
    code = _main(
        monkeypatch,
        "--base_url",
        server.url,
        "--model",
        "base",
        "--total",
        "12",
        "--oversample",
        "1.0",
        "--output",
        str(output),
    )
    summary = json.loads(capsys.readouterr().out)
    assert code == 0 and summary["short"] == [] and summary["rows"] == 12 == len(_rows(output))
    assert server.model_lists == 1  # the served name is checked before any request
    assert len(server.seen) == sum(stats["candidates"] for stats in summary["sources"].values()) == 12
    for request in server.seen:
        assert request["path"] == "/v1/chat/completions"
        assert request["headers"]["authorization"] == "Bearer EMPTY"
        assert request["headers"]["content-type"] == "application/json"
        body = request["body"]
        assert (body["model"], body["temperature"], body["max_tokens"]) == ("base", 0.0, 4096)
        assert body["stop_token_ids"] == [200012]  # <|call|>, as Halo's rollout_stop_tokens sends it
        assert body["messages"][0]["role"] == "user" and len(body["messages"]) == 1
        if "tools" in body:
            assert body["tool_choice"] == "auto" and body["tools"][0]["type"] == "function"
        else:
            assert "tool_choice" not in body
    assert sum("tools" in request["body"] for request in server.seen) == sum(
        quota for name, quota in quotas(12).items() if name.startswith("glaive")
    )


def test_requests_send_the_servers_own_key_and_never_a_hosted_vendors(monkeypatch, server):
    """Halo's rule for a self-hosted server (halo/inference/endpoints.py): VLLM_API_KEY, else the EMPTY placeholder;
    OPENAI_API_KEY never goes to the host --base_url names."""
    messages = [{"role": "user", "content": "Tom has 1 apples and buys 1 more. How many apples does he have?"}]
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-must-not-leak")
    build_replay.chat(server.url, "base", messages, None, 64)
    monkeypatch.setenv("VLLM_API_KEY", "vllm-test-key")
    build_replay.chat(server.url, "base", messages, None, 64)
    sent = [request["headers"]["authorization"] for request in server.seen]
    assert sent == ["Bearer EMPTY", "Bearer vllm-test-key"]


def test_a_broken_response_costs_its_row_and_not_the_run(tmp_path, monkeypatch, server):
    def failure(text, tools):
        if tools:
            return "no_usage" if "Please use" in text else "server_error"
        if "apples" in text:
            return "disconnect"
        if "right" in text:
            return "incomplete"
        return "not_json"

    server.failure = failure
    summary = build(tmp_path / "replay.jsonl", base_url=server.url, model="base", total=24, oversample=1.0)
    sources = summary["sources"]
    for name in ("gsm8k", "mmlu_auxiliary_train", "dolly_format", "glaive_no_call"):
        assert sources[name]["request_error"] == sources[name]["candidates"], name
    assert sources["glaive_call"]["kept"] == sources["glaive_call"]["quota"]  # usage: null is no failure
    assert sorted(summary["short"]) == ["dolly_format", "glaive_no_call", "gsm8k", "mmlu_auxiliary_train"]
    assert {row["source"]["name"] for row in _rows(tmp_path / "replay.jsonl")} == {"glaive_call"}


def test_a_malformed_200_body_costs_its_row_and_not_the_run(tmp_path, monkeypatch, server):
    """An HTTP 200 whose JSON has no OpenAI shape must cost one row, never crash the whole 2,250-row run."""
    server.failure = lambda text, tools: "malformed"
    summary = build(tmp_path / "replay.jsonl", base_url=server.url, model="base", total=24, oversample=1.0)
    for name, stats in summary["sources"].items():
        assert stats["request_error"] == stats["candidates"], name
    assert summary["rows"] == 0 and not (tmp_path / "replay.jsonl").read_text(encoding="utf-8")


def test_a_server_without_reasoning_fails_the_run(tmp_path, monkeypatch, server, capsys):
    server.failure = lambda text, tools: "no_reasoning"
    output = tmp_path / "replay.jsonl"
    code = _main(monkeypatch, "--base_url", server.url, "--model", "base", "--total", "12", "--output", str(output))
    summary = json.loads(capsys.readouterr().out)
    assert code == 1 and summary["rows"] == 0 and output.read_text(encoding="utf-8") == ""
    assert all(stats["no_reasoning"] == stats["candidates"] for stats in summary["sources"].values())


def test_a_model_the_endpoint_does_not_serve_stops_before_any_request(tmp_path, monkeypatch, server):
    with pytest.raises(SystemExit, match="does not serve a model named 'other'"):
        _main(monkeypatch, "--base_url", server.url, "--model", "other", "--output", str(tmp_path / "r.jsonl"))
    assert server.seen == [] and not (tmp_path / "r.jsonl").exists()


def test_a_model_run_needs_a_model_and_an_endpoint(monkeypatch):
    monkeypatch.delenv("PATCHPROOF_BASE_URL", raising=False)
    monkeypatch.delenv("VLLM_SERVER_URL", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        _main(monkeypatch, "--model", "base")
    assert exit_info.value.code == 2


def test_the_dry_run_never_writes_the_trained_file_by_default(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build_replay, "chat", lambda *args: pytest.fail("the dry run called the model"))
    assert _main(monkeypatch, "--dry_run", "--total", "12") == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["output"] == build_replay.DEFAULT_DRY_RUN_OUTPUT
    assert len(_rows(tmp_path / build_replay.DEFAULT_DRY_RUN_OUTPUT)) == summary["rows"] > 0
    assert not (tmp_path / build_replay.DEFAULT_OUTPUT).exists()
