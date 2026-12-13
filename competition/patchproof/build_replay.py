"""General-capability replay rows for the PatchProof SFT warm-start, answered by the base model itself.

    python competition/patchproof/build_replay.py \\
        --base_url http://host:8000/v1 --model unsloth/gpt-oss-20b-BF16 \\
        --output patchproof-sft/replay.jsonl

LoRA SFT on patching episodes alone can erode what the base model already does well, and the organizers'
private regression check scores instruction following, knowledge, math and tool use. This script builds
about 1,500 replay rows across those four skills and the base model answers every prompt through an
OpenAI-compatible vLLM endpoint (self-distillation), so the rows pull the adapter back toward base behavior:

- math: GSM8K ``main`` train, answer checked against the reference number;
- knowledge: MMLU ``auxiliary_train`` (never ``dev`` or ``test``), letter checked against the key; only questions of
  at most 300 characters, as most longer ones are reading-comprehension passages, so the rows test recall;
- format: Dolly-15k train instructions (no context) with one or two programmatically checked format
  constraints, never IFEval (its prompts are the eval set);
- tool use: Glaive function-calling v2 train, first user turn with its declared functions: rows whose
  reference answers that turn with a function call (after a preamble or not, before the next user turn)
  must call that function once, and rows whose reference answers it without a call (irrelevant or
  underspecified requests) must not call anything.

Only answers that pass their source's check and carry the model's reasoning become rows, so the replay keeps the
base model's correct behavior: a wrong answer, a call to the wrong function, a call whose arguments the server could
not parse (its tool parser's ``_raw`` wrapper) and an answer cut by its budget are all dropped. One repair stays out of
reach: the tool parser rewrites Python-literal arguments (single quotes, ``True``) as JSON, which the response cannot
tell from JSON the model wrote, so such a call trains in its JSON form. Every source is a train split pinned to a Hub
commit.
Sampling is seeded per source (``--seed``), prompts are deduplicated on their user text across sources (one
sentence asked with different function lists is one prompt), and a prompt too long to fit
``--max_length`` with its answer is dropped before any request. Each source draws ``--oversample`` times
its quota so the checks can drop answers and still fill it; a source left short fails the run after the
rows are written.

Rows match what ``prepare_sft.py`` writes (``messages`` through its ``to_sft_messages``, ``tools``,
``task_id``, ``family``, ``metric``): reasoning on a tool-call turn moves into ``content``, a last plain
answer keeps it as ``thinking``. Rows carry no system message, as the requests did not, and ``tools`` is
null on rows sent without tools. A ``source`` column records the dataset, revision, split, row, license
and answering model for the HF dataset card. ``--dry_run`` writes the prompts the run would send and
calls no model.

The endpoint must be the server ``serving.py`` launches (reasoning parser ``openai_gptoss``, harmony pipeline off). It
returns ``reasoning`` as a slice of the detokenized stream: the leading channel word ``analysis`` and, before a
tool call, the next message's role word ``assistant``. Each row trains the analysis text between them; an answer of
any other shape (a commentary preamble, two analysis messages, an unparsed call left in the content) is dropped
under its own reason, as is text after a parsed call or another message's header left in the answer. A server that
returns clean reasoning therefore drops every row and the run exits 1. Each request carries the ``<|call|>`` stop
token, as Halo's ``rollout_stop_tokens`` does, so a call turn ends at its call whatever the server's generation
config holds, and the bearer key is ``$VLLM_API_KEY`` (the server's ``--api-key``) or ``EMPTY``, never a hosted
vendor's key.

First live run: start with a small ``--total`` (say 40), read the summary and a few kept ``glaive_call`` rows. A
non-zero ``text_after_call`` count means the ``<|call|>`` stop is not taking effect on that server.
"""

import argparse
import http.client
import json
import os
import random
import re
import sys
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

# Run as ``python competition/patchproof/build_replay.py`` from any cwd: Python puts this file's folder, not the
# checkout, on ``sys.path``, so put the checkout root first, as eval_patchproof.py does, and drop that folder: its
# datasets.py would shadow the Hub ``datasets`` package load_source imports.
_CHECKOUT = Path(__file__).resolve().parents[2]
sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != Path(__file__).resolve().parent]
if str(_CHECKOUT) not in sys.path:
    sys.path.insert(0, str(_CHECKOUT))

from competition.patchproof.prepare_sft import to_sft_messages  # noqa: E402
from competition.patchproof.serving import check_served_model, resolve_endpoint  # noqa: E402


@dataclass(frozen=True)
class Source:
    """One replay source: a pinned train split, its share of the mix and its skill."""

    name: str
    category: str
    dataset: str
    config: str | None
    split: str
    revision: str
    license: str
    share: float


SOURCES: tuple[Source, ...] = (
    Source("gsm8k", "math", "openai/gsm8k", "main", "train", "740312add88f781978c0658806c59bc2815b9866", "mit", 0.25),
    Source(
        "mmlu_auxiliary_train",
        "knowledge",
        "cais/mmlu",
        "auxiliary_train",
        "train",
        "c30699e8356da336a370243923dbaf21066bb9fe",
        "mit",
        0.25,
    ),
    Source(
        "dolly_format",
        "format",
        "databricks/databricks-dolly-15k",
        None,
        "train",
        "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        "cc-by-sa-3.0",
        0.25,
    ),
    Source(
        "glaive_call",
        "tool_use",
        "glaiveai/glaive-function-calling-v2",
        None,
        "train",
        "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac",
        "apache-2.0",
        1 / 6,
    ),
    Source(
        "glaive_no_call",
        "tool_use",
        "glaiveai/glaive-function-calling-v2",
        None,
        "train",
        "e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac",
        "apache-2.0",
        1 / 12,
    ),
)

DEFAULT_TOTAL = 1500
DEFAULT_OVERSAMPLE = 1.5
DEFAULT_OUTPUT = "patchproof-sft/replay.jsonl"
DEFAULT_DRY_RUN_OUTPUT = "patchproof-sft/replay-prompts.jsonl"  # never the trained file: its rows have no answers
DEFAULT_MAX_LENGTH = 16384  # the SFT warm-start's max_length: a longer row is dropped whole by the trainer
DEFAULT_MAX_NEW_TOKENS = 4096
DEFAULT_CONCURRENCY = 32
# The harmony header, default system block and turn markers the render adds around the counted text.
TEMPLATE_RESERVE_TOKENS = 256
REQUEST_TIMEOUT_S = 600
# gpt-oss's <|call|>: no eos of the tokenizer, so a harmony-disabled server stops at it only through a stop list.
CALL_TOKEN_ID = 200012
# Halo's engine cuts (halo/inference/response.py ENGINE_CUT_FINISH_REASONS): never the model's whole answer.
_CUT_FINISH_REASONS = ("length", "abort")
TEMPERATURE = 0.0  # the base model's mode: the anchor, and the same answers on a rerun
DOLLY_CATEGORIES = frozenset({"open_qa", "general_qa", "brainstorming", "creative_writing"})
_GLAIVE_FUNCTIONS_MARKER = "Use them if required -"
# The first user turn and every assistant message (and function response) up to the next user turn.
_GLAIVE_FIRST_EXCHANGE = re.compile(r"\s*USER:\s*(.*?)\s*ASSISTANT:\s*(.*?)\s*(?:\n\s*USER:|\Z)", re.S)
_GLAIVE_CALL_NAME = re.compile(r'"name"\s*:\s*"([^"]+)"')
_ANSWER_NUMBER = re.compile(r"Answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)")
_ANSWER_LETTER = re.compile(r"Answer:\s*\**\s*\(?([A-J])\b")
_LETTERS = "ABCDEFGHIJ"
# Longer auxiliary_train questions are mostly reading-comprehension passages; the cap keeps the rows on recall.
MMLU_MAX_QUESTION_CHARS = 300
# The served reasoning opens with the analysis channel word and, before a call, ends with the next role word.
_ANALYSIS_WORD = "analysis"
_ROLE_WORD = "assistant"
# Another message's header left in the reasoning: a preamble or a second analysis message, not one analysis turn.
_HEADER_RESIDUE = ("assistantanalysis", "assistantcommentary", "assistantfinal")


@dataclass(frozen=True)
class Candidate:
    """One prompt to send: the request messages and tools, and what its answer is checked against."""

    source: Source
    row: int
    messages: tuple[dict, ...]
    tools: tuple[dict, ...] | None
    check: dict


def quotas(total: int) -> dict[str, int]:
    """Each source's row count for ``total`` rows: its share, rounded by largest remainder so the counts sum to it."""
    exact = {source.name: source.share * total for source in SOURCES}
    counts = {name: int(value) for name, value in exact.items()}
    by_remainder = sorted(exact, key=lambda name: (counts[name] - exact[name], name))
    for name in by_remainder[: total - sum(counts.values())]:
        counts[name] += 1
    return counts


@cache
def load_source(dataset: str, config: str | None, split: str, revision: str) -> tuple[dict, ...]:
    """Every row of one pinned split, from the Hub (or the local HF cache). Tests replace this seam."""
    from datasets import load_dataset

    return tuple(load_dataset(dataset, config, split=split, revision=revision))


# --- prompts and checks, per source -------------------------------------------------------------------------


def gsm8k_prompt(row: dict) -> tuple[list[dict], None, dict] | None:
    gold = row["answer"].split("####")[-1].strip().replace(",", "")
    text = (
        f"{row['question'].strip()}\n\nSolve the problem step by step. "
        "End with a final line of the form 'Answer: <number>'."
    )
    return [{"role": "user", "content": text}], None, {"number": float(gold)}


def check_math(check: dict, content: str) -> str | None:
    found = _ANSWER_NUMBER.findall(content)
    if not found:
        return "no_answer_line"
    return None if float(found[-1].replace(",", "")) == check["number"] else "wrong_answer"


def mmlu_prompt(row: dict) -> tuple[list[dict], None, dict] | None:
    item = row.get("train", row)  # cais/mmlu auxiliary_train nests each row under "train"
    choices = item["choices"]
    if len(item["question"]) > MMLU_MAX_QUESTION_CHARS or not 2 <= len(choices) <= len(_LETTERS):
        return None
    options = "\n".join(f"{_LETTERS[index]}. {choice.strip()}" for index, choice in enumerate(choices))
    text = (
        f"{item['question'].strip()}\n\n{options}\n\nChoose the correct option. "
        "End with a final line of the form 'Answer: <letter>'."
    )
    return [{"role": "user", "content": text}], None, {"letter": _LETTERS[item["answer"]]}


def check_knowledge(check: dict, content: str) -> str | None:
    found = _ANSWER_LETTER.findall(content)
    if not found:
        return "no_answer_line"
    return None if found[-1] == check["letter"] else "wrong_answer"


def _strip_fence(text: str) -> str:
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
    return fenced.group(1) if fenced else text


def _is_json(text: str) -> bool:
    try:
        json.loads(_strip_fence(text))
    except json.JSONDecodeError:
        return False
    return True


def _has_letters(text: str) -> bool:
    return any(character.isalpha() for character in text)


_END_PHRASES = ("Hope this helps.", "Let me know if you need anything else.", "That is all.")


def _constraint(key: str, rng: random.Random) -> dict:
    """The parameters of one format constraint; ``constraint_text`` and ``constraint_holds`` read them."""
    if key == "max_words":
        return {"key": key, "n": rng.choice((50, 80, 120))}
    if key == "min_words":
        return {"key": key, "n": rng.choice((150, 200, 300))}
    if key == "bullets":
        return {"key": key, "n": rng.randint(3, 6)}
    if key == "sections":
        return {"key": key, "n": rng.randint(2, 4)}
    if key == "highlight":
        return {"key": key, "n": rng.randint(2, 3)}
    if key == "end_phrase":
        return {"key": key, "phrase": rng.choice(_END_PHRASES)}
    return {"key": key}


def constraint_text(spec: dict) -> str:
    key = spec["key"]
    texts = {
        "lowercase": "Write your whole response in lowercase letters only; use no capital letters at all.",
        "uppercase": "Write your whole response in capital letters only.",
        "max_words": f"Keep your response under {spec.get('n')} words.",
        "min_words": f"Your response must be at least {spec.get('n')} words long.",
        "bullets": f"Format your response as exactly {spec.get('n')} markdown bullet points, each on its own line "
        "starting with '* '.",
        "sections": f"Divide your response into {spec.get('n')} sections, each starting with a line 'SECTION k' "
        f"(k from 1 to {spec.get('n')}).",
        "highlight": f"Highlight at least {spec.get('n')} parts of your response with markdown italics, for example "
        "*a highlighted part*.",
        "end_phrase": f'End your response with the exact phrase "{spec.get("phrase")}" and nothing after it.',
        "postscript": "After the main response, add a postscript that starts with 'P.S.'.",
        "no_commas": "Do not use any commas anywhere in your response.",
        "title": "Begin with a title wrapped in double angle brackets, like <<my title>>.",
        "json": "Return your entire response as valid JSON; you may wrap it in a ```json code block.",
        "quotation": "Wrap your entire response in double quotation marks.",
    }
    return texts[key]


def constraint_holds(spec: dict, text: str) -> bool:
    key, n = spec["key"], spec.get("n", 0)
    if key == "lowercase":
        return text == text.lower() and _has_letters(text)
    if key == "uppercase":
        return text == text.upper() and _has_letters(text)
    if key == "max_words":
        return 0 < len(text.split()) < n
    if key == "min_words":
        return len(text.split()) >= n
    if key == "bullets":
        return len(re.findall(r"^\s*[*-]\s", text, re.M)) == n
    if key == "sections":
        return re.findall(r"^\s*\**SECTION\s+(\d+)", text, re.M) == [str(index) for index in range(1, n + 1)]
    if key == "highlight":
        return len(re.findall(r"(?<!\*)\*[^\n*]+\*(?!\*)", text)) >= n
    if key == "end_phrase":
        return text.rstrip().endswith(spec["phrase"])
    if key == "postscript":
        return re.search(r"^\s*P\.S\.", text, re.M) is not None
    if key == "no_commas":
        return "," not in text
    if key == "title":
        return re.search(r"<<[^<>\n]+>>", text) is not None
    if key == "json":
        return _is_json(text)
    if key == "quotation":
        stripped = text.strip()
        return len(stripped) > 1 and stripped.startswith('"') and stripped.endswith('"')
    raise ValueError(f"unknown constraint {key!r}")


CONSTRAINT_KEYS = (
    "lowercase",
    "uppercase",
    "max_words",
    "min_words",
    "bullets",
    "sections",
    "highlight",
    "end_phrase",
    "postscript",
    "no_commas",
    "title",
    "json",
    "quotation",
)
# Constraints that own the whole response shape, so they are never paired.
SOLO_CONSTRAINTS = frozenset({"json", "quotation"})
CONFLICTS = frozenset(
    frozenset(pair)
    for pair in (
        ("lowercase", "uppercase"),
        ("lowercase", "end_phrase"),
        ("lowercase", "postscript"),
        ("lowercase", "sections"),
        ("uppercase", "end_phrase"),
        ("max_words", "min_words"),
        ("bullets", "sections"),
        ("end_phrase", "postscript"),
    )
)


def pick_constraints(rng: random.Random) -> list[dict]:
    """One constraint, or two that can hold together (half the time, never with a solo constraint)."""
    first = rng.choice(CONSTRAINT_KEYS)
    keys = [first]
    if first not in SOLO_CONSTRAINTS and rng.random() < 0.5:
        partners = [
            key
            for key in CONSTRAINT_KEYS
            if key != first and key not in SOLO_CONSTRAINTS and frozenset((first, key)) not in CONFLICTS
        ]
        keys.append(rng.choice(partners))
    return [_constraint(key, rng) for key in keys]


def dolly_prompt(row: dict, rng: random.Random) -> tuple[list[dict], None, dict] | None:
    if row["category"] not in DOLLY_CATEGORIES or row["context"].strip():
        return None
    specs = pick_constraints(rng)
    text = row["instruction"].strip() + "\n\n" + " ".join(constraint_text(spec) for spec in specs)
    return [{"role": "user", "content": text}], None, {"constraints": specs}


def check_format(check: dict, content: str) -> str | None:
    return None if all(constraint_holds(spec, content) for spec in check["constraints"]) else "constraint_failed"


def glaive_functions(system: str) -> list[dict] | None:
    """The OpenAI tool schemas a Glaive system turn declares, or ``None`` if it declares none or one is malformed."""
    if _GLAIVE_FUNCTIONS_MARKER not in system:
        return None
    text = system.split(_GLAIVE_FUNCTIONS_MARKER, 1)[1]
    decoder = json.JSONDecoder()
    functions: list[dict] = []
    position = 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            break
        try:
            function, position = decoder.raw_decode(text, position)
        except json.JSONDecodeError:
            return None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            return None
        functions.append({"type": "function", "function": function})
    return functions or None


def glaive_prompt(row: dict, want_call: bool) -> tuple[list[dict], list[dict], dict] | None:
    tools = glaive_functions(row["system"])
    exchange = _GLAIVE_FIRST_EXCHANGE.match(row["chat"])
    if tools is None or exchange is None or not exchange.group(1):
        return None
    reference = exchange.group(2)
    calls = "<functioncall>" in reference
    if calls != want_call:
        return None
    check: dict = {"call": calls}
    if calls:
        name = _GLAIVE_CALL_NAME.search(reference, reference.index("<functioncall>"))
        if name is None:
            return None
        check["name"] = name.group(1)
    return [{"role": "user", "content": exchange.group(1)}], tools, check


def check_tool_use(check: dict, content: str, tool_calls: list[dict]) -> str | None:
    if not check["call"]:
        return "called_on_no_call" if tool_calls else (None if content.strip() else "empty_answer")
    if len(tool_calls) != 1:
        # The harmony template renders one call per assistant turn; a second call would train as unseen.
        return "no_call" if not tool_calls else "multiple_calls"
    function = tool_calls[0]["function"]
    if function["name"] != check["name"]:
        return "wrong_function"
    try:
        arguments = json.loads(function["arguments"])
    except json.JSONDecodeError:
        return "bad_arguments"
    # The supported tool parser wraps arguments it cannot parse as {"_raw": text}, an object the model never wrote.
    return None if isinstance(arguments, dict) and list(arguments) != ["_raw"] else "bad_arguments"


def source_prompt(source: Source, row: dict, rng: random.Random) -> tuple[list[dict], list[dict] | None, dict] | None:
    if source.name == "gsm8k":
        return gsm8k_prompt(row)
    if source.name == "mmlu_auxiliary_train":
        return mmlu_prompt(row)
    if source.name == "dolly_format":
        return dolly_prompt(row, rng)
    return glaive_prompt(row, want_call=source.name == "glaive_call")


VERIFIERS: dict[str, Callable[[dict, str], str | None]] = {
    "math": check_math,
    "knowledge": check_knowledge,
    "format": check_format,
}


# --- sampling ---------------------------------------------------------------------------------------------


def _prompt_key(messages: list[dict]) -> str:
    return " ".join(" ".join(str(message["content"]).lower().split()) for message in messages)


def _prompt_chars(messages: list[dict], tools: list[dict] | None) -> int:
    return sum(len(str(message["content"])) for message in messages) + len(json.dumps(tools) if tools else "")


def build_candidates(
    total: int, seed: int, oversample: float, max_length: int, max_new_tokens: int
) -> tuple[list[Candidate], dict[str, dict[str, int]]]:
    """Each source's seeded draw of ``oversample`` times its quota, deduplicated across sources, and per-source
    counts. A prompt is dropped when its characters plus the answer budget and the template reserve pass
    ``max_length``: a cheap pre-filter, as characters usually outnumber tokens but rare code points do not; the
    bound that holds is the server's token count of each answer (``answer_row``)."""
    prompt_budget = max_length - max_new_tokens - TEMPLATE_RESERVE_TOKENS
    if prompt_budget <= 0:
        raise SystemExit(f"--max_new_tokens {max_new_tokens} leaves no room for a prompt in --max_length {max_length}")
    seen: set[str] = set()
    candidates: list[Candidate] = []
    counts: dict[str, dict[str, int]] = {}
    for source, quota in zip(SOURCES, quotas(total).values(), strict=True):
        rng = random.Random(f"{seed}:{source.name}")
        rows = load_source(source.dataset, source.config, source.split, source.revision)
        order = list(range(len(rows)))
        rng.shuffle(order)
        wanted = max(quota, round(quota * oversample))
        stats = {"quota": quota, "candidates": 0, "ineligible": 0, "duplicate": 0, "too_long_prompt": 0}
        for index in order:
            if stats["candidates"] == wanted:
                break
            built = source_prompt(source, rows[index], rng)
            if built is None:
                stats["ineligible"] += 1
                continue
            messages, tools, check = built
            key = _prompt_key(messages)
            if key in seen:
                stats["duplicate"] += 1
                continue
            if _prompt_chars(messages, tools) > prompt_budget:
                stats["too_long_prompt"] += 1
                continue
            seen.add(key)
            candidates.append(Candidate(source, index, tuple(messages), tuple(tools) if tools else None, check))
            stats["candidates"] += 1
        counts[source.name] = stats
    return candidates, counts


# --- the base model ---------------------------------------------------------------------------------------


def chat(base_url: str, model: str, messages: list[dict], tools: list[dict] | None, max_tokens: int) -> dict:
    """One chat completion from the OpenAI-compatible endpoint. Tests replace this seam with a fake endpoint."""
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": TEMPERATURE,
        "stop_token_ids": [CALL_TOKEN_ID],
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        # Halo's rule for a self-hosted server (halo/inference/endpoints.py resolve_local_server_api_key): its own
        # --api-key as VLLM_API_KEY, else the placeholder a keyless server accepts; never a hosted vendor's key.
        headers={
            "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY') or 'EMPTY'}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
        return json.loads(response.read().decode("utf-8"))


def analysis_text(reasoning: str, called: bool) -> str | None:
    """The analysis message's own text in the served ``reasoning``, or ``None`` when it is not one analysis message.

    The harmony-disabled server splits the detokenized stream, so ``reasoning`` keeps the channel word ``analysis``
    and, on a call turn, the ``assistant`` of the call's header. Both are required: the split cuts at the last
    ``commentary`` before the call, so a recipient-first header after reasoning that says ``commentary`` comes back cut
    short with no ``assistant`` suffix."""
    text = reasoning.strip()
    if not text.startswith(_ANALYSIS_WORD):
        return None
    text = text[len(_ANALYSIS_WORD) :]
    if called:
        if not text.endswith(_ROLE_WORD):
            return None
        text = text[: -len(_ROLE_WORD)]
    if any(residue in text for residue in _HEADER_RESIDUE):
        return None
    return text.strip()


def answer_row(
    candidate: Candidate, response: dict, model: str, max_length: int, max_new_tokens: int
) -> tuple[dict | None, str]:
    """``(row, "kept")`` for an answer that passes its source's check, else ``(None, drop reason)``."""
    choice = response["choices"][0]
    usage = response.get("usage") or {}
    # As Halo's get_finish_reason: an answer that spent its whole budget is cut whatever the label, since vLLM labels a
    # call it salvaged from a cut turn ``tool_calls``.
    if (choice.get("finish_reason") or choice.get("stop_reason")) in _CUT_FINISH_REASONS or (
        usage.get("completion_tokens") or 0
    ) >= max_new_tokens:
        return None, "truncated"
    if (usage.get("total_tokens") or 0) > max_length - TEMPLATE_RESERVE_TOKENS:
        return None, "too_long"
    message = choice["message"]
    content = message.get("content") or ""
    tool_calls = [
        {
            "id": f"call_{candidate.row}_{position}",
            "type": "function",
            "function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]},
        }
        for position, call in enumerate(message.get("tool_calls") or [])
    ]
    # vLLM answers ``reasoning``, SGLang ``reasoning_content`` (as teacher_smoke.py reads them). Either is read as the
    # serving.py launch's stream slice (analysis_text); a server that returns clean reasoning drops every row.
    served = message.get("reasoning") or message.get("reasoning_content") or ""
    if not served.strip():
        # gpt-oss always reasons: none here means a server without the reasoning parser, whose content may still hold
        # the analysis text, or a row that would train an empty analysis turn the model never emitted.
        return None, "no_reasoning"
    reasoning = analysis_text(served, bool(tool_calls))
    if reasoning is None:
        return None, "reasoning_shape"
    if not reasoning:
        return None, "no_reasoning"
    if tool_calls and content.strip():
        # Text generated after the call (a server that did not stop at <|call|>) would train as analysis before it.
        return None, "text_after_call"
    if not tool_calls and "to=functions." in content:
        return None, "unparsed_call"
    if any(residue in content for residue in _HEADER_RESIDUE):
        return None, "header_in_content"
    if candidate.tools is not None:
        reason = check_tool_use(candidate.check, content, tool_calls)
    elif tool_calls:
        reason = "called_without_tools"
    elif not content.strip():
        reason = "empty_answer"
    else:
        reason = VERIFIERS[candidate.source.category](candidate.check, content)
    if reason is not None:
        return None, reason
    assistant: dict = {"role": "assistant", "content": content, "reasoning_content": reasoning}
    if tool_calls:
        # Content beside a call is blank here; to_sft_messages would join even whitespace to the analysis.
        assistant["content"] = ""
        assistant["tool_calls"] = tool_calls
    # to_sft_messages places the reasoning as prepare_sft does (C3); the replay request had no system turn, so its
    # leading system message is dropped and the row trains exactly the conversation the base model answered.
    messages = to_sft_messages({"messages": [*candidate.messages, assistant]}, "")[1:]
    return row_for(candidate, messages, model), "kept"


def row_for(candidate: Candidate, messages: list[dict], model: str | None) -> dict:
    source = candidate.source
    return {
        "messages": messages,
        "tools": list(candidate.tools) if candidate.tools is not None else None,
        "task_id": f"replay/{source.name}/{candidate.row}",
        "family": f"replay_{source.category}",
        "metric": "replay",
        "source": {
            "name": source.name,
            "dataset": source.dataset,
            "config": source.config,
            "split": source.split,
            "revision": source.revision,
            "row": candidate.row,
            "license": source.license,
            "answered_by": model,
        },
    }


def build(
    output_path: str | Path,
    *,
    base_url: str | None,
    model: str | None,
    seed: int = 0,
    total: int = DEFAULT_TOTAL,
    oversample: float = DEFAULT_OVERSAMPLE,
    max_length: int = DEFAULT_MAX_LENGTH,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    concurrency: int = DEFAULT_CONCURRENCY,
    dry_run: bool = False,
) -> dict:
    candidates, counts = build_candidates(total, seed, oversample, max_length, max_new_tokens)
    if dry_run:
        rows = [row_for(candidate, list(candidate.messages), None) for candidate in candidates]
    else:

        def ask(candidate: Candidate) -> tuple[dict | None, str]:
            try:
                response = chat(
                    base_url,
                    model,
                    list(candidate.messages),
                    list(candidate.tools) if candidate.tools else None,
                    max_new_tokens,
                )
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as error:
                print(f"request failed for {candidate.source.name} row {candidate.row}: {error}", file=sys.stderr)
                return None, "request_error"
            try:
                return answer_row(candidate, response, model, max_length, max_new_tokens)
            except (KeyError, IndexError, TypeError, AttributeError) as error:
                # An HTTP 200 body without the OpenAI shape (a proxy/gateway error payload) must cost this row only.
                print(f"malformed response for {candidate.source.name} row {candidate.row}: {error}", file=sys.stderr)
                return None, "request_error"

        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            results = list(pool.map(ask, candidates))
        rows = []
        for candidate, (row, reason) in zip(candidates, results, strict=True):
            stats = counts[candidate.source.name]
            if row is not None and stats.get("kept", 0) == stats["quota"]:
                reason = "over_quota"
            stats[reason] = stats.get(reason, 0) + 1
            if reason == "kept":
                rows.append(row)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            # Insertion order, as prepare_sft.py writes: the template renders tool parameters in stored order, so a
            # sorted row would train a context the base model was never sent.
            handle.write(json.dumps(row) + "\n")
    short = [] if dry_run else [name for name, stats in counts.items() if stats.get("kept", 0) < stats["quota"]]
    return {"dry_run": dry_run, "rows": len(rows), "sources": counts, "short": short, "output": str(destination)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output",
        default=None,
        help=f"Replay rows output (JSONL; default: {DEFAULT_OUTPUT}, or {DEFAULT_DRY_RUN_OUTPUT} under --dry_run).",
    )
    parser.add_argument(
        "--base_url",
        default=None,
        help="The base model's OpenAI-compatible endpoint (http://host:port/v1). Else "
        "$PATCHPROOF_BASE_URL, else $VLLM_SERVER_URL (+/v1).",
    )
    parser.add_argument("--model", default=None, help="The served base model name (required unless --dry_run).")
    parser.add_argument("--seed", type=int, default=0, help="Sampling seed (default: %(default)s).")
    parser.add_argument("--total", type=int, default=DEFAULT_TOTAL, help="Replay rows to keep (default: %(default)s).")
    parser.add_argument(
        "--oversample",
        type=float,
        default=DEFAULT_OVERSAMPLE,
        help="Prompts sent per kept row, so checked-out answers still fill each quota (default: %(default)s).",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help="The SFT max_length a row must fit (default: %(default)s).",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Answer budget per request; a truncated answer is dropped (default: %(default)s).",
    )
    parser.add_argument(
        "--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Requests in flight (default: %(default)s)."
    )
    parser.add_argument("--dry_run", action="store_true", help="Write the prompts only; call no model.")
    args = parser.parse_args()
    base_url = None
    if not args.dry_run:
        endpoint = resolve_endpoint(args.base_url)
        if endpoint is None or not args.model:
            parser.error(
                "a model run needs --model and an endpoint (--base_url, $PATCHPROOF_BASE_URL or "
                "$VLLM_SERVER_URL); use --dry_run to write prompts only"
            )
        base_url = endpoint[0]
        check_served_model(base_url, args.model)
    summary = build(
        args.output or (DEFAULT_DRY_RUN_OUTPUT if args.dry_run else DEFAULT_OUTPUT),
        base_url=base_url,
        model=args.model,
        seed=args.seed,
        total=args.total,
        oversample=args.oversample,
        max_length=args.max_length,
        max_new_tokens=args.max_new_tokens,
        concurrency=args.concurrency,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    if summary["short"]:
        print(f"short of quota: {summary['short']}; raise --oversample and rerun", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
