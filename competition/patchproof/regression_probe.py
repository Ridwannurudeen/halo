"""General-capability regression probe: the base model against our checkpoint, through the served endpoint.

    # 1. Fix the threshold first: base against a zero adapter (or base against base), same launch line.
    PATCHPROOF_BASE_URL=http://host:8000/v1 \\
    python competition/patchproof/regression_probe.py --calibrate \\
        --base_model unsloth/gpt-oss-20b-BF16 --candidate_model zero \\
        --calibration results/regression-probe/calibration.json

    # 2. Judge a checkpoint against that band.
    PATCHPROOF_BASE_URL=http://host:8000/v1 \\
    python competition/patchproof/regression_probe.py \\
        --base_model unsloth/gpt-oss-20b-BF16 --candidate_model patchproof \\
        --calibration results/regression-probe/calibration.json

The Halo judges dock points from a fine-tune that gets worse at instruction following, general knowledge, math or
tool use, on private sets. This probe watches the same four axes on small public slices, scored by stdlib code:

- ``ifeval``: google/IFEval, prompt-level strict accuracy (every instruction of a prompt must pass). The checks are a
  port of the official verifiable-instruction checkers. Prompts naming an instruction the port leaves out
  (``UNSUPPORTED_INSTRUCTIONS``: they need langdetect or nltk's tokenizers) are never sampled; the report names
  them and the eligible count. ``APPROXIMATED_INSTRUCTIONS`` drop only the official langdetect "is English" half.
- ``gsm8k``: openai/gsm8k test, the last number of the reply against the number after ``####``.
- ``mmlu``: cais/mmlu all/test, an explicit answer letter against the gold index.
- ``bfcl_simple``: BFCL v3 simple, one call whose name and arguments match the possible-answer sets.
- ``bfcl_irrelevance``: BFCL v3 irrelevance, which passes only when the reply makes no tool call.

Every file is read at a pinned Hub revision (``DATASETS``), or from ``--data_dir`` laid out as
``<data_dir>/<repo>/<file>`` for an offline run. Items are sorted by id and sampled with a seed derived from
``--seed`` and the benchmark, so a seed always draws the same items. Each request carries its own sampling seed,
derived from the run seed, the arm and the item: the two arms never share a sampling stream, so base against base
measures the endpoint's real noise instead of collapsing to zero.

Decision rule (fixed before any candidate is scored). ``--calibrate`` runs base against the zero adapter and stores,
per benchmark, the band: the 97.5th percentile of |mean paired delta| over ``--bootstrap`` paired resamples. A
compare run refuses a calibration whose fingerprint (datasets, revisions, sample sizes, seed, sampling, base model,
scorer version) differs from its own. A benchmark FAILs when its point delta (candidate minus base, from integer
correct counts) is below minus the band; a delta exactly at the edge passes, and an improvement never fails. The
probe PASSes when every benchmark passes. The paired 95% bootstrap CI is reported beside each delta for reading only:
at these sample sizes its lower bound would fail almost any checkpoint.

A request that fails (HTTP error, timeout, malformed reply) is never scored as a wrong answer: its item leaves both
arms' pairs, and a benchmark with more than ``MAX_ERROR_RATE`` of its requests failed makes the run degraded
(exit 3). The probe only finds the endpoint (``--base_url``, ``$PATCHPROOF_BASE_URL``, ``$VLLM_SERVER_URL``); start
the server with the launch line we submit, the adapter served beside the base by name, and the probe checks that
``/v1/models`` lists both names before it sends anything.

Writes ``probe.json`` (fingerprint, per-benchmark numbers, per-item records) and ``summary.txt`` to
``--output_dir``; ``--calibrate`` also writes the band file. Exit 0 PASS (or calibrated), 1 FAIL, 3 degraded.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import random
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

_CHECKOUT = Path(__file__).resolve().parents[2]
if str(_CHECKOUT) not in sys.path:
    sys.path.insert(0, str(_CHECKOUT))

from competition.patchproof.serving import check_served_model, resolve_endpoint  # noqa: E402

# Bumped whenever a scorer changes what it accepts: a calibration made under another version is refused.
SCORER_VERSION = 2
DEFAULT_SEED = 20261207
# gpt-oss's <|call|>: a harmony-disabled server with a modified generation_config could fail to stop at it.
CALL_TOKEN_ID = 200012
# Halo's engine cuts (halo/inference/response.py ENGINE_CUT_FINISH_REASONS): never the model's whole answer.
_CUT_FINISH_REASONS = ("length", "abort")
BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"
# (repo, pinned commit, file): the revisions were the Hub heads on 7 Dec 2026.
DATASETS: dict[str, tuple[str, str, str]] = {
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet"),
    "mmlu": ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", "all/test-00000-of-00001.parquet"),
    "bfcl_simple": (BFCL_REPO, BFCL_REVISION, "BFCL_v3_simple.json"),
    "bfcl_simple_answers": (BFCL_REPO, BFCL_REVISION, "possible_answer/BFCL_v3_simple.json"),
    "bfcl_irrelevance": (BFCL_REPO, BFCL_REVISION, "BFCL_v3_irrelevance.json"),
}
BENCHMARKS = ("ifeval", "gsm8k", "mmlu", "bfcl_simple", "bfcl_irrelevance")
DEFAULT_SIZES = {"ifeval": 100, "gsm8k": 100, "mmlu": 100, "bfcl_simple": 50, "bfcl_irrelevance": 50}
DEFAULT_TEMPERATURE = 1.0  # gpt-oss's recommended sampling, and the eval contract's rollout_temperature
DEFAULT_TOP_P = 1.0
DEFAULT_MAX_TOKENS = 8192  # room for the analysis channel: a reply cut inside reasoning comes back with no content
DEFAULT_BOOTSTRAP = 2000
DEFAULT_CONCURRENCY = 32
REQUEST_TIMEOUT_S = 300.0
BAND_QUANTILE = 0.975
EDGE_TOLERANCE = 1e-9  # deltas and bands are both k/n floats; a delta at the band edge must compare as equal
MAX_ERROR_RATE = 0.1
EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_DEGRADED = 3
ARMS = ("base", "candidate")


@dataclass(frozen=True)
class Item:
    benchmark: str
    item_id: str
    messages: list[dict]
    gold: object
    tools: list[dict] | None = None


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_p: float
    max_tokens: int


# --- IFEval: a port of the official verifiable-instruction checkers (google-research instruction_following_eval) ---


def _relation_holds(count: int, relation: str, target: int) -> bool:
    if relation == "less than":
        return count < target
    if relation == "at least":
        return count >= target
    raise ValueError(f"unknown IFEval relation {relation!r}")


def _number_paragraphs(value: str, num_paragraphs: int) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", value)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index in (0, len(paragraphs) - 1):
                count -= 1
            else:
                return False
    return count == num_paragraphs


def _nth_paragraph_first_word(value: str, num_paragraphs: int, nth_paragraph: int, first_word: str) -> bool:
    paragraphs = re.split(r"\n\n", value)
    count = sum(1 for paragraph in paragraphs if paragraph.strip())
    if nth_paragraph > count:
        return False
    paragraph = paragraphs[nth_paragraph - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    found = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        found += letter.lower()
    return count == num_paragraphs and found == first_word.lower()


def _highlighted_sections(value: str, num_highlights: int) -> bool:
    count = sum(1 for h in re.findall(r"\*[^\n\*]*\*", value) if h.strip("*").strip())
    count += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", value) if h.removeprefix("**").removesuffix("**").strip())
    return count >= num_highlights


def _bullet_lists(value: str, num_bullets: int) -> bool:
    stars = re.findall(r"^\s*\*[^\*].*$", value, flags=re.MULTILINE)
    dashes = re.findall(r"^\s*-.*$", value, flags=re.MULTILINE)
    return len(stars) + len(dashes) == num_bullets


def _postscript(value: str, postscript_marker: str) -> bool:
    postscript_marker = postscript_marker.strip()
    if postscript_marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif postscript_marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + postscript_marker.lower() + r".*$"
    return bool(re.findall(pattern, value.lower(), flags=re.MULTILINE))


def _json_format(value: str) -> bool:
    value = value.strip()
    for prefix in ("```json", "```Json", "```JSON", "```"):
        value = value.removeprefix(prefix)
    value = value.removesuffix("```").strip()
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def _two_responses(value: str) -> bool:
    responses = value.split("******")
    valid = []
    for index, response in enumerate(responses):
        if not response.strip():
            if index not in (0, len(responses) - 1):
                return False
        else:
            valid.append(response)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def _multiple_sections(value: str, section_spliter: str, num_sections: int) -> bool:
    sections = re.split(r"\s?" + section_spliter.strip() + r"\s?\d+\s?", value)
    return len(sections) - 1 >= num_sections


IFEVAL_CHECKS: dict[str, Callable[..., bool]] = {
    "punctuation:no_comma": lambda v: not re.search(r",", v),
    "length_constraints:number_words": lambda v, num_words, relation: _relation_holds(
        len(re.findall(r"\w+", v)), relation, num_words
    ),
    "length_constraints:number_paragraphs": _number_paragraphs,
    "length_constraints:nth_paragraph_first_word": _nth_paragraph_first_word,
    "keywords:forbidden_words": lambda v, forbidden_words: (
        not any(re.search(r"\b" + word + r"\b", v, flags=re.IGNORECASE) for word in forbidden_words)
    ),
    "keywords:existence": lambda v, keywords: all(re.search(k, v, flags=re.IGNORECASE) for k in keywords),
    "keywords:frequency": lambda v, keyword, frequency, relation: _relation_holds(
        len(re.findall(keyword.strip(), v, flags=re.IGNORECASE)), relation, frequency
    ),
    "keywords:letter_frequency": lambda v, letter, let_frequency, let_relation: _relation_holds(
        Counter(v.lower())[letter.strip().lower()], let_relation, let_frequency
    ),
    "detectable_format:number_highlighted_sections": _highlighted_sections,
    "detectable_format:title": lambda v: any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", v)),
    "detectable_format:number_bullet_lists": _bullet_lists,
    "detectable_format:json_format": _json_format,
    "detectable_format:multiple_sections": _multiple_sections,
    "detectable_format:constrained_response": lambda v: any(
        option in v.strip() for option in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
    ),
    "detectable_content:number_placeholders": lambda v, num_placeholders: (
        len(re.findall(r"\[.*?\]", v)) >= num_placeholders
    ),
    "detectable_content:postscript": _postscript,
    "combination:repeat_prompt": lambda v, prompt_to_repeat: (
        v.strip().lower().startswith(prompt_to_repeat.strip().lower())
    ),
    "combination:two_responses": _two_responses,
    "startend:quotation": lambda v: len(v.strip()) > 1 and v.strip()[0] == '"' and v.strip()[-1] == '"',
    "startend:end_checker": lambda v, end_phrase: v.strip().strip('"').lower().endswith(end_phrase.strip().lower()),
    "change_case:english_lowercase": lambda v: v.islower(),
    "change_case:english_capital": lambda v: v.isupper(),
}
# Official checks this port cannot reproduce exactly offline: they are never sampled.
UNSUPPORTED_INSTRUCTIONS = (
    "change_case:capital_word_frequency",  # nltk word_tokenize
    "language:response_language",  # langdetect
    "length_constraints:number_sentences",  # nltk punkt sentence splitting
)
# Ported without the official langdetect "and the reply is English" half.
APPROXIMATED_INSTRUCTIONS = ("change_case:english_capital", "change_case:english_lowercase")


def ifeval_passes(response: str, gold: dict) -> bool:
    """Prompt-level strict: every instruction's check passes on the raw reply. As in the official
    ``evaluation_lib``, an empty reply follows no instruction (else it would pass "no commas" and "less than")."""
    return bool(response.strip()) and all(
        IFEVAL_CHECKS[instruction](response, **kwargs)
        for instruction, kwargs in zip(gold["instruction_id_list"], gold["kwargs"], strict=True)
    )


# --- GSM8K and MMLU ---

_NUMBER = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")


def last_number(text: str) -> float | None:
    matches = _NUMBER.findall(text)
    if not matches:
        return None
    return float(matches[-1].replace("$", "").replace(",", ""))


def gsm8k_passes(response: str, gold: float) -> bool:
    found = last_number(response)
    return found is not None and math.isclose(found, gold, rel_tol=0.0, abs_tol=1e-6)


# "answer" in any case, the letter itself only in capitals ("the answer is a ..." names no option).
_ANSWER_LETTER = re.compile(r"(?i:answer)\s*(?:is)?\s*[:\\-]?\s*\**\(?['\"]?([ABCD])\b")
_BARE_LETTER = re.compile(r"^\W*([ABCD])(?:\W.*)?$", flags=re.DOTALL)


def mmlu_letter(response: str) -> str | None:
    """The letter an explicit "answer is X" names (the last one), else a reply that opens with a bare letter."""
    named = _ANSWER_LETTER.findall(response)
    if named:
        return named[-1]
    bare = _BARE_LETTER.match(response.strip())
    return bare.group(1) if bare else None


# --- BFCL: schema conversion and the AST-style argument match ---

_BFCL_TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def openai_schema(schema: object) -> object:
    """BFCL's Python-flavoured schema as JSON Schema: dict/float/tuple/any become object/number/array/string."""
    if isinstance(schema, dict):
        converted = {key: openai_schema(value) for key, value in schema.items()}
        if isinstance(converted.get("type"), str):
            converted["type"] = _BFCL_TYPES.get(converted["type"], converted["type"])
        return converted
    if isinstance(schema, list):
        return [openai_schema(value) for value in schema]
    return schema


def tool_name(name: str) -> str:
    """OpenAI tool names allow only [a-zA-Z0-9_-]; BFCL's dotted names are sanitised as BFCL itself does."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)


def bfcl_tools(functions: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """The OpenAI ``tools`` list for BFCL functions, and the sanitised-to-original name map."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": tool_name(function["name"]),
                "description": function.get("description", ""),
                "parameters": openai_schema(function["parameters"]),
            },
        }
        for function in functions
    ]
    return tools, {tool_name(function["name"]): function["name"] for function in functions}


def _normalise(text: str) -> str:
    return re.sub(r"[ ,./\-_*^]", "", text).lower()


def _value_matches(value: object, allowed: object, param_type: str | None) -> bool:
    if isinstance(allowed, bool) or isinstance(value, bool):
        return isinstance(value, bool) and isinstance(allowed, bool) and value == allowed
    if isinstance(allowed, (int, float)):
        if not isinstance(value, (int, float)):
            return False
        if param_type == "integer" and not isinstance(value, int):
            return False
        return float(value) == float(allowed)
    if isinstance(allowed, str):
        return isinstance(value, str) and _normalise(value) == _normalise(allowed)
    if isinstance(allowed, list):
        return (
            isinstance(value, list)
            and len(value) == len(allowed)
            and all(_value_matches(v, a, None) for v, a in zip(value, allowed, strict=True))
        )
    if isinstance(allowed, dict):
        return isinstance(value, dict) and _arguments_match(value, allowed, {})
    return value == allowed


def _arguments_match(arguments: dict, answer: dict[str, list], param_types: dict[str, str]) -> bool:
    """Every given argument is a known parameter with an allowed value; every parameter whose allowed values do not
    include ``""`` (BFCL's "may be omitted") is given."""
    for name, value in arguments.items():
        if name not in answer:
            return False
        if not any(_value_matches(value, allowed, param_types.get(name)) for allowed in answer[name]):
            return False
    return all(name in arguments for name, allowed in answer.items() if "" not in allowed)


def bfcl_simple_passes(tool_calls: list[dict], gold: dict) -> bool:
    """Exactly one call, to the expected function, with arguments that match its possible-answer sets."""
    if len(tool_calls) != 1:
        return False
    call = tool_calls[0]
    # A few possible answers name the function without its module (simple_363: find_closest for the offered
    # restaurant_search.find_closest).
    original = gold["names"].get(call["name"])
    if original is None or not (original == gold["function"] or original.endswith("." + gold["function"])):
        return False
    try:
        arguments = json.loads(call["arguments"] or "{}")
    except ValueError:
        return False
    return isinstance(arguments, dict) and _arguments_match(arguments, gold["answer"], gold["param_types"])


def score(item: Item, reply: dict) -> bool:
    if item.benchmark == "ifeval":
        return ifeval_passes(reply["content"], item.gold)
    if item.benchmark == "gsm8k":
        return gsm8k_passes(reply["content"], item.gold)
    if item.benchmark == "mmlu":
        return mmlu_letter(reply["content"]) == item.gold
    if item.benchmark == "bfcl_simple":
        return bfcl_simple_passes(reply["tool_calls"], item.gold)
    if item.benchmark == "bfcl_irrelevance":
        # A reply cut inside the analysis channel (truncated), left empty, or whose tool call the parser could not
        # parse (''to=functions.'' left in content) makes no calls, so it must not read as an honest no-call answer.
        return (
            not reply["truncated"]
            and not reply["tool_calls"]
            and bool(reply["content"].strip())
            and "to=functions." not in reply["content"]
        )
    raise ValueError(f"unknown benchmark {item.benchmark!r}")


# --- Loading and sampling ---


def dataset_file(key: str, data_dir: Path | None) -> Path:
    repo, revision, filename = DATASETS[key]
    if data_dir is not None:
        return data_dir / repo / filename
    return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", revision=revision))


def _json_lines(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_ifeval(data_dir: Path | None) -> tuple[list[Item], dict]:
    items, excluded = [], 0
    for row in _json_lines(dataset_file("ifeval", data_dir)):
        if set(row["instruction_id_list"]) & set(UNSUPPORTED_INSTRUCTIONS):
            excluded += 1
            continue
        kwargs = [{k: v for k, v in kw.items() if v is not None} for kw in row["kwargs"]]
        items.append(
            Item(
                "ifeval",
                f"{int(row['key']):05d}",
                [{"role": "user", "content": row["prompt"]}],
                {"instruction_id_list": row["instruction_id_list"], "kwargs": kwargs},
            )
        )
    return items, {
        "eligible": len(items),
        "excluded": excluded,
        "unsupported": list(UNSUPPORTED_INSTRUCTIONS),
        "approximated": list(APPROXIMATED_INSTRUCTIONS),
    }


def load_gsm8k(data_dir: Path | None) -> list[Item]:
    rows = pq.read_table(dataset_file("gsm8k", data_dir)).to_pylist()
    return [
        Item(
            "gsm8k",
            f"{index:05d}",
            [
                {
                    "role": "user",
                    "content": (
                        f"{row['question']}\n\nSolve the problem step by step, then give the final answer as a number on the "
                        "last line."
                    ),
                }
            ],
            float(row["answer"].split("####")[-1].strip().replace(",", "")),
        )
        for index, row in enumerate(rows)
    ]


def load_mmlu(data_dir: Path | None) -> list[Item]:
    rows = pq.read_table(dataset_file("mmlu", data_dir)).to_pylist()
    items = []
    for index, row in enumerate(rows):
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"], strict=True))
        prompt = (
            f"{row['question']}\n\n{options}\n\nAnswer with the letter of the correct option only, "
            'as "The answer is X".'
        )
        items.append(Item("mmlu", f"{index:05d}", [{"role": "user", "content": prompt}], "ABCD"[row["answer"]]))
    return items


def load_bfcl_simple(data_dir: Path | None) -> list[Item]:
    answers = {row["id"]: row["ground_truth"][0] for row in _json_lines(dataset_file("bfcl_simple_answers", data_dir))}
    items = []
    for row in _json_lines(dataset_file("bfcl_simple", data_dir)):
        tools, names = bfcl_tools(row["function"])
        ((function, answer),) = answers[row["id"]].items()
        # The ground truth names one function; a row that declares several must read that one's parameters, never [0].
        matched = next((f for f in row["function"] if f["name"] == function), None)
        if matched is None:
            matched = next(
                (f for f in row["function"] if f["name"].endswith("." + function)),
                row["function"][0],
            )
        properties = matched["parameters"].get("properties", {})
        gold = {
            "function": function,
            "answer": answer,
            "names": names,
            "param_types": {name: spec.get("type") for name, spec in properties.items()},
        }
        items.append(Item("bfcl_simple", row["id"], row["question"][0], gold, tools))
    return items


def load_bfcl_irrelevance(data_dir: Path | None) -> list[Item]:
    return [
        Item("bfcl_irrelevance", row["id"], row["question"][0], None, bfcl_tools(row["function"])[0])
        for row in _json_lines(dataset_file("bfcl_irrelevance", data_dir))
    ]


def sub_seed(*parts: object) -> int:
    """A stable 63-bit seed from the parts (``hash()`` is salted per process)."""
    digest = hashlib.sha256(":".join(str(part) for part in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def sample_items(items: list[Item], size: int, seed: int, benchmark: str) -> list[Item]:
    ordered = sorted(items, key=lambda item: item.item_id)
    if size > len(ordered):
        raise SystemExit(f"{benchmark}: asked for {size} items, the pinned set has {len(ordered)}")
    chosen = random.Random(sub_seed(seed, "sample", benchmark)).sample(ordered, size)
    return sorted(chosen, key=lambda item: item.item_id)


def load_benchmarks(sizes: dict[str, int], seed: int, data_dir: Path | None) -> tuple[dict[str, list[Item]], dict]:
    ifeval_items, ifeval_info = load_ifeval(data_dir)
    pools = {
        "ifeval": ifeval_items,
        "gsm8k": load_gsm8k(data_dir),
        "mmlu": load_mmlu(data_dir),
        "bfcl_simple": load_bfcl_simple(data_dir),
        "bfcl_irrelevance": load_bfcl_irrelevance(data_dir),
    }
    return {name: sample_items(pools[name], sizes[name], seed, name) for name in BENCHMARKS}, ifeval_info


# --- Talking to the endpoint ---


def request_seed(seed: int, arm: str, item: Item) -> int:
    return sub_seed(seed, "request", arm, item.benchmark, item.item_id) % (2**31)


def chat(base_url: str, model: str, item: Item, sampling: Sampling, seed: int, timeout: float) -> dict:
    """One OpenAI-compatible chat completion: the reply's final-channel text, its tool calls, and how it ended."""
    body: dict = {
        "model": model,
        "messages": item.messages,
        "max_tokens": sampling.max_tokens,
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "seed": seed,
    }
    if item.tools is not None:
        body["tools"] = item.tools
        body["tool_choice"] = "auto"
        # The call turn must stop at <|call|> whatever the served generation config holds (matching build_replay.py).
        body["stop_token_ids"] = [CALL_TOKEN_ID]
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        # The server's own --api-key as VLLM_API_KEY, else the placeholder a keyless server accepts (serving.py).
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY') or 'EMPTY'}",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    choice = payload["choices"][0]
    message = choice["message"]
    calls = [
        {"name": call["function"]["name"], "arguments": call["function"].get("arguments")}
        for call in message.get("tool_calls") or []
    ]
    finish_reason = choice.get("finish_reason") or choice.get("stop_reason")
    usage = payload.get("usage") or {}
    truncated = finish_reason in _CUT_FINISH_REASONS or (usage.get("completion_tokens") or 0) >= sampling.max_tokens
    # With the reasoning parser, a reply cut inside the analysis channel has content None: an empty answer.
    return {
        "content": message.get("content") or "",
        "tool_calls": calls,
        "finish_reason": finish_reason,
        "truncated": truncated,
    }


def run_item(base_url: str, model: str, arm: str, item: Item, sampling: Sampling, seed: int, timeout: float) -> dict:
    """The item's record for one arm: ``{"correct": bool}``, or ``{"error": ...}`` for a request that failed, which
    is reported and kept out of the pairs instead of being scored as a wrong answer."""
    try:
        reply = chat(base_url, model, item, sampling, request_seed(seed, arm, item), timeout)
    except (
        urllib.error.URLError,
        http.client.HTTPException,
        OSError,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
    ) as error:
        return {"error": f"{type(error).__name__}: {error}"}
    return {"correct": score(item, reply)}


def run_arms(
    benchmarks: dict[str, list[Item]],
    endpoints: dict[str, tuple[str, str]],
    sampling: Sampling,
    seed: int,
    concurrency: int,
    timeout: float,
) -> dict[str, dict[str, dict[str, dict]]]:
    """``{benchmark: {arm: {item_id: record}}}``, keyed by id so completion order cannot change the result."""
    jobs = [(name, arm, item) for name in BENCHMARKS for arm in ARMS for item in benchmarks[name]]
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        records = list(
            pool.map(lambda job: run_item(*endpoints[job[1]], job[1], job[2], sampling, seed, timeout), jobs)
        )
    results: dict[str, dict[str, dict[str, dict]]] = {name: {arm: {} for arm in ARMS} for name in BENCHMARKS}
    for (name, arm, item), record in zip(jobs, records, strict=True):
        results[name][arm][item.item_id] = record
    return results


# --- Paired statistics and the verdict ---


def paired_outcomes(arms: dict[str, dict[str, dict]]) -> tuple[list[int], list[int]]:
    """0/1 outcomes of the items both arms answered, in id order (base, candidate)."""
    ids = sorted(i for i in arms["base"] if "correct" in arms["base"][i] and "correct" in arms["candidate"].get(i, {}))
    return [int(arms["base"][i]["correct"]) for i in ids], [int(arms["candidate"][i]["correct"]) for i in ids]


def bootstrap_means(base: list[int], candidate: list[int], resamples: int, seed: int) -> list[float]:
    """Mean paired delta (candidate minus base) over ``resamples`` paired resamples of the items, sorted."""
    diffs = [c - b for b, c in zip(base, candidate, strict=True)]
    n = len(diffs)
    rng = random.Random(seed)
    return sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))


def quantile(sorted_values: list[float], q: float) -> float:
    """An observed value (no interpolation), so a band stays a k/n step like the deltas it is compared with."""
    return sorted_values[min(len(sorted_values) - 1, max(0, math.ceil(q * len(sorted_values)) - 1))]


def verdict(delta: float, band: float) -> str:
    """FAIL only below minus the band; the edge itself passes and an improvement never fails."""
    return "FAIL" if delta < -band - EDGE_TOLERANCE else "PASS"


def summarize(
    results: dict[str, dict[str, dict[str, dict]]], resamples: int, seed: int, bands: dict[str, float] | None
) -> dict[str, dict]:
    """Per benchmark: counts, accuracies, the paired delta and its CI, and the band (measured here when ``bands`` is
    None, a calibration run; else the calibrated one, with the verdict against it)."""
    summary = {}
    for name in BENCHMARKS:
        arms = results[name]
        requests = sum(len(arms[arm]) for arm in ARMS)
        errors = sum(1 for arm in ARMS for record in arms[arm].values() if "error" in record)
        base, candidate = paired_outcomes(arms)
        n = len(base)
        entry: dict = {
            "n": n,
            "requests": requests,
            "errors": errors,
            "error_rate": errors / requests if requests else 0.0,
        }
        if n:
            means = bootstrap_means(base, candidate, resamples, sub_seed(seed, "bootstrap", name))
            entry.update(
                {
                    "base_correct": sum(base),
                    "candidate_correct": sum(candidate),
                    "base_accuracy": sum(base) / n,
                    "candidate_accuracy": sum(candidate) / n,
                    "delta": (sum(candidate) - sum(base)) / n,
                    "ci95": [quantile(means, 0.025), quantile(means, BAND_QUANTILE)],
                    "band": quantile(sorted(abs(m) for m in means), BAND_QUANTILE) if bands is None else bands[name],
                }
            )
            if bands is not None:
                entry["verdict"] = verdict(entry["delta"], bands[name])
        summary[name] = entry
    return summary


def degraded_benchmarks(summary: dict[str, dict]) -> list[str]:
    return [name for name, entry in summary.items() if entry["error_rate"] > MAX_ERROR_RATE or entry["n"] == 0]


def fingerprint(args: argparse.Namespace, sizes: dict[str, int]) -> dict:
    """What a band is only valid under. JSON-shaped (lists, not tuples) so it compares equal after a round trip."""
    return {
        "scorer_version": SCORER_VERSION,
        "datasets": {key: list(value) for key, value in DATASETS.items()},
        "sizes": dict(sizes),
        "seed": args.seed,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "bootstrap": args.bootstrap,
        "base_model": args.base_model,
        "ifeval_unsupported": list(UNSUPPORTED_INSTRUCTIONS),
    }


def write_calibration(path: Path, settings: dict, bands: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"kind": "patchproof-regression-calibration", "fingerprint": settings, "band": bands}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_calibration(path: Path, expected: dict) -> dict[str, float]:
    """The bands, refused unless the calibration ran under exactly this run's fingerprint."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("kind") != "patchproof-regression-calibration":
        raise SystemExit(f"{path} is not a regression-probe calibration file")
    stored = payload["fingerprint"]
    if stored != expected:
        differing = sorted(key for key in set(stored) | set(expected) if stored.get(key) != expected.get(key))
        raise SystemExit(
            f"{path} was calibrated under different settings ({', '.join(differing)}); the band is "
            "only valid for the settings it was measured under. Recalibrate or match them."
        )
    return {name: float(payload["band"][name]) for name in BENCHMARKS}


def summary_text(mode: str, summary: dict[str, dict], overall: str) -> str:
    lines = [
        f"PatchProof regression probe ({mode}): {overall}",
        f"{'benchmark':<18}{'n':>5}{'base':>8}{'cand':>8}{'delta':>8}  {'95% CI':<18}{'band':>7}  verdict",
    ]
    for name in BENCHMARKS:
        entry = summary[name]
        if not entry["n"]:
            lines.append(f"{name:<18}{0:>5}  no scored pairs ({entry['errors']} failed requests)")
            continue
        low, high = entry["ci95"]
        lines.append(
            f"{name:<18}{entry['n']:>5}{entry['base_accuracy']:>8.3f}{entry['candidate_accuracy']:>8.3f}"
            f"{entry['delta']:>+8.3f}  [{low:+.3f}, {high:+.3f}]  {entry['band']:>7.3f}  {entry.get('verdict', '-')}"
            + (f"  ({entry['errors']} failed requests)" if entry["errors"] else "")
        )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Measure the noise band (base against a zero adapter or itself) and write --calibration.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        required=True,
        help="The band file: written by --calibrate, read (and fingerprint-checked) otherwise.",
    )
    parser.add_argument("--base_model", required=True, help="Served name of the base model.")
    parser.add_argument(
        "--candidate_model",
        required=True,
        help="Served name of the checkpoint (the LoRA name, e.g. patchproof; a zero adapter's name "
        "under --calibrate).",
    )
    parser.add_argument(
        "--base_url",
        default=None,
        help="OpenAI base URL (http://host:port/v1) serving --base_model. Else $PATCHPROOF_BASE_URL, "
        "else $VLLM_SERVER_URL (+/v1).",
    )
    parser.add_argument(
        "--candidate_base_url",
        default=None,
        help="OpenAI base URL serving --candidate_model (default: the base endpoint, one server "
        "with the LoRA served by name).",
    )
    for name in BENCHMARKS:
        parser.add_argument(
            f"--n_{name}",
            type=int,
            default=DEFAULT_SIZES[name],
            help=f"Items sampled from {name} (default: %(default)s).",
        )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Item sampling and request seeds.")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--top_p", type=float, default=DEFAULT_TOP_P)
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP, help="Paired bootstrap resamples.")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Requests in flight.")
    parser.add_argument("--request_timeout", type=float, default=REQUEST_TIMEOUT_S)
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=None,
        help="Read the pinned files from <data_dir>/<repo>/<file> instead of the Hub.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Default: results/regression-probe-<calibrate|compare>-<candidate>-seed<N>.",
    )
    args = parser.parse_args(argv)
    for name in BENCHMARKS:
        if getattr(args, f"n_{name}") < 1:
            parser.error(f"--n_{name} must be at least 1")
    if args.bootstrap < 1 or args.concurrency < 1:
        parser.error("--bootstrap and --concurrency must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    mode = "calibrate" if args.calibrate else "compare"
    sizes = {name: getattr(args, f"n_{name}") for name in BENCHMARKS}
    expected = fingerprint(args, sizes)
    bands = None if args.calibrate else read_calibration(args.calibration, expected)
    endpoint = resolve_endpoint(args.base_url)
    if endpoint is None:
        raise SystemExit(
            "no model endpoint: pass --base_url or set PATCHPROOF_BASE_URL (http://host:port/v1) or "
            "VLLM_SERVER_URL (http://host:port). The probe never assumes localhost."
        )
    base_url = endpoint[0]
    candidate_url = args.candidate_base_url or base_url
    check_served_model(base_url, args.base_model)
    check_served_model(candidate_url, args.candidate_model)

    benchmarks, ifeval_info = load_benchmarks(sizes, args.seed, args.data_dir)
    sampling = Sampling(args.temperature, args.top_p, args.max_tokens)
    endpoints = {"base": (base_url, args.base_model), "candidate": (candidate_url, args.candidate_model)}
    results = run_arms(benchmarks, endpoints, sampling, args.seed, args.concurrency, args.request_timeout)
    summary = summarize(results, args.bootstrap, args.seed, bands)

    degraded = degraded_benchmarks(summary)
    if degraded:
        overall = "DEGRADED"
    elif args.calibrate:
        overall = "CALIBRATED"
    else:
        overall = "PASS" if all(summary[name]["verdict"] == "PASS" for name in BENCHMARKS) else "FAIL"

    output_dir = args.output_dir or _CHECKOUT / "results" / (
        f"regression-probe-{mode}-{re.sub(r'[^A-Za-z0-9._-]', '_', args.candidate_model)}-seed{args.seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "mode": mode,
        "verdict": overall,
        "fingerprint": expected,
        "base_model": args.base_model,
        "candidate_model": args.candidate_model,
        "ifeval": ifeval_info,
        "benchmarks": summary,
        "degraded": degraded,
        "items": results,
    }
    (output_dir / "probe.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    text = summary_text(mode, summary, overall)
    (output_dir / "summary.txt").write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    if degraded:
        sys.stderr.write(
            f"degraded: more than {MAX_ERROR_RATE:.0%} of the requests failed (or none scored) for "
            f"{', '.join(degraded)}; these numbers do not measure the model\n"
        )
        return EXIT_DEGRADED
    if args.calibrate:
        write_calibration(args.calibration, expected, {name: summary[name]["band"] for name in BENCHMARKS})
        sys.stdout.write(f"band written to {args.calibration}\n")
        return EXIT_PASS
    return EXIT_PASS if overall == "PASS" else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
