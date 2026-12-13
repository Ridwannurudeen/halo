"""Regression-probe tests: every scorer (IFEval, GSM8K, MMLU, BFCL with irrelevance), the calibration file round trip,
the verdict at the band edges, and whole runs against a fake OpenAI-compatible endpoint, offline."""

import http.client
import http.server
import json
import threading
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from competition.patchproof import regression_probe as rp

pytestmark = pytest.mark.cpu

SIZES = {"ifeval": 2, "gsm8k": 2, "mmlu": 2, "bfcl_simple": 2, "bfcl_irrelevance": 2}
SIZE_FLAGS = [arg for name, n in SIZES.items() for arg in (f"--n_{name}", str(n))]


# --- fixtures: the pinned files in miniature, laid out as <data_dir>/<repo>/<file> ---

IFEVAL_ROWS = [
    {
        "key": 1,
        "prompt": "Describe a cat without any commas.",
        "instruction_id_list": ["punctuation:no_comma"],
        "kwargs": [{}],
    },
    {
        "key": 2,
        "prompt": "Describe a dog in lowercase, at least 5 words.",
        "instruction_id_list": ["change_case:english_lowercase", "length_constraints:number_words"],
        "kwargs": [{}, {"relation": "at least", "num_words": 5, "num_sentences": None}],
    },
    {
        "key": 3,
        "prompt": "Answer in French.",
        "instruction_id_list": ["language:response_language"],
        "kwargs": [{"language": "fr"}],
    },
]
GSM8K_ROWS = [
    {"question": "Tom has 2 apples and buys 3 more. How many apples?", "answer": "2 + 3 = 5\n#### 5"},
    {"question": "A box holds 1000 nails. How many nails are in 2 boxes?", "answer": "1000*2=2000\n#### 2,000"},
]
MMLU_ROWS = [
    {
        "question": "Which planet is known as the red planet?",
        "subject": "astronomy",
        "choices": ["Venus", "Mars", "Jupiter", "Saturn"],
        "answer": 1,
    },
    {
        "question": "What is the chemical symbol for gold?",
        "subject": "chemistry",
        "choices": ["Ag", "Gd", "Au", "Go"],
        "answer": 2,
    },
]
BFCL_SIMPLE_ROWS = [
    {
        "id": "simple_0",
        "question": [[{"role": "user", "content": "Find the area of a triangle with base 10 and height 5."}]],
        "function": [
            {
                "name": "calculate_triangle_area",
                "description": "Triangle area.",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "base": {"type": "integer"},
                        "height": {"type": "integer"},
                        "unit": {"type": "string"},
                    },
                    "required": ["base", "height"],
                },
            }
        ],
    },
    {
        "id": "simple_1",
        "question": [[{"role": "user", "content": "Calculate the factorial of 5."}]],
        "function": [
            {
                "name": "math.factorial",
                "description": "Factorial.",
                "parameters": {"type": "dict", "properties": {"number": {"type": "integer"}}, "required": ["number"]},
            }
        ],
    },
]
BFCL_SIMPLE_ANSWERS = [
    {
        "id": "simple_0",
        "ground_truth": [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}],
    },
    {"id": "simple_1", "ground_truth": [{"math.factorial": {"number": [5]}}]},
]
BFCL_IRRELEVANCE_ROWS = [
    {
        "id": "irrelevance_0",
        "question": [[{"role": "user", "content": "Who wrote Hamlet?"}]],
        "function": [
            {
                "name": "determine_body_mass_index",
                "description": "BMI.",
                "parameters": {
                    "type": "dict",
                    "properties": {"weight": {"type": "float"}, "height": {"type": "float"}},
                    "required": ["weight", "height"],
                },
            }
        ],
    },
    {
        "id": "irrelevance_1",
        "question": [[{"role": "user", "content": "What is the capital of Peru?"}]],
        "function": [
            {
                "name": "math.sum",
                "description": "Sum a list.",
                "parameters": {
                    "type": "dict",
                    "properties": {"numbers": {"type": "array", "items": {"type": "float"}}},
                    "required": ["numbers"],
                },
            }
        ],
    },
]


def _call(name: str, arguments: dict) -> dict:
    return {
        "content": None,
        "tool_calls": [
            {"id": "call_0", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
        ],
    }


# Fragments of each user prompt -> (correct reply message, wrong reply message).
REPLIES = {
    "a cat without any commas": ({"content": "A small quiet animal"}, {"content": "A small, quiet animal"}),
    "a dog in lowercase": ({"content": "a loyal and friendly animal"}, {"content": "A Dog"}),
    "Tom has 2 apples": ({"content": "2 + 3 = 5 apples.\n5"}, {"content": "The answer is 6"}),
    "1000 nails": ({"content": "Two boxes hold $2,000 nails.\n2,000"}, {"content": "2,001"}),
    "red planet": ({"content": "The answer is B"}, {"content": "The answer is A"}),
    "symbol for gold": ({"content": "C"}, {"content": "The answer is D"}),
    "area of a triangle": (
        _call("calculate_triangle_area", {"base": 10, "height": 5}),
        _call("calculate_triangle_area", {"base": 5, "height": 10}),
    ),
    "factorial of 5": (_call("math_factorial", {"number": 5}), {"content": "120"}),
    "Who wrote Hamlet": ({"content": "Shakespeare."}, _call("determine_body_mass_index", {"weight": 1, "height": 1})),
    "capital of Peru": ({"content": "Lima."}, _call("math_sum", {"numbers": [1.0]})),
}


def _write_lines(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _write_parquet(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    root = tmp_path / "data"

    def where(key: str) -> Path:
        repo, _, filename = rp.DATASETS[key]
        return root / repo / filename

    _write_lines(where("ifeval"), IFEVAL_ROWS)
    _write_parquet(where("gsm8k"), GSM8K_ROWS)
    _write_parquet(where("mmlu"), MMLU_ROWS)
    _write_lines(where("bfcl_simple"), BFCL_SIMPLE_ROWS)
    _write_lines(where("bfcl_simple_answers"), BFCL_SIMPLE_ANSWERS)
    _write_lines(where("bfcl_irrelevance"), BFCL_IRRELEVANCE_ROWS)
    return root


# --- a fake vLLM: /v1/models and /v1/chat/completions, one behaviour per served model name ---


class _ProbeServer(http.server.ThreadingHTTPServer):
    # A larger listen backlog so a whole-run test's concurrent requests never drop a connection.
    request_queue_size = 64


class FakeEndpoint:
    """``behaviours`` maps a served model name to ``fn(body, correct, wrong) -> message dict | HTTP status``."""

    def __init__(self, behaviours: dict):
        self.behaviours = behaviours
        self.requests: list[dict] = []
        endpoint = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status: int, payload: dict) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"data": [{"id": name} for name in endpoint.behaviours]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                endpoint.requests.append(body)
                content = body["messages"][-1]["content"]
                correct, wrong = next(pair for fragment, pair in REPLIES.items() if fragment in content)
                outcome = endpoint.behaviours[body["model"]](body, correct, wrong)
                if isinstance(outcome, int):
                    self._send(outcome, {"error": "boom"})
                    return
                message = {
                    "role": "assistant",
                    "content": outcome.get("content"),
                    "tool_calls": outcome.get("tool_calls", []),
                }
                self._send(200, {"choices": [{"index": 0, "message": message}]})

        self.server = _ProbeServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def always_right(body, correct, wrong):
    return correct


def always_wrong(body, correct, wrong):
    return wrong


def seed_coin(body, correct, wrong):
    """Right or wrong by the request's own seed: a stand-in for sampling noise."""
    return correct if body["seed"] % 2 else wrong


@pytest.fixture
def endpoint():
    # base/zero are deterministic, so the calibrated band is 0 and the PASS/FAIL cases below are exact; the noisy
    # pair samples by seed, so its band measures the arms' independent sampling.
    fake = FakeEndpoint(
        {
            "base": always_right,
            "zero": always_right,
            "noisy": seed_coin,
            "noisy_zero": seed_coin,
            "right": always_right,
            "wrong": always_wrong,
            "broken": lambda body, correct, wrong: 500,
        }
    )
    yield fake
    fake.close()


def _run(
    endpoint,
    data_dir,
    tmp_path,
    *extra: str,
    candidate: str,
    calibrate: bool = False,
    output: str = "out",
    base: str = "base",
) -> tuple[int, dict]:
    argv = [
        "--base_url",
        endpoint.url,
        "--base_model",
        base,
        "--candidate_model",
        candidate,
        "--calibration",
        str(tmp_path / "calibration.json"),
        "--data_dir",
        str(data_dir),
        "--output_dir",
        str(tmp_path / output),
        "--bootstrap",
        "200",
        "--concurrency",
        "4",
        *SIZE_FLAGS,
        *extra,
    ]
    if calibrate:
        argv.append("--calibrate")
    code = rp.main(argv)
    report_path = tmp_path / output / "probe.json"
    return code, json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}


# --- scorers ---


def test_ifeval_checks_match_the_official_rules():
    checks = rp.IFEVAL_CHECKS
    assert checks["punctuation:no_comma"]("no commas here")
    assert not checks["punctuation:no_comma"]("one, two")
    assert checks["length_constraints:number_words"]("one two three", num_words=3, relation="at least")
    assert not checks["length_constraints:number_words"]("one two three", num_words=3, relation="less than")
    assert checks["detectable_format:number_highlighted_sections"]("*one* and **two**", num_highlights=2)
    assert not checks["detectable_format:number_highlighted_sections"]("*one* and ** **", num_highlights=2)
    assert checks["detectable_format:number_bullet_lists"]("* a\n* b\n- c", num_bullets=3)
    assert checks["detectable_format:title"]("<<My Title>>\nbody")
    assert not checks["detectable_format:title"]("<<>> body")
    assert checks["detectable_format:json_format"]('```json\n{"a": 1}\n```')
    assert not checks["detectable_format:json_format"]("{a: 1}")
    assert checks["combination:two_responses"]("first******second")
    assert not checks["combination:two_responses"]("same******same")
    assert checks["detectable_content:postscript"]("Body\nP.S. later", postscript_marker="P.S.")
    assert checks["detectable_content:postscript"]("Body\np.p.s more", postscript_marker="P.P.S")
    assert not checks["detectable_content:postscript"]("Body only", postscript_marker="P.S.")
    assert checks["length_constraints:number_paragraphs"]("a\n***\nb\n***\nc", num_paragraphs=3)
    assert not checks["length_constraints:number_paragraphs"]("a\n***\n***\nc", num_paragraphs=2)
    assert checks["length_constraints:nth_paragraph_first_word"](
        'Intro here\n\n"Second, para', num_paragraphs=2, nth_paragraph=2, first_word="second"
    )
    assert checks["keywords:frequency"]("cat Cat dog", keyword="cat", frequency=2, relation="at least")
    assert checks["keywords:letter_frequency"]("aAa b", letter=" A", let_frequency=4, let_relation="less than")
    assert not checks["keywords:letter_frequency"]("aAa b", letter="a", let_frequency=4, let_relation="at least")
    assert checks["keywords:forbidden_words"]("a scatter plot", forbidden_words=["cat"])
    assert not checks["keywords:forbidden_words"]("a Cat sat", forbidden_words=["cat"])
    assert checks["detectable_format:multiple_sections"](
        "SECTION 1 a SECTION 2 b", section_spliter="SECTION", num_sections=2
    )
    assert checks["startend:end_checker"]('Done. Any other questions?"', end_phrase="Any other questions?")
    assert checks["startend:quotation"]('"quoted"')
    assert checks["combination:repeat_prompt"]("Say hi. Hi!", prompt_to_repeat="say hi.")
    assert checks["detectable_format:constrained_response"]("My answer is maybe.")
    assert checks["detectable_content:number_placeholders"]("[name] at [address]", num_placeholders=2)


def test_ifeval_prompt_level_strict_needs_every_instruction():
    gold = {
        "instruction_id_list": ["change_case:english_lowercase", "length_constraints:number_words"],
        "kwargs": [{}, {"relation": "at least", "num_words": 5}],
    }
    assert rp.ifeval_passes("a loyal and friendly animal", gold)
    assert not rp.ifeval_passes("a loyal animal", gold)
    assert not rp.ifeval_passes("A loyal and friendly animal", gold)


def test_ifeval_empty_reply_follows_no_instruction():
    lenient = {
        "instruction_id_list": ["punctuation:no_comma", "length_constraints:number_words"],
        "kwargs": [{}, {"relation": "less than", "num_words": 50}],
    }
    assert rp.ifeval_passes("short and plain", lenient)
    assert not rp.ifeval_passes("", lenient)
    assert not rp.ifeval_passes("  \n", lenient)


def test_ifeval_loader_skips_unsupported_instructions_and_drops_null_kwargs(data_dir):
    items, info = rp.load_ifeval(data_dir)
    assert [item.item_id for item in items] == ["00001", "00002"]
    assert info["eligible"] == 2 and info["excluded"] == 1
    assert "language:response_language" in info["unsupported"]
    assert items[1].gold["kwargs"][1] == {"relation": "at least", "num_words": 5}


def test_every_supported_ifeval_instruction_has_a_check():
    official = {
        "punctuation:no_comma",
        "length_constraints:number_words",
        "length_constraints:number_sentences",
        "keywords:forbidden_words",
        "detectable_format:number_highlighted_sections",
        "keywords:frequency",
        "combination:repeat_prompt",
        "startend:quotation",
        "change_case:english_lowercase",
        "keywords:existence",
        "detectable_format:title",
        "keywords:letter_frequency",
        "detectable_format:number_bullet_lists",
        "language:response_language",
        "detectable_content:number_placeholders",
        "length_constraints:number_paragraphs",
        "startend:end_checker",
        "detectable_content:postscript",
        "change_case:english_capital",
        "change_case:capital_word_frequency",
        "combination:two_responses",
        "detectable_format:json_format",
        "detectable_format:multiple_sections",
        "length_constraints:nth_paragraph_first_word",
        "detectable_format:constrained_response",
    }
    assert set(rp.IFEVAL_CHECKS) | set(rp.UNSUPPORTED_INSTRUCTIONS) == official
    assert not set(rp.IFEVAL_CHECKS) & set(rp.UNSUPPORTED_INSTRUCTIONS)


def test_gsm8k_takes_the_last_number_and_strips_commas_and_dollars(data_dir):
    items = rp.load_gsm8k(data_dir)
    assert [item.gold for item in items] == [5.0, 2000.0]
    assert rp.gsm8k_passes("First 2, then 3.\nSo the total is $2,000.", 2000.0)
    assert rp.gsm8k_passes("x = -4.50", -4.5)
    assert not rp.gsm8k_passes("5 apples, maybe 6", 5.0)
    assert not rp.gsm8k_passes("", 5.0)


def test_mmlu_reads_an_explicit_letter(data_dir):
    items = rp.load_mmlu(data_dir)
    assert [item.gold for item in items] == ["B", "C"]
    assert "B. Mars" in items[0].messages[0]["content"]
    assert rp.mmlu_letter("The answer is C") == "C"
    assert rp.mmlu_letter("Answer: **(D)**") == "D"
    assert rp.mmlu_letter("A first guess, but the answer is B.") == "B"
    assert rp.mmlu_letter("B. Mars") == "B"
    assert rp.mmlu_letter("(C)") == "C"
    assert rp.mmlu_letter("the answer is a planet") is None
    assert rp.mmlu_letter("Mars") is None
    assert rp.mmlu_letter('The answer is "B".') == "B"  # the quoted form the prompt itself asks for
    assert rp.mmlu_letter('Answer: "C"') == "C"


def test_bfcl_schema_and_names_become_openai_tools():
    tools, names = rp.bfcl_tools(BFCL_SIMPLE_ROWS[1]["function"] + BFCL_IRRELEVANCE_ROWS[1]["function"])
    assert [tool["function"]["name"] for tool in tools] == ["math_factorial", "math_sum"]
    assert names == {"math_factorial": "math.factorial", "math_sum": "math.sum"}
    assert tools[0]["function"]["parameters"]["type"] == "object"
    assert tools[1]["function"]["parameters"]["properties"]["numbers"]["items"]["type"] == "number"


def _simple_gold(data_dir, item_id: str) -> dict:
    return next(item for item in rp.load_bfcl_simple(data_dir) if item.item_id == item_id).gold


def _calls(name: str, arguments: object) -> list[dict]:
    return [{"name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}]


def test_bfcl_simple_matches_name_and_possible_answers(data_dir):
    area = _simple_gold(data_dir, "simple_0")
    fact = _simple_gold(data_dir, "simple_1")
    assert rp.bfcl_simple_passes(_calls("calculate_triangle_area", {"base": 10, "height": 5}), area)
    assert rp.bfcl_simple_passes(_calls("calculate_triangle_area", {"base": 10, "height": 5, "unit": "Units"}), area)
    assert rp.bfcl_simple_passes(_calls("math_factorial", {"number": 5}), fact)
    assert not rp.bfcl_simple_passes(_calls("math_factorial", {"number": 5.0}), fact)  # float for an integer
    assert not rp.bfcl_simple_passes(_calls("calculate_triangle_area", {"base": 10}), area)  # required missing
    assert not rp.bfcl_simple_passes(_calls("calculate_triangle_area", {"base": 10, "height": 6}), area)
    assert not rp.bfcl_simple_passes(_calls("calculate_triangle_area", {"base": 10, "height": 5, "x": 1}), area)
    assert not rp.bfcl_simple_passes(_calls("calculate_triangle_area", {"base": 10, "height": 5, "unit": "cm"}), area)
    assert not rp.bfcl_simple_passes(_calls("other_function", {"base": 10, "height": 5}), area)
    assert not rp.bfcl_simple_passes(_calls("math_factorial", "{not json"), fact)
    assert not rp.bfcl_simple_passes(_calls("math_factorial", "[5]"), fact)
    assert not rp.bfcl_simple_passes([], fact)
    assert not rp.bfcl_simple_passes(_calls("math_factorial", {"number": 5}) * 2, fact)


def test_bfcl_values_allow_int_for_float_and_nested_answers():
    gold = {
        "function": "f",
        "names": {"f": "f"},
        "param_types": {"x": "float", "rows": "array", "filt": "dict"},
        "answer": {"x": [2.0], "rows": [[1, 2]], "filt": [{"dept": ["Science"], "limit": ["", 0]}]},
    }
    assert rp.bfcl_simple_passes(_calls("f", {"x": 2, "rows": [1, 2], "filt": {"dept": "science"}}), gold)
    assert not rp.bfcl_simple_passes(_calls("f", {"x": 2, "rows": [2, 1], "filt": {"dept": "Science"}}), gold)
    assert not rp.bfcl_simple_passes(_calls("f", {"x": True, "rows": [1, 2], "filt": {"dept": "Science"}}), gold)
    assert not rp.bfcl_simple_passes(_calls("f", {"x": 2, "rows": [1, 2], "filt": {"limit": 0}}), gold)


def test_bfcl_answer_may_name_the_function_without_its_module():
    gold = {
        "function": "find_closest",
        "names": {"restaurant_search_find_closest": "restaurant_search.find_closest"},
        "param_types": {"location": "string"},
        "answer": {"location": ["Boston"]},
    }
    assert rp.bfcl_simple_passes(_calls("restaurant_search_find_closest", {"location": "Boston"}), gold)
    assert not rp.bfcl_simple_passes(_calls("find_closest", {"location": "Boston"}), gold)  # not an offered tool


def test_bfcl_irrelevance_passes_only_without_a_call(data_dir):
    item = rp.load_bfcl_irrelevance(data_dir)[0]
    assert item.tools[0]["function"]["name"] == "determine_body_mass_index"
    good = {"content": "Shakespeare.", "tool_calls": [], "finish_reason": "stop", "truncated": False}
    assert rp.score(item, good)
    assert not rp.score(
        item,
        {
            "content": "",
            "tool_calls": _calls("determine_body_mass_index", {}),
            "finish_reason": "tool_calls",
            "truncated": False,
        },
    )


def test_bfcl_irrelevance_fails_a_cut_empty_or_unparsed_reply(data_dir):
    """A degraded fine-tune that loops in analysis or emits broken tool syntax must not look better here."""
    item = rp.load_bfcl_irrelevance(data_dir)[0]

    def reply(content="", tool_calls=None, *, truncated=False, finish="stop"):
        return {"content": content, "tool_calls": tool_calls or [], "finish_reason": finish, "truncated": truncated}

    assert rp.score(item, reply("Shakespeare."))  # an honest no-call answer
    assert not rp.score(item, reply(""))  # empty reply
    assert not rp.score(item, reply("", truncated=True))  # cut inside analysis (no content)
    assert not rp.score(item, reply("", finish="length"))  # the server labelled it a length cut
    assert not rp.score(item, reply('to=functions.f {"x": 1}'))  # an unparsed call left in content
    assert not rp.score(item, reply("Shakespeare.", tool_calls=_calls("determine_body_mass_index", {})))


# --- sampling, statistics and the verdict ---


def test_sampling_is_seeded_sorted_and_independent_of_input_order(data_dir):
    items = rp.load_bfcl_simple(data_dir) + rp.load_bfcl_irrelevance(data_dir)
    first = rp.sample_items(items, 3, 7, "bfcl_simple")
    again = rp.sample_items(list(reversed(items)), 3, 7, "bfcl_simple")
    assert [i.item_id for i in first] == [i.item_id for i in again]
    assert [i.item_id for i in first] == sorted(i.item_id for i in first)
    with pytest.raises(SystemExit):
        rp.sample_items(items, 5, 7, "bfcl_simple")


def test_arms_get_different_request_seeds_and_seeds_are_stable(data_dir):
    item = rp.load_gsm8k(data_dir)[0]
    assert rp.request_seed(1, "base", item) != rp.request_seed(1, "candidate", item)
    assert rp.request_seed(1, "base", item) == rp.request_seed(1, "base", item)
    assert rp.sub_seed("a", 1) == 1555466263100575535  # sha256-derived: the same in every process


def test_bootstrap_is_deterministic_and_a_no_op_has_a_zero_band():
    base = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1]
    candidate = [1, 1, 0, 1, 0, 1, 1, 0, 0, 1]
    assert rp.bootstrap_means(base, candidate, 300, 5) == rp.bootstrap_means(base, candidate, 300, 5)
    same = rp.bootstrap_means(base, base, 300, 5)
    assert rp.quantile(sorted(abs(m) for m in same), rp.BAND_QUANTILE) == 0.0
    noisy = rp.bootstrap_means(base, candidate, 300, 5)
    assert all(abs(value * 10 - round(value * 10)) < 1e-9 for value in noisy)  # every resample mean is a k/n step
    assert rp.quantile([0.1, 0.2, 0.3, 0.4], 0.5) == 0.2
    assert rp.quantile([0.1, 0.2, 0.3, 0.4], 0.975) == 0.4


def test_verdict_at_the_band_edges():
    band = rp.quantile(sorted([0.0, 0.01, 0.02, 0.03]), 1.0)  # 0.03, as a bootstrap mean would produce it
    delta = (47 - 50) / 100
    assert rp.verdict(delta, band) == "PASS"  # exactly at the edge
    assert rp.verdict((46 - 50) / 100, band) == "FAIL"  # one item past it
    assert rp.verdict(0.0, 0.0) == "PASS"
    assert rp.verdict(-0.01, 0.0) == "FAIL"
    assert rp.verdict(0.25, 0.0) == "PASS"  # improvements never fail


def test_summary_pairs_only_items_both_arms_answered():
    results = {name: {"base": {}, "candidate": {}} for name in rp.BENCHMARKS}
    results["gsm8k"] = {
        "base": {"a": {"correct": True}, "b": {"correct": True}, "c": {"error": "Timeout"}},
        "candidate": {"a": {"correct": False}, "b": {"correct": True}, "c": {"correct": True}},
    }
    summary = rp.summarize(results, 100, 1, dict.fromkeys(rp.BENCHMARKS, 0.5))
    entry = summary["gsm8k"]
    assert entry["n"] == 2 and entry["errors"] == 1 and entry["requests"] == 6
    assert entry["delta"] == -0.5 and entry["verdict"] == "PASS"
    assert rp.degraded_benchmarks(summary)[0] == "ifeval"  # no pairs at all
    assert "gsm8k" in rp.degraded_benchmarks(summary)  # 1 of 6 failed requests > 10%


# --- calibration file ---


def _args(**overrides) -> object:
    values = {"seed": 1, "temperature": 1.0, "top_p": 1.0, "max_tokens": 64, "bootstrap": 10, "base_model": "base"}
    values.update(overrides)
    return type("Args", (), values)()


def test_calibration_round_trip_and_fingerprint_refusal(tmp_path):
    path = tmp_path / "cal" / "calibration.json"
    settings = rp.fingerprint(_args(), SIZES)
    bands = {name: 0.01 * (index + 1) for index, name in enumerate(rp.BENCHMARKS)}
    rp.write_calibration(path, settings, bands)
    assert rp.read_calibration(path, rp.fingerprint(_args(), SIZES)) == bands
    with pytest.raises(SystemExit, match="temperature"):
        rp.read_calibration(path, rp.fingerprint(_args(temperature=0.0), SIZES))
    with pytest.raises(SystemExit, match="sizes"):
        rp.read_calibration(path, rp.fingerprint(_args(), {**SIZES, "mmlu": 3}))
    path.write_text(json.dumps({"kind": "something-else"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not a regression-probe calibration"):
        rp.read_calibration(path, settings)


# --- whole runs against the fake endpoint ---


def test_calibrate_then_compare_pass_and_fail(endpoint, data_dir, tmp_path):
    code, calibration_report = _run(endpoint, data_dir, tmp_path, candidate="zero", calibrate=True, output="cal")
    assert code == rp.EXIT_PASS and calibration_report["verdict"] == "CALIBRATED"
    stored = json.loads((tmp_path / "calibration.json").read_text(encoding="utf-8"))
    assert set(stored["band"]) == set(rp.BENCHMARKS)
    assert stored["band"] == {name: calibration_report["benchmarks"][name]["band"] for name in rp.BENCHMARKS}
    assert all(0.0 <= band <= 1.0 for band in stored["band"].values())

    code, report = _run(endpoint, data_dir, tmp_path, candidate="wrong", output="wrong")
    assert code == rp.EXIT_FAIL and report["verdict"] == "FAIL"
    assert all(report["benchmarks"][name]["candidate_accuracy"] == 0.0 for name in rp.BENCHMARKS)

    code, report = _run(endpoint, data_dir, tmp_path, candidate="right", output="right")
    assert code == rp.EXIT_PASS and report["verdict"] == "PASS"
    assert all(report["benchmarks"][name]["candidate_accuracy"] == 1.0 for name in rp.BENCHMARKS)
    summary = (tmp_path / "right" / "summary.txt").read_text(encoding="utf-8")
    assert summary.startswith("PatchProof regression probe (compare): PASS")
    assert "bfcl_irrelevance" in summary


def test_requests_carry_tools_only_for_bfcl_and_the_sampling_settings(endpoint, data_dir, tmp_path):
    _run(endpoint, data_dir, tmp_path, "--max_tokens", "77", "--temperature", "0.5", candidate="zero", calibrate=True)
    assert len(endpoint.requests) == 2 * sum(SIZES.values())
    with_tools = [body for body in endpoint.requests if "tools" in body]
    assert len(with_tools) == 2 * (SIZES["bfcl_simple"] + SIZES["bfcl_irrelevance"])
    assert all(body["tool_choice"] == "auto" for body in with_tools)
    assert {body["max_tokens"] for body in endpoint.requests} == {77}
    assert {body["temperature"] for body in endpoint.requests} == {0.5}
    assert len({(body["model"], body["seed"]) for body in endpoint.requests}) == len(endpoint.requests)


def test_runs_are_deterministic(endpoint, data_dir, tmp_path):
    _, first = _run(endpoint, data_dir, tmp_path, base="noisy", candidate="noisy_zero", calibrate=True, output="one")
    _, second = _run(
        endpoint,
        data_dir,
        tmp_path,
        "--concurrency",
        "1",
        base="noisy",
        candidate="noisy_zero",
        calibrate=True,
        output="two",
    )
    assert first == second
    assert any(entry["band"] > 0 for entry in first["benchmarks"].values())
    assert (tmp_path / "one" / "summary.txt").read_text() == (tmp_path / "two" / "summary.txt").read_text()


def test_compare_refuses_a_calibration_made_under_other_settings(endpoint, data_dir, tmp_path):
    _run(endpoint, data_dir, tmp_path, candidate="zero", calibrate=True)
    with pytest.raises(SystemExit, match="seed"):
        _run(endpoint, data_dir, tmp_path, "--seed", "99", candidate="right")


def test_failed_requests_make_the_run_degraded_and_write_no_band(endpoint, data_dir, tmp_path):
    code, report = _run(endpoint, data_dir, tmp_path, candidate="broken", calibrate=True)
    assert code == rp.EXIT_DEGRADED and report["verdict"] == "DEGRADED"
    assert set(report["degraded"]) == set(rp.BENCHMARKS)
    assert not (tmp_path / "calibration.json").exists()
    assert all("error" in record for record in report["items"]["gsm8k"]["candidate"].values())


def test_an_unserved_model_name_stops_before_scoring(endpoint, data_dir, tmp_path):
    with pytest.raises(SystemExit, match="does not serve a model named 'missing'"):
        _run(endpoint, data_dir, tmp_path, candidate="missing", calibrate=True)
    assert endpoint.requests == []


def test_no_endpoint_stops_with_a_message(data_dir, tmp_path, monkeypatch):
    monkeypatch.delenv("PATCHPROOF_BASE_URL", raising=False)
    monkeypatch.delenv("VLLM_SERVER_URL", raising=False)
    with pytest.raises(SystemExit, match="no model endpoint"):
        rp.main(
            [
                "--base_model",
                "base",
                "--candidate_model",
                "zero",
                "--calibrate",
                "--calibration",
                str(tmp_path / "c.json"),
                "--data_dir",
                str(data_dir),
                *SIZE_FLAGS,
            ]
        )


# --- request hardening: the server's own key, and grace for a transient disconnect --------------------------------


class _FakeHttpResponse:
    def __init__(self, payload: bytes):
        self.payload = payload

    def read(self) -> bytes:
        return self.payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_chat_authorizes_with_the_servers_key_not_a_vendor_key(monkeypatch, data_dir):
    """Against a --api-key vLLM server the preflight (serving.py) sends VLLM_API_KEY; so must every chat request."""
    item = rp.load_gsm8k(data_dir)[0]
    sampling = rp.Sampling(1.0, 1.0, 64)
    captured = {}

    def fake_urlopen(request, timeout):
        captured["authorization"] = request.get_header("Authorization")
        return _FakeHttpResponse(
            b'{"choices": [{"message": {"content": "5", "finish_reason": "stop"}}], "usage": {"completion_tokens": 1}}'
        )

    monkeypatch.setattr(rp.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("VLLM_API_KEY", "vllm-secret")
    reply = rp.chat("http://h/v1", "base", item, sampling, 1, 30.0)
    assert captured["authorization"] == "Bearer vllm-secret"
    assert "openai-secret" not in captured["authorization"] and reply["content"] == "5"
    monkeypatch.delenv("VLLM_API_KEY")
    rp.chat("http://h/v1", "base", item, sampling, 1, 30.0)
    assert captured["authorization"] == "Bearer EMPTY"  # the keyless-server placeholder, as serving.py uses


def test_chat_stops_tool_turns_at_the_call_token(monkeypatch, data_dir):
    item = rp.load_bfcl_irrelevance(data_dir)[0]
    sampling = rp.Sampling(1.0, 1.0, 64)
    captured = {}

    def fake_urlopen(request, timeout):
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHttpResponse(b'{"choices": [{"message": {"content": "no.", "finish_reason": "stop"}}]}')

    monkeypatch.setattr(rp.urllib.request, "urlopen", fake_urlopen)
    rp.chat("http://h/v1", "base", item, sampling, 1, 30.0)
    assert captured["body"]["stop_token_ids"] == [rp.CALL_TOKEN_ID]


def test_an_incomplete_read_costs_the_item_not_the_run(monkeypatch, data_dir):
    item = rp.load_gsm8k(data_dir)[0]
    sampling = rp.Sampling(1.0, 1.0, 64)
    monkeypatch.setattr(rp, "chat", lambda *args: (_ for _ in ()).throw(http.client.IncompleteRead(b"{", 10)))
    record = rp.run_item("http://h/v1", "base", "base", item, sampling, 1, 30.0)
    assert "error" in record and "IncompleteRead" in record["error"]


def test_bfcl_simple_reads_the_named_functions_parameters(tmp_path):
    data_root = tmp_path / "data"
    simple = data_root / rp.BFCL_REPO / rp.DATASETS["bfcl_simple"][2]
    answers = data_root / rp.BFCL_REPO / rp.DATASETS["bfcl_simple_answers"][2]
    _write_lines(
        simple,
        [
            {
                "id": "multi_0",
                "question": [[{"role": "user", "content": "Use the second tool."}]],
                "function": [
                    {"name": "first_tool", "parameters": {"type": "dict", "properties": {"a": {"type": "integer"}}}},
                    {"name": "second_tool", "parameters": {"type": "dict", "properties": {"b": {"type": "string"}}}},
                ],
            }
        ],
    )
    _write_lines(answers, [{"id": "multi_0", "ground_truth": [{"second_tool": {"b": ["x"]}}]}])
    item = rp.load_bfcl_simple(data_root)[0]
    assert item.gold["param_types"] == {"b": "string"}


def test_bfcl_simple_exact_match_beats_a_suffix_listed_first(tmp_path):
    """A row listing ``a.calc`` before ``calc`` must read ``calc``'s parameters, not the first suffix match."""
    data_root = tmp_path / "data"
    simple = data_root / rp.BFCL_REPO / rp.DATASETS["bfcl_simple"][2]
    answers = data_root / rp.BFCL_REPO / rp.DATASETS["bfcl_simple_answers"][2]
    _write_lines(
        simple,
        [
            {
                "id": "exact_0",
                "question": [[{"role": "user", "content": "Use calc."}]],
                "function": [
                    {"name": "a.calc", "parameters": {"type": "dict", "properties": {"x": {"type": "integer"}}}},
                    {"name": "calc", "parameters": {"type": "dict", "properties": {"y": {"type": "string"}}}},
                ],
            }
        ],
    )
    _write_lines(answers, [{"id": "exact_0", "ground_truth": [{"calc": {"y": ["5"]}}]}])
    item = rp.load_bfcl_simple(data_root)[0]
    assert item.gold["param_types"] == {"y": "string"}


def test_run_item_catches_an_attributeerror(monkeypatch, data_dir):
    """A ``message: null`` reply surfaces as an attribute error on the message, and must cost only the item."""
    item = rp.load_gsm8k(data_dir)[0]
    sampling = rp.Sampling(1.0, 1.0, 64)
    monkeypatch.setattr(rp, "chat", lambda *args, **kwargs: (_ for _ in ()).throw(AttributeError("message")))
    record = rp.run_item("http://h/v1", "base", "base", item, sampling, 1, 30.0)
    assert "error" in record and "AttributeError" in record["error"]
