"""Pointer rebuild: a withheld replay row comes back byte-for-byte from its pinned source row plus its answer, the
hash check catches a changed source, answer or pin, the output is written only when every pointer matches, and the
CLI exits 1 on a mismatch. The source is an offline fixture and the endpoint a fake ``chat``; no network."""

import json
import random
import re
import sys

import pytest

from competition.patchproof import build_replay, rebuild_pointers
from competition.patchproof.build_replay import SOURCES, Candidate, answer_row, source_prompt
from competition.patchproof.rebuild_pointers import rebuild, row_sha256

pytestmark = pytest.mark.cpu

MMLU = next(source for source in SOURCES if source.name == "mmlu_auxiliary_train")
GSM8K = next(source for source in SOURCES if source.name == "gsm8k")
MODEL = "unsloth/gpt-oss-20b-BF16"
FIXTURES = {
    "cais/mmlu": tuple(
        {
            "train": {
                "question": f"  Which option is synthetic question {index} about?  ",
                "choices": ["wrong", "right ", "also wrong", "no"],
                "answer": 1,
            }
        }
        for index in range(8)
    ),
    "openai/gsm8k": tuple(
        {"question": f"Tom has {index} apples and finds one more. How many now?", "answer": f"...\n#### {index + 1}"}
        for index in range(8)
    ),
}


def _fake_load(dataset, config, split, revision):
    return FIXTURES[dataset]


def _served(content: str) -> dict:
    """A served answer as the serving.py server returns it: the channel word before the analysis text."""
    message = {"role": "assistant", "content": content, "reasoning": "analysisThe synthetic reasoning."}
    return {"choices": [{"message": message, "finish_reason": "stop"}], "usage": {"total_tokens": 100}}


def _answer(prompt: str) -> str:
    """The right answer to a fixture prompt."""
    apples = re.match(r"Tom has (\d+) apples", prompt)
    return f"One more.\nAnswer: {int(apples.group(1)) + 1}" if apples else "It is option B.\nAnswer: B"


def _original(source, index: int) -> dict:
    """A replay row exactly as build_replay.build keeps it."""
    messages, tools, check = source_prompt(source, FIXTURES[source.dataset][index], random.Random(0))
    candidate = Candidate(source, index, tuple(messages), tools, check)
    row, reason = answer_row(candidate, _served(_answer(messages[0]["content"])), MODEL, 16384, 4096)
    assert reason == "kept"
    return row


def _pointer(row: dict) -> dict:
    """The release's pointer for ``row``: its identity and coordinates, no messages, and the original row hash."""
    return {
        "task_id": row["task_id"],
        "family": row["family"],
        "metric": row["metric"],
        "source": {name: row["source"][name] for name in ("dataset", "config", "split", "revision", "row", "license")}
        | {"answered_by": row["source"]["answered_by"]},
        "withheld": {
            "reason": "A synthetic licence restriction.",
            "row_sha256": row_sha256(row),
            "regenerate": "competition/patchproof/build_replay.py",
        },
    }


def _write(path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8", newline="\n")


@pytest.fixture
def replay(tmp_path, monkeypatch):
    """An original replay file, its release copy with two rows as pointers, and the paths."""
    monkeypatch.setattr(build_replay, "load_source", _fake_load)
    originals = [_original(MMLU, 0), _original(GSM8K, 3), _original(MMLU, 5), _original(GSM8K, 6)]
    original_path, release_path = tmp_path / "original.jsonl", tmp_path / "release.jsonl"
    _write(original_path, originals)
    _write(release_path, [originals[0], _pointer(originals[1]), originals[2], _pointer(originals[3])])
    return originals, original_path, release_path


def test_row_sha256_is_the_release_canonical_form():
    # Sorted keys, compact separators, ASCII escapes: stage.py's form, pinned so a drift fails here.
    assert row_sha256({"b": [1, "é"], "a": None}) == "a44633ba036df25280e4fd9ef09da6f54dfe6d3611c755e31f993ab16f108f34"


def test_pointers_rebuild_to_the_original_file_bytes(tmp_path, replay):
    originals, original_path, release_path = replay
    summary = rebuild(release_path, tmp_path / "out.jsonl", answers_path=original_path)
    assert (summary["pointers"], summary["matched"]) == (2, 2)
    assert (tmp_path / "out.jsonl").read_bytes() == original_path.read_bytes()
    assert [result["actual"] for result in summary["results"]] == [row_sha256(originals[1]), row_sha256(originals[3])]


def test_the_prompt_comes_from_the_source_not_the_answers_file(tmp_path, replay):
    originals, original_path, release_path = replay
    # A tampered prompt in the answers file is ignored: only the turns after the prompt are taken from it.
    tampered = [dict(row, messages=[{"role": "user", "content": "other"}, *row["messages"][1:]]) for row in originals]
    _write(original_path, tampered)
    summary = rebuild(release_path, tmp_path / "out.jsonl", answers_path=original_path)
    assert summary["matched"] == 2


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("source", "rebuilt row hash differs"),
        ("answer", "rebuilt row hash differs"),
        ("revision", "source coordinates differ"),
        ("row", "task_id and source row disagree"),
        ("missing", "no answer row"),
    ],
)
def test_any_mismatch_fails_and_writes_nothing(tmp_path, replay, monkeypatch, change, reason):
    originals, original_path, release_path = replay
    rows = [json.loads(line) for line in release_path.read_text(encoding="utf-8").splitlines()]
    if change == "source":
        changed = list(FIXTURES["openai/gsm8k"])
        changed[3] = dict(changed[3], question="Tom has 3 apples and finds one more. How many apples now?")
        monkeypatch.setitem(FIXTURES, "openai/gsm8k", tuple(changed))
    elif change == "answer":
        originals[1]["messages"][-1]["thinking"] += " Edited."
        _write(original_path, originals)
    elif change == "revision":
        rows[1]["source"]["revision"] = "0" * 40
    elif change == "row":
        rows[1]["source"]["row"] = 4
    else:
        _write(original_path, [originals[0], originals[2], originals[3]])
    _write(release_path, rows)
    summary = rebuild(release_path, tmp_path / "out.jsonl", answers_path=original_path)
    assert summary["output"] is None and not (tmp_path / "out.jsonl").exists()
    assert reason in summary["results"][0]["mismatch"]
    assert "mismatch" not in summary["results"][1]


def test_prompt_sha256_checks_the_prompt_alone(tmp_path, replay):
    originals, original_path, release_path = replay
    rows = [json.loads(line) for line in release_path.read_text(encoding="utf-8").splitlines()]
    prompt = {"messages": originals[1]["messages"][:1], "tools": None}
    rows[1]["withheld"]["prompt_sha256"] = row_sha256(prompt)
    rows[3]["withheld"]["prompt_sha256"] = "0" * 64
    _write(release_path, rows)
    summary = rebuild(release_path, tmp_path / "out.jsonl", answers_path=original_path)
    assert summary["results"][0]["prompt_sha256"] == row_sha256(prompt)
    assert "mismatch" not in summary["results"][0]
    assert "prompt hash differs" in summary["results"][1]["mismatch"]


def test_prompts_only_checks_prompt_hashes_without_answers(tmp_path, replay, monkeypatch, capsys):
    originals, _, release_path = replay
    rows = [json.loads(line) for line in release_path.read_text(encoding="utf-8").splitlines()]
    for index in (1, 3):
        rows[index]["withheld"]["prompt_sha256"] = row_sha256(
            {"messages": originals[index]["messages"][:1], "tools": None}
        )
    _write(release_path, rows)
    monkeypatch.setattr(build_replay, "chat", lambda *args: pytest.fail("a prompt check called the model"))
    summary = rebuild(release_path, prompts_only=True)
    assert (summary["matched"], summary["output"]) == (2, None)
    assert not list(tmp_path.glob("out*"))
    monkeypatch.setattr(sys, "argv", ["rebuild_pointers.py", "--replay", str(release_path), "--prompts_only"])
    assert rebuild_pointers.main() == 0
    capsys.readouterr()
    del rows[3]["withheld"]["prompt_sha256"]
    rows[1]["withheld"]["prompt_sha256"] = "0" * 64
    _write(release_path, rows)
    assert rebuild_pointers.main() == 1
    results = json.loads(capsys.readouterr().out)["results"]
    assert "prompt hash differs" in results[0]["mismatch"]
    assert results[1]["mismatch"] == "pointer has no prompt_sha256"


def test_dolly_pointers_are_refused(tmp_path, replay):
    originals, original_path, release_path = replay
    pointer = _pointer(originals[1])
    dolly = next(source for source in SOURCES if source.name == "dolly_format")
    pointer["task_id"] = "replay/dolly_format/3"
    pointer["source"].update(dataset=dolly.dataset, config=dolly.config, revision=dolly.revision)
    _write(release_path, [pointer])
    summary = rebuild(release_path, tmp_path / "out.jsonl", answers_path=original_path)
    assert "seeded draw" in summary["results"][0]["mismatch"]


def test_regenerated_answers_rebuild_through_answer_row(tmp_path, replay, monkeypatch):
    originals, _, release_path = replay
    sent = []

    def endpoint(base_url, model, messages, tools, max_tokens):
        sent.append(messages)
        return _served(_answer(messages[0]["content"]))

    monkeypatch.setattr(build_replay, "chat", endpoint)
    summary = rebuild(release_path, tmp_path / "out.jsonl", base_url="http://fake/v1", model="base")
    assert summary["matched"] == 2
    assert sent == [originals[1]["messages"][:1], originals[3]["messages"][:1]]
    # The answering model recorded in the row is the pointer's, whatever name the endpoint serves.
    assert [row_sha256(json.loads(line)) for line in (tmp_path / "out.jsonl").read_text().splitlines()] == [
        row_sha256(row) for row in originals
    ]


def test_a_regenerated_answer_that_differs_fails(tmp_path, replay, monkeypatch):
    _, _, release_path = replay
    monkeypatch.setattr(
        build_replay,
        "chat",
        lambda base_url, model, messages, *rest: _served("Other." + _answer(messages[0]["content"])),
    )
    summary = rebuild(release_path, tmp_path / "out.jsonl", base_url="http://fake/v1", model="base")
    assert summary["matched"] == 0 and summary["output"] is None


def test_cli_exits_nonzero_on_a_mismatch(tmp_path, replay, monkeypatch, capsys):
    originals, original_path, release_path = replay
    _write(original_path, [originals[0]])
    argv = ["rebuild_pointers.py", "--replay", str(release_path), "--answers", str(original_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(tmp_path / "out.jsonl")])
    assert rebuild_pointers.main() == 1
    assert json.loads(capsys.readouterr().out)["matched"] == 0
    _write(original_path, originals)
    assert rebuild_pointers.main() == 0
    assert (tmp_path / "out.jsonl").read_bytes() == original_path.read_bytes()
