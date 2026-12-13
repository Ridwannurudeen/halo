"""Withholding: a row of a withheld upstream set becomes a text-free pointer that keeps the original row's hashes, any
other row is copied unchanged, and the pointer is the form ``rebuild_pointers`` reads. No network."""

import json
import sys

import pytest

from competition.patchproof import withhold_replay
from competition.patchproof.rebuild_pointers import row_sha256
from competition.patchproof.withhold_replay import WITHHELD_SETS, pointer_for, prompt_of, withhold

pytestmark = pytest.mark.cpu

SOURCE = {
    "name": "mmlu_auxiliary_train",
    "dataset": "cais/mmlu",
    "config": "auxiliary_train",
    "split": "train",
    "revision": "c30699e8356da336a370243923dbaf21066bb9fe",
    "row": 7,
    "license": "mit",
    "answered_by": "unsloth/gpt-oss-20b-BF16",
}


def _row(index: int) -> dict:
    return {
        "messages": [
            {"role": "user", "content": f"Secret question {index}?"},
            {"role": "assistant", "content": f"Secret answer {index}", "thinking": "Secret reasoning"},
        ],
        "tools": None,
        "task_id": f"replay/mmlu_auxiliary_train/{index}",
        "family": "replay_knowledge",
        "metric": "replay",
        "source": {**SOURCE, "row": index},
    }


def test_pointer_has_no_text_and_keeps_hashes():
    row = _row(7)
    pointer = pointer_for(row, "OBQA")
    assert "messages" not in pointer and "Secret" not in json.dumps(pointer)
    assert pointer["source"] == {key: value for key, value in row["source"].items() if key != "name"}
    assert pointer["withheld"]["row_sha256"] == row_sha256(row)
    assert pointer["withheld"]["prompt_sha256"] == row_sha256({"messages": [row["messages"][0]], "tools": None})
    assert pointer["withheld"]["reason"] == WITHHELD_SETS["OBQA"]


def test_prompt_stops_at_the_first_assistant_turn():
    assert prompt_of(_row(1))["messages"] == [{"role": "user", "content": "Secret question 1?"}]


def test_only_withheld_sets_become_pointers():
    rows = [_row(index) for index in range(4)]
    sets = {
        "replay/mmlu_auxiliary_train/0": "OBQA",
        "replay/mmlu_auxiliary_train/1": "ARC",
        "replay/mmlu_auxiliary_train/2": "RACE",
    }
    out, counts = withhold(rows, sets)
    assert [("withheld" in row) for row in out] == [True, False, True, False]
    assert out[1] is rows[1] and out[3] is rows[3]
    assert dict(counts) == {"OBQA": 1, "RACE": 1}


def test_cli_writes_pointers_and_refuses_a_released_file(tmp_path, monkeypatch, capsys):
    replay = tmp_path / "replay.jsonl"
    replay.write_text("".join(json.dumps(_row(index)) + "\n" for index in range(3)), encoding="utf-8")
    receipt = tmp_path / "prov.json"
    receipt.write_text(
        json.dumps({"entries": [{"row_id": "replay/mmlu_auxiliary_train/1", "upstream_set": "OBQA"}]}),
        encoding="utf-8",
    )
    out = tmp_path / "out.jsonl"
    argv = ["withhold_replay", "--replay", str(replay), "--provenance", str(receipt), "--output", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    assert withhold_replay.main() == 0
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [("withheld" in row) for row in written] == [False, True, False]
    assert json.loads(capsys.readouterr().out)["pointers"] == 1
    monkeypatch.setattr(sys, "argv", [*argv[:2], str(out), *argv[3:]])
    with pytest.raises(SystemExit):
        withhold_replay.main()
