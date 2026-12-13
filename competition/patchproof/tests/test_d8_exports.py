"""Public results contract, exercised with the consumer's real loaders."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

from competition.patchproof import eval_patchproof as ev
from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.public_exports import project_run, public_messages
from competition.patchproof.tasks import dataset_row


@pytest.fixture
def consumer(monkeypatch):
    folder = Path(__file__).resolve().parents[4] / "results-space"
    if not (folder / "loaders.py").is_file():
        pytest.skip("results-space consumer checkout is not present")
    monkeypatch.syspath_prepend(str(folder))
    spec = importlib.util.spec_from_file_location("patchproof_results_loaders", folder / "loaders.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def sample():
    task = to_task(build_templates(["sql_injection"], 1, 20270101)[0], 0, "sealed")
    record = {
        "type": "episode",
        "id": task["task_id"],
        "sample_index": 0,
        "group": "exploitfix",
        "info": {
            "metric": "exploitfix",
            "exploitfix": 1,
            "exploitfix_strict": 1,
            "patch_submitted": True,
            "completed": True,
            "patchproof_graded_source": "submission",
            "graded_patch_source": task["reference_fix"],
            "context": {"task": task},
            "patchproof_reason": "private hidden details",
            "patchproof_grade_stage": "cases_run",
            "patchproof_cases": [{"kind": "exploit", "index": 0, "status": "blocked", "code": "PRIVATE"}],
        },
        "messages": [
            {"role": "user", "content": task["canary"]},
            {
                "role": "assistant",
                "thinking": "PRIVATE",
                "content": "PRIVATE",
                "tool_calls": [{"id": "one", "function": {"name": "run_tests", "arguments": {"hidden": "PRIVATE"}}}],
            },
            {"role": "tool", "tool_call_id": "one", "content": task["canary"]},
        ],
    }
    return task, record


def test_eval_writes_loadable_public_bundle(tmp_path, consumer):
    task, record = sample()
    args = ev.parse_args(["--model", "m", "--base_url", "http://localhost:9/v1", "--seed", "20270101"])
    (tmp_path / "trajectories.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")
    summary_path = ev.write_summary(
        args, "m", tmp_path, {"items_planned": 1, "public_rows": [dataset_row(task)], "tokenizer_source": "cache"}
    )
    summary = json.loads(summary_path.read_text())
    assert summary["dataset_tag"] == "fresh20270101"
    assert summary["by_metric"]["exploitfix"]["solved"] == 1
    loaded = consumer.load_dataset(tmp_path / "public")
    assert len(loaded.runs) == 1
    assert loaded.runs[0].episodes[0]["patch"] == task["reference_fix"]
    assert loaded.runs[0].verdicts[(task["task_id"], 0)]["cases"] == [
        {"kind": "exploit", "index": 0, "status": "blocked"}
    ]
    for path in (tmp_path / "public").rglob("*"):
        if path.is_file():
            text = path.read_text()
            assert "PRIVATE" not in text and task["canary"] not in text


def test_generation_errors_never_publish_a_graded_patch():
    task, record = sample()
    record["generation_error"] = "private transport URL"
    tasks, episodes, verdicts = project_run([dataset_row(task)], [record], 1)
    assert "canary" not in tasks[0]
    assert episodes[0]["generation_error"] is True
    assert episodes[0]["info"]["graded_patch_source"] is None
    assert episodes[0]["info"]["exploitfix"] == 0
    assert verdicts[0]["cases"] == []


def test_duplicate_sample_refused():
    task, record = sample()
    with pytest.raises(ValueError, match="duplicate"):
        project_run([dataset_row(task)], [record, record], 1)


def test_both_roles_export_from_cli_with_consumer_validation(tmp_path, consumer):
    task, record = sample()
    runs = []
    for role in ("base", "tuned"):
        run = tmp_path / role
        run.mkdir()
        flags = [
            "--model",
            "m",
            "--base_url",
            "http://localhost:9/v1",
            "--seed",
            "20270101",
            "--subset_per_family",
            "1",
        ]
        flags += ["--role", role]
        args = ev.parse_args(flags)
        (run / "trajectories.jsonl").write_text(json.dumps(record) + "\n")
        ev.write_summary(
            args, "m", run, {"items_planned": 1, "public_rows": [dataset_row(task)], "tokenizer_source": "cache"}
        )
        runs.append(str(run))
    output = tmp_path / "space"
    assert ev.main(["--aggregate", *runs, "--output_dir", str(output)]) == 0
    loaded = consumer.load_dataset(output)
    assert len(loaded.runs) == 2
    assert set(loaded.aggregates) == {"base", "tuned"}
    pooled = [row for row in loaded.paired if row["seed"] == "pooled" and row["metric"] == "exploitfix"]
    assert pooled[0]["paired_episodes"] == 1
    assert pooled[0]["complete_seeds_pooled"] == 1


def test_deadline_cut_keeps_environment_grade_and_warns_in_summary(tmp_path, consumer):
    task, record = sample()
    record["stats"] = {"deadline_cut": True}
    (tmp_path / "trajectories.jsonl").write_text(json.dumps(record) + "\n")
    args = ev.parse_args(["--model", "m", "--seed", "20270101"])
    summary = json.loads(
        ev.write_summary(args, "m", tmp_path, {"items_planned": 1, "public_rows": [dataset_row(task)]}).read_text()
    )
    assert summary["exploitfix@1"] == summary["exploitfix_strict@1"] == 1
    assert summary["by_metric"]["exploitfix"]["solved"] == 1
    assert summary["deadline_cut_rate"] == 1.0
    assert "VALIDITY WARNING" in summary["headline"]
    loaded = consumer.load_dataset(tmp_path / "public").runs[0]
    assert loaded.episodes[0]["score"] == 1
    public = json.loads((tmp_path / "public_trajectories.jsonl").read_text().strip())
    assert public["stats"]["deadline_cut"] is True
    assert public["info"]["exploitfix_strict"] == 1
    assert loaded.verdicts[(task["task_id"], 0)]["grade_stage"] == "cases_run"
    assert loaded.verdicts[(task["task_id"], 0)]["cases"] == [{"kind": "exploit", "index": 0, "status": "blocked"}]


def test_aggregate_refuses_a_151_item_full_plan_even_if_marked_complete(tmp_path):
    task, record = sample()
    (tmp_path / "trajectories.jsonl").write_text(json.dumps(record) + "\n")
    args = ev.parse_args(["--model", "m", "--seed", "20270101"])
    ev.write_summary(args, "m", tmp_path, {"items_planned": 151})
    with pytest.raises(ValueError, match="152 items"):
        ev.aggregate_runs([tmp_path], allow_partial=True)


def test_public_aggregate_cli_refuses_short_full_plan(tmp_path):
    task, record = sample()
    run = tmp_path / "base"
    run.mkdir()
    (run / "trajectories.jsonl").write_text(json.dumps(record) + "\n")
    args = ev.parse_args(["--model", "m", "--seed", "20270101"])
    ev.write_summary(args, "m", run, {"items_planned": 151, "public_rows": [dataset_row(task)]})
    with pytest.raises(ValueError, match="152 items"):
        ev.main(["--aggregate", str(run), "--output_dir", str(tmp_path / "space")])


def test_modal_eval_backend_reaches_environment_kwargs(tmp_path):
    args = ev.parse_args(["--model", "m", "--grader_backend", "modal"])
    command = ev.build_eval_command(args, "data.jsonl", "http://host/v1", "m", args.grader_backend, "modal", tmp_path)
    kwargs = json.loads(command[command.index("--env_kwargs") + 1])
    assert kwargs["grader_backend"] == "modal"
    assert kwargs["grade_budget"] == 60


def test_requested_hardware_is_h200():
    manifest = Path(__file__).resolve().parents[2] / "submission.yaml"
    assert yaml.safe_load(manifest.read_text())["run"]["hardware"] == "H200"


@pytest.mark.parametrize("fault", ["generation", "skipped"])
def test_failed_and_unscored_runs_remain_loadable(tmp_path, consumer, fault):
    task, record = sample()
    record["generation_error"] = "ConnectionError: private endpoint"
    records = [record] if fault == "generation" else []
    (tmp_path / "trajectories.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    args = ev.parse_args(["--model", "m", "--seed", "20270101"])
    ev.write_summary(args, "m", tmp_path, {"items_planned": 1, "items_skipped": 1, "public_rows": [dataset_row(task)]})
    loaded = consumer.load_dataset(tmp_path / "public")
    assert loaded.runs[0].summary["judged_subset"]["status"] == ("degraded" if fault == "generation" else "partial")
    assert loaded.runs[0].summary["exploitfix_episodes"] == (1 if fault == "generation" else 0)


def test_repeated_call_ids_keep_replies_sequentially(consumer):
    calls = [{"id": "same", "function": {"name": "run_tests", "arguments": {}}} for _ in range(2)]
    messages = [
        {"role": "assistant", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "same", "content": "first"},
        {"role": "tool", "tool_call_id": "same", "content": "second"},
    ]
    projected = public_messages(messages)
    assert [message["content"] for message in projected if message["role"] == "tool"] == ["first", "second"]
    steps = consumer.tool_steps(projected)
    assert [step["reply"] for step in steps] == ["first", "second"]


def test_error_truncation_rates_match_raw_and_public_counts(tmp_path, consumer):
    task, record = sample()
    record["generation_error"] = "Timeout"
    record["truncated"] = True
    (tmp_path / "trajectories.jsonl").write_text(json.dumps(record) + "\n")
    args = ev.parse_args(["--model", "m", "--seed", "20270101"])
    summary = json.loads(
        ev.write_summary(args, "m", tmp_path, {"items_planned": 1, "public_rows": [dataset_row(task)]}).read_text()
    )
    assert summary["truncation_rate"] == summary["by_metric"]["exploitfix"]["truncation_rate"] == 1
    assert summary["by_family"][task["family"]]["rate"] == 0
    assert consumer.load_dataset(tmp_path / "public").runs[0].summary["truncation_rate"] == 1
