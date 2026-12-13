"""Eval wrapper: ``parse_args`` and the ``eval_env`` command it builds, end to end on CPU."""

import asyncio
import copy
import itertools
import json
import os
import shlex
import tempfile
import threading
from pathlib import Path
from string import Template
from types import SimpleNamespace

import pytest
import yaml

from competition.patchproof import eval_patchproof as ev
from competition.patchproof.eval_patchproof import (
    aggregate_runs,
    build_eval_command,
    compute_metrics,
    default_output_dir,
    hidden_material_exposed,
    parse_args,
    write_summary,
)

pytestmark = pytest.mark.cpu


def test_parse_args_defaults_to_committed_sealed_dataset():
    args = parse_args(["--model", "unsloth/gpt-oss-20b-BF16", "--base_url", "http://localhost:8000/v1"])
    assert args.model == "unsloth/gpt-oss-20b-BF16"
    # The default eval set is the committed sealed set, not the gitignored generated/ copy.
    expected = Path(__file__).resolve().parents[1] / "data" / "sealed.jsonl"
    assert Path(args.dataset).resolve() == expected
    assert expected.name == "sealed.jsonl"


def test_parse_args_captures_extra_remainder():
    argv = [
        "--model",
        "m",
        "--base_url",
        "http://localhost:8000/v1",
        "--extra",
        "--max_workers",
        "8",
        "--success_threshold",
        "1.0",
    ]
    args = parse_args(argv)
    assert args.extra == ["--max_workers", "8", "--success_threshold", "1.0"]


def test_build_eval_command_forwards_flags_and_extra(tmp_path):
    argv = [
        "--model",
        "patchproof-base",
        "--base_url",
        "http://localhost:8000/v1",
        "--num_examples",
        "2",
        "--num_samples",
        "1",
        "--seed",
        "20261205",
        "--no_fresh",
        "--grader_backend",
        "bubblewrap",
        "--max_turns",
        "12",
        "--extra",
        "--max_workers",
        "8",
    ]
    args = parse_args(argv)
    out = tmp_path / "seed-20261205"
    cmd = build_eval_command(
        args, "data/sealed.jsonl", args.base_url, "patchproof-base", "bubblewrap", "bubblewrap", out
    )

    assert cmd[0] == "scripts/environments/inference/eval_env.py"
    assert cmd[cmd.index("--env_type") + 1] == "patchproof"
    assert cmd[cmd.index("--dataset") + 1] == "data/sealed.jsonl"
    assert cmd[cmd.index("--base_url") + 1] == args.base_url
    assert cmd[cmd.index("--model") + 1] == "patchproof-base"
    assert cmd[cmd.index("--num_examples") + 1] == "2"
    assert cmd[cmd.index("--num_samples") + 1] == "1"
    assert cmd[cmd.index("--seed") + 1] == "20261205"
    assert cmd[cmd.index("--context_fields") + 1] == "task"
    assert cmd[cmd.index("--group_by") + 1] == "metric"
    assert cmd[cmd.index("--id_field") + 1] == "task_id"
    assert cmd[cmd.index("--max_turns") + 1] == "12"
    assert cmd[cmd.index("--save_trajectories") + 1] == str(out / "trajectories.jsonl")
    assert cmd[cmd.index("--output_path") + 1] == str(out / "report.json")
    assert "--save_reasoning" in cmd

    # The grader backend, the isolated agent sandbox and the environment-only score travel as a JSON env_kwargs
    # payload.
    payload = json.loads(cmd[cmd.index("--env_kwargs") + 1])
    assert payload == {
        "grader_backend": "bubblewrap",
        "sandbox_backend": "bubblewrap",
        "grade_budget": 60.0,
        "reward_terms": [{"source": "environment"}],
    }
    assert cmd[cmd.index("--request_timeout") + 1] == "600"

    # The launcher's --extra flags reach eval_env.py verbatim, after the wrapper's own flags.
    assert cmd[-2:] == ["--max_workers", "8"]


def test_eval_runs_under_the_frozen_eval_contract(tmp_path):
    args = parse_args(["--model", "m", "--base_url", "http://localhost:8000/v1"])
    cmd = build_eval_command(args, "d.jsonl", args.base_url, "m", "bubblewrap", "bubblewrap", tmp_path)
    config = Path(cmd[cmd.index("--training_config") + 1])
    assert config.is_absolute() and config.name == "eval-contract-gptoss-20b.yaml"
    # Every GRPO config and the environment's own default agree on the turn budget and the token caps.
    import re

    environment = (config.parents[1] / "environment.py").read_text(encoding="utf-8")
    turns = int(re.search(r"DEFAULT_MAX_TURNS = (\d+)", environment).group(1))
    assert turns == 20
    for yaml_path in sorted(config.parent.glob("grpo-environmental-gptoss-20b-patchproof-*.yaml")):
        text = yaml_path.read_text(encoding="utf-8")
        assert f"max_turns: {turns}\n" in text, yaml_path.name
        cap = "12288"
        assert f"rollout_max_tokens: {cap}" in text and "rollout_max_answer_tokens: 4096" in text, yaml_path.name


def test_build_eval_command_omits_max_turns_when_unset(tmp_path):
    args = parse_args(["--model", "m", "--base_url", "http://localhost:8000/v1"])
    cmd = build_eval_command(args, "d.jsonl", args.base_url, "m", "bubblewrap", "modal", tmp_path)
    assert "--max_turns" not in cmd
    assert "--save_reasoning" in cmd


def _trajectory_lines() -> str:
    return "\n".join(
        [
            json.dumps({"type": "meta", "seed": 20261205}),
            # Two exploitfix episodes (one solved) and one pq episode (solved).
            json.dumps({"type": "episode", "group": "exploitfix", "info": {"exploitfix": 1.0, "pq_ready": 0.0}}),
            json.dumps({"type": "episode", "group": "exploitfix", "info": {"exploitfix": 0.0, "pq_ready": 0.0}}),
            json.dumps({"type": "episode", "group": "pq", "info": {"exploitfix": 0.0, "pq_ready": 1.0}}),
        ]
    )


def test_compute_metrics_separates_metrics_by_group(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    path.write_text(_trajectory_lines(), encoding="utf-8")
    metrics = compute_metrics(path)
    assert metrics["exploitfix_at_1"] == 0.5
    assert metrics["pq_ready_at_1"] == 1.0
    assert metrics["exploitfix_episodes"] == 2
    assert metrics["pq_episodes"] == 1


def test_write_summary_names_file_by_seed_and_mode(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    path.write_text(_trajectory_lines(), encoding="utf-8")
    args = parse_args(
        [
            "--model",
            "m",
            "--base_url",
            "http://localhost:8000/v1",
            "--full",
            "--seed",
            "20261205",
            "--adapter",
            "org/pp-lora",
        ]
    )
    dest = write_summary(args, "patchproof", tmp_path)
    assert dest.name == "summary-seed20261205-adapter-pp-lora-published.json"
    summary = json.loads(dest.read_text(encoding="utf-8"))
    assert summary["mode"] == "adapter-pp-lora"
    assert summary["seed"] == 20261205
    assert summary["exploitfix@1"] == 0.5
    assert summary["pq_ready@1"] == 1.0


def test_write_summary_base_mode_without_adapter(tmp_path):
    args = parse_args(["--model", "m", "--base_url", "http://localhost:8000/v1", "--seed", "7", "--full"])
    dest = write_summary(args, "m", tmp_path)
    assert dest.name == "summary-seed7-base-published.json"
    summary = json.loads(dest.read_text(encoding="utf-8"))
    assert summary["mode"] == "base"
    assert summary["env_type"] == "patchproof"


@pytest.mark.parametrize(
    "model,role",
    [
        ("openai/gpt-oss-20b", "base"),
        ("unsloth/gpt-oss-20b-BF16", "base"),
        ("gudman1/patchproof-gptoss20b-sft600-merged", "tuned"),
        ("/models/patchproof-gptoss20b-sft600-merged", "tuned"),
    ],
)
def test_manifest_eval_command_needs_only_model_and_seed_and_infers_role(tmp_path, model, role):
    manifest = Path(__file__).resolve().parents[2] / "submission.yaml"
    command = yaml.safe_load(manifest.read_text(encoding="utf-8"))["finetune"]["eval_command"]
    argv = shlex.split(Template(command).substitute(MODEL=model, SEED="7"))
    assert argv[:2] == ["python", "competition/patchproof/eval_patchproof.py"]
    assert "--role" not in argv and "--dataset" not in argv
    args = parse_args(argv[2:])
    assert args.model == model and args.seed == 7 and args.concurrency == 32
    summary = json.loads(write_summary(args, "served-alias", tmp_path).read_text(encoding="utf-8"))
    assert summary["role"] == role
    assert summary["model"] == "served-alias"
    assert summary["contract_sha256"] == ev.contract_sha256(ev.EVAL_CONTRACT)


@pytest.mark.parametrize("flag", ["--sandbox_backend", "--grader_backend"])
def test_parse_args_has_no_unsafe_backend(flag):
    with pytest.raises(SystemExit):
        parse_args(["--model", "m", "--base_url", "http://localhost:8000/v1", flag, "unsafe-local"])


def test_parse_args_defaults_to_isolated_backends():
    args = parse_args(["--model", "m", "--base_url", "http://localhost:8000/v1"])
    assert args.grader_backend == "bubblewrap"
    assert args.sandbox_backend == "bubblewrap"


def test_default_output_dir_is_per_model_mode_and_seed():
    base = parse_args(["--model", "openai/gpt-oss-20b", "--seed", "7", "--full"])
    ours = parse_args(["--model", "openai/gpt-oss-20b", "--seed", "8", "--adapter", "org/pp-lora", "--full"])
    root = Path(tempfile.gettempdir()).resolve() / "patchproof-eval"
    assert default_output_dir(base) == root / "gpt-oss-20b-patchproof-base-published-n152-seed7"
    assert default_output_dir(ours) == root / "gpt-oss-20b-patchproof-adapter-pp-lora-published-n152-seed8"
    judged = parse_args(["--model", "openai/gpt-oss-20b", "--seed", "9"])
    assert default_output_dir(judged) == root / "gpt-oss-20b-patchproof-base-fresh9-v2-pf35-seed9"
    legacy = parse_args(["--model", "openai/gpt-oss-20b", "--seed", "9", "--benchmark", "1"])
    assert default_output_dir(legacy) == root / "gpt-oss-20b-patchproof-base-fresh9-pf35-seed9"
    assert not default_output_dir(judged).is_relative_to(Path(__file__).resolve().parents[3])


def test_default_output_dir_separates_fresh_and_naive_runs():
    published = parse_args(["--model", "m", "--seed", "7", "--full"])
    fresh = parse_args(["--model", "m", "--seed", "7", "--full", "--fresh_seed", "20270101"])
    naive = parse_args(["--model", "m", "--seed", "7", "--full", "--env_type", "patchproof_naive"])
    assert default_output_dir(published) != default_output_dir(fresh)
    assert default_output_dir(published) != default_output_dir(naive)
    assert "fresh20270101" in str(default_output_dir(fresh))


@pytest.mark.skipif(os.name == "nt", reason="resolves POSIX paths; the eval runs on Linux")
def test_hidden_material_under_a_bound_root_is_refused(tmp_path):
    exposed = hidden_material_exposed("bubblewrap", "/opt/patchproof/data/sealed.jsonl", tmp_path, tmp_path)
    assert exposed == ["/opt/patchproof/data/sealed.jsonl"]
    assert hidden_material_exposed("modal", "/opt/patchproof/data/sealed.jsonl", tmp_path, tmp_path) == []


def test_hidden_material_outside_bound_roots_passes(tmp_path):
    assert hidden_material_exposed("bubblewrap", tmp_path / "sealed.jsonl", tmp_path / "out", tmp_path) == []


def test_compute_metrics_falls_back_to_info_metric_and_never_mixes(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"type": "episode", "info": {"metric": "pq", "exploitfix": 0.0, "pq_ready": 1.0}}),
                json.dumps({"type": "episode", "info": {"metric": "exploitfix", "exploitfix": 0.0, "pq_ready": 0.0}}),
                json.dumps({"type": "episode", "info": {"exploitfix": 1.0, "pq_ready": 1.0}}),
            ]
        ),
        encoding="utf-8",
    )
    metrics = compute_metrics(path)
    assert metrics["pq_ready_at_1"] == 1.0 and metrics["pq_episodes"] == 1
    assert metrics["exploitfix_at_1"] == 0.0 and metrics["exploitfix_episodes"] == 1
    assert metrics["unbucketed_episodes"] == 1


def test_compute_metrics_reports_strict_submit_and_truncation_beside_the_headline(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    path.write_text(
        "\n".join(
            [
                # Submitted pass, workspace pass cut short, submitted fail, and a submitted PQ pass.
                json.dumps(
                    {
                        "type": "episode",
                        "group": "exploitfix",
                        "info": {
                            "exploitfix": 1.0,
                            "exploitfix_strict": 1.0,
                            "patch_submitted": 1.0,
                            "completed": True,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "episode",
                        "group": "exploitfix",
                        "info": {
                            "exploitfix": 1.0,
                            "exploitfix_strict": 0.0,
                            "patch_submitted": 0.0,
                            "completed": False,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "episode",
                        "group": "exploitfix",
                        "info": {
                            "exploitfix": 0.0,
                            "exploitfix_strict": 0.0,
                            "patch_submitted": 1.0,
                            "completed": True,
                        },
                    }
                ),
                json.dumps(
                    {
                        "type": "episode",
                        "group": "pq",
                        "info": {"pq_ready": 1.0, "pq_ready_strict": 1.0, "patch_submitted": 1.0, "completed": True},
                    }
                ),
            ]
        ),
        encoding="utf-8",
    )
    metrics = compute_metrics(path)
    assert metrics["exploitfix_at_1"] == pytest.approx(2 / 3)
    assert metrics["exploitfix_strict_at_1"] == pytest.approx(1 / 3)
    assert metrics["pq_ready_at_1"] == 1.0 and metrics["pq_ready_strict_at_1"] == 1.0
    assert metrics["submit_rate"] == 0.75 and metrics["no_final_answer_rate"] == 0.25
    # No episode here carries Halo's truncated flag, a deadline cut or a sandbox fault.
    assert metrics["truncation_rate"] == metrics["deadline_cut_rate"] == metrics["sandbox_fault_rate"] == 0.0


def test_aggregate_runs_pools_every_sample_of_every_seed(tmp_path):
    first, second = tmp_path / "seed1", tmp_path / "seed2"
    first.mkdir()
    second.mkdir()
    (first / "trajectories.jsonl").write_text(_trajectory_lines(), encoding="utf-8")
    (second / "trajectories.jsonl").write_text(
        json.dumps({"type": "episode", "group": "exploitfix", "info": {"exploitfix": 1.0}}), encoding="utf-8"
    )
    pooled = aggregate_runs([first, second], allow_partial=True)  # no summaries here (K5 #58)
    assert pooled["exploitfix_episodes"] == 3
    assert pooled["exploitfix_at_1"] == pytest.approx(2 / 3)
    assert pooled["pq_episodes"] == 1
    assert pooled["pq_ready_at_1"] == 1.0
    assert [run["exploitfix_at_1"] for run in pooled["runs"]] == [0.5, 1.0]


def test_fixed_file_stream_and_hash_guards_are_opt_in(tmp_path):
    fixed = tmp_path / "advisory-fresh.jsonl"
    args = parse_args(
        [
            "--model",
            "unsloth/gpt-oss-20b-BF16",
            "--full",
            "--dataset",
            str(fixed),
            "--num_examples",
            "75",
            "--num_samples",
            "1",
            "--seed",
            "11",
            "--seed_namespace",
            "unsloth/gpt-oss-20b-BF16",
            "--require_contract_sha256",
            "a" * 64,
            "--require_dataset_sha256",
            "b" * 64,
        ]
    )
    assert args.seed_namespace == args.model
    assert args.require_contract_sha256 == "a" * 64
    assert args.require_dataset_sha256 == "b" * 64
    assert args.num_samples == 1 and args.num_examples == 75
    assert ev.effective_fresh_seed(args) is None
    default = parse_args(["--model", "m"])
    assert default.seed_namespace is default.require_contract_sha256 is default.require_dataset_sha256 is None


def test_task_model_streams_do_not_depend_on_row_order_or_wave_boundaries():
    first = ev.task_request_seed(11, "base", "task-a", 0, 0)
    streams = {
        ev.task_request_seed(seed, model, task, 0, request)
        for seed in (11, 22, 33, 44)
        for model in ("base", "sft")
        for task in ("task-a", "task-b")
        for request in (0, 1)
    }
    assert len(streams) == 32
    assert all(0 <= seed <= 2**31 - 1 for seed in streams)
    assert first == ev.task_request_seed(11, "base", "task-a", 0, 0)
    assert [ev.task_request_seed(11, "base", row, 0, 0) for row in ("task-b", "task-a")][1] == first
    assert ev.task_request_seed(11, "base", "task-a", 1, 0) != first
    assert ev.task_request_seed(11, "unsloth/gpt-oss-20b-BF16", "task-a", 0, 0) == 1399325540


def test_task_stream_bootstrap_uses_wave_task_ids_and_retains_raw_errors():
    def episode_line(index, example_id, group, sample_index, sample):
        return json.dumps({"type": "episode", "id": example_id, "sample_index": sample_index}) + "\n"

    first = SimpleNamespace(episode_line=episode_line)
    second = SimpleNamespace(episode_line=episode_line)
    ev.configure_task_seed_stream("base", [{"task_id": "a", "prompt": "p"}, {"task_id": "b", "prompt": "p"}], first)
    ev.configure_task_seed_stream("base", [{"task_id": "b", "prompt": "p"}], second)
    assert first.resolve_request_seed(11, 1, 0, 0) == second.resolve_request_seed(11, 0, 0, 0)
    record = json.loads(first.episode_line(0, "a", "exploitfix", 0, {"error": "host failed before candidate start"}))
    assert record["error"] == "host failed before candidate start"


def test_frozen_raw_tasks_are_converted_to_75_evaluable_rows_without_changing_the_file(cached_dataset):
    path = cached_dataset("competition/patchproof/data/advisory-fresh.jsonl")
    before = path.read_bytes()
    raw = [json.loads(line) for line in before.decode("utf-8").splitlines() if line.strip()]
    assert len(raw) == 75 and all("prompt" not in task for task in raw)
    rows = ev.load_rows(path)
    assert len(rows) == 75 and all(row["prompt"] for row in rows)
    assert [row["task_id"] for row in rows] == [task["task_id"] for task in raw]
    assert [json.loads(row["task"]) for row in rows] == raw
    assert path.read_bytes() == before


def test_wrapped_dataset_rows_and_episode_records_are_unchanged_by_loading(tmp_path):
    records = [{"task_id": "a", "prompt": "p", "task": "{}"}, {"type": "episode", "id": "a", "info": {}}]
    path = tmp_path / "rows.jsonl"
    ev.write_rows(records, path)
    assert ev.load_rows(path) == records


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--seed_namespace", ""),
        ("--require_contract_sha256", "short"),
        ("--require_dataset_sha256", "A" * 64),
    ],
)
def test_invalid_fixed_run_settings_are_refused(flag, value):
    with pytest.raises(SystemExit):
        parse_args(["--model", "m", flag, value])


def test_fixed_run_summary_records_frozen_file_and_stream(tmp_path):
    dataset = tmp_path / "tasks.jsonl"
    dataset.write_text('{"task_id":"a"}\n', encoding="utf-8")
    args = parse_args(
        [
            "--model",
            "m",
            "--full",
            "--dataset",
            str(dataset),
            "--num_samples",
            "1",
            "--seed",
            "11",
            "--seed_namespace",
            "m",
        ]
    )
    summary = json.loads(write_summary(args, "m", tmp_path).read_text(encoding="utf-8"))
    assert summary["task_file_sha256"] == ev.hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert summary["seed_namespace"] == "m"
    assert summary["seed_stream"] == "patchproof-task-model-v1"
    assert summary["seed"] == 11


@pytest.mark.parametrize("flag", ["--require_contract_sha256", "--require_dataset_sha256"])
def test_fixed_hash_mismatch_refuses_before_tokenizer_fetch(tmp_path, monkeypatch, flag):
    dataset = tmp_path / "tasks.jsonl"
    ev.write_rows([{"task_id": "a", "family": "ssrf"}], dataset)
    monkeypatch.setattr(ev, "_wave_env", lambda *args: pytest.fail("no tokenizer fetch may start"))
    with pytest.raises(SystemExit, match="SHA-256"):
        ev.main(
            [
                "--model",
                "m",
                "--base_url",
                "http://server/v1",
                "--full",
                "--dataset",
                str(dataset),
                "--sandbox_backend",
                "modal",
                "--output_dir",
                str(tmp_path / "out"),
                flag,
                "0" * 64,
            ]
        )


def test_fixed_run_preserves_first_attempt_artifacts(tmp_path, monkeypatch):
    dataset = tmp_path / "tasks.jsonl"
    ev.write_rows([{"task_id": "a", "family": "ssrf"}], dataset)
    output = tmp_path / "out"
    output.mkdir()
    first = output / "trajectories.jsonl"
    first.write_text("first attempt\n", encoding="utf-8")
    monkeypatch.setattr(ev, "_wave_env", lambda *args: pytest.fail("no tokenizer fetch may start"))
    with pytest.raises(SystemExit, match="existing"):
        ev.main(
            [
                "--model",
                "m",
                "--base_url",
                "http://server/v1",
                "--full",
                "--dataset",
                str(dataset),
                "--sandbox_backend",
                "modal",
                "--output_dir",
                str(output),
                "--seed_namespace",
                "m",
            ]
        )
    assert first.read_text(encoding="utf-8") == "first attempt\n"


@pytest.mark.parametrize(
    "unresolved,generation_error,status,exit_code",
    [
        (False, None, "complete", 0),
        (True, None, "incomplete", ev.EXIT_NOTHING_SCORED),
        (False, "connection lost", "degraded", ev.EXIT_DEGRADED),
        (True, "connection lost", "incomplete", ev.EXIT_DEGRADED),
    ],
)
def test_pinned_fixed_run_keeps_recovery_and_final_acceptance_rules(
    tmp_path, monkeypatch, local_published_dataset, unresolved, generation_error, status, exit_code
):
    model = "gudman1/patchproof-gptoss20b-sft600-merged"
    requested = tmp_path / "managed" / "fixed.jsonl"
    output = tmp_path / "out"
    expected_hash = ev.hashlib.sha256(local_published_dataset.read_bytes()).hexdigest()
    original_resolve = ev.resolve_dataset_path
    monkeypatch.setattr(
        ev,
        "resolve_dataset_path",
        lambda path: local_published_dataset if Path(path) == requested else original_resolve(path),
    )
    inherited = {
        "PATCHPROOF_EVAL_SEED_NAMESPACE": "stale-model",
        "PATCHPROOF_EVAL_INFRASTRUCTURE_RETRIES": "0",
        "PATCHPROOF_EVAL_RECOVERY_DEADLINE": "0",
    }
    monkeypatch.setattr(ev, "_wave_env", lambda *args: (dict(inherited), "cache"))
    monkeypatch.setattr(ev, "wait_until_healthy", lambda *args, **kwargs: None)
    monkeypatch.setattr(ev, "check_served_model", lambda *args: None)

    def run_wave(command, timeout_s, checkout, env):
        assert env["PATCHPROOF_EVAL_SEED_NAMESPACE"] == model
        assert env["PATCHPROOF_EVAL_INFRASTRUCTURE_RETRIES"] == "2"
        remaining = float(env["PATCHPROOF_EVAL_RECOVERY_DEADLINE"]) - ev.time.monotonic()
        assert 0 < remaining <= timeout_s < 6000
        assert command[command.index("--training_config") + 1] == str(ev.EVAL_CONTRACT.resolve())
        [row] = ev.load_rows(command[command.index("--dataset") + 1])
        ev.write_rows(
            [
                {
                    "type": "episode",
                    "id": row["task_id"],
                    "sample_index": 0,
                    "group": "exploitfix",
                    "info": {"exploitfix": 1},
                    "generation_error": generation_error,
                    "infrastructure_unresolved": unresolved,
                }
            ],
            command[command.index("--save_trajectories") + 1],
        )
        return "ok"

    monkeypatch.setattr(ev, "_run_wave", run_wave)
    code = ev.main(
        [
            "--model",
            model,
            "--base_url",
            "http://server/v1",
            "--full",
            "--dataset",
            str(requested),
            "--seed_namespace",
            model,
            "--num_samples",
            "1",
            "--time_budget",
            "6000",
            "--infrastructure_retries",
            "2",
            "--sandbox_backend",
            "modal",
            "--output_dir",
            str(output),
            "--require_dataset_sha256",
            expected_hash,
            "--require_contract_sha256",
            ev.contract_sha256(ev.EVAL_CONTRACT),
        ]
    )
    summary = json.loads(next(output.glob("summary-seed*.json")).read_text(encoding="utf-8"))
    assert code == exit_code
    assert summary["judged_subset"]["status"] == status
    assert summary["judged_subset"]["items_skipped"] == 0
    assert summary["generation_errors"] == int(generation_error is not None)
    assert summary["exploitfix@1"] == int(generation_error is None)
    assert summary["task_file_sha256"] == expected_hash
    assert summary["seed_namespace"] == model
    assert summary["infrastructure_retries"] == 2
    assert summary["contract_sha256"] == ev.contract_sha256(ev.EVAL_CONTRACT)


def test_default_run_clears_inherited_fixed_run_environment(tmp_path, monkeypatch, local_published_dataset):
    fixed_keys = (
        "PATCHPROOF_EVAL_SEED_NAMESPACE",
        "PATCHPROOF_EVAL_INFRASTRUCTURE_RETRIES",
        "PATCHPROOF_EVAL_RECOVERY_DEADLINE",
    )
    monkeypatch.setattr(ev, "_wave_env", lambda *args: (dict.fromkeys(fixed_keys, "stale"), "cache"))
    monkeypatch.setattr(ev, "wait_until_healthy", lambda *args, **kwargs: None)
    monkeypatch.setattr(ev, "check_served_model", lambda *args: None)

    def run_wave(command, timeout_s, checkout, env):
        assert not set(fixed_keys).intersection(env)
        [row] = ev.load_rows(command[command.index("--dataset") + 1])
        ev.write_rows(
            [{"type": "episode", "id": row["task_id"], "group": "exploitfix", "info": {"exploitfix": 1}}],
            command[command.index("--save_trajectories") + 1],
        )
        return "ok"

    monkeypatch.setattr(ev, "_run_wave", run_wave)
    assert (
        ev.main(
            [
                "--model",
                "m",
                "--base_url",
                "http://server/v1",
                "--full",
                "--num_samples",
                "1",
                "--dataset",
                str(local_published_dataset),
                "--sandbox_backend",
                "modal",
                "--output_dir",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )


@pytest.fixture
def infrastructure_run(tmp_path):
    from competition.patchproof.environment import PatchProofEnvironment  # noqa: PLC0415
    from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment  # noqa: PLC0415
    from halo.environments.rollouts import eval_runner  # noqa: PLC0415

    def run(attempts, grades=(), *, seconds=600, namespace="base", actual_grader=False):
        attempts = iter(copy.deepcopy(attempt) if isinstance(attempt, dict) else attempt for attempt in attempts)
        grades = iter(copy.deepcopy(grades))
        calls = {"generation": [], "grading": []}

        async def run_episode(env, prompt, context, client, *, rollout, extra_body, seeds, deadline):
            calls["generation"].append(
                {
                    "seeds": list(itertools.islice(seeds, 3)),
                    "deadline": deadline,
                    "max_episode_tokens": rollout.max_episode_tokens,
                }
            )
            result = next(attempts)
            if isinstance(result, Exception):
                raise result
            effort = eval_runner.EpisodeEffort(None, 8192, 12288, rollout.max_episode_tokens, 4096)
            try:
                for _ in range(result.get("request_turns", 0)):
                    await runner._request_turn(
                        None,
                        env,
                        {"fault": result.get("request_fault"), "tokens": result.get("request_tokens", 20)},
                        [],
                        rollout,
                        effort,
                    )
            except Exception:
                if not result.get("raise_grade") and not result.get("grade_patch"):
                    raise
            info = result.setdefault("info", {})
            info.setdefault("_eval_stats", {"generations": 1, "completion_tokens": 20, "deadline_cut": False})
            trajectory = eval_runner.Trajectory(done=True, truncated=result.get("truncated", False), info=info)
            if result.get("final_answer"):
                outcome = NativeToolUseEnvironment._finalize_text_response(env, trajectory, "Done.", last_turn=True)
                trajectory.done, trajectory.truncated = outcome.done, outcome.truncated
            if result.get("missing_workspace") or result.get("grade_patch"):
                for _ in range(result.get("grade_calls", 1)):
                    PatchProofEnvironment._grade_patch(env, trajectory, context)
            if info.get("grader_fault"):
                terminal_flags = {
                    key: info[key] for key in ("candidate_timeout", "policy_oversize", "sandbox_fault") if key in info
                }
                verdict = result.get(
                    "verdict",
                    {
                        "cases": [
                            {
                                "kind": "functional",
                                "index": 0,
                                "status": "error",
                                "infra_fault": "worker startup failed",
                            }
                        ]
                    },
                )
                try:
                    env._record_verdict(trajectory, verdict)
                except RuntimeError as error:
                    assert error.rollout_metrics["episode/grader_fault"] == 1
                trajectory.info.update(terminal_flags)
            if result.get("raise_grade"):
                env._grade_submission(trajectory, context, info["graded_patch_source"])
            if result.get("final_answer"):
                effort.stamp(trajectory, result.get("request_turns", 0) * result.get("request_tokens", 20))
            return trajectory

        async def request_turn(client, env, extra_body, messages, rollout, effort):
            request = eval_runner.httpx.Request("POST", "http://server/v1/chat/completions")
            if extra_body.get("fault") == "timeout":
                raise eval_runner.APITimeoutError(request=request)
            if extra_body.get("fault") == "context":
                raise eval_runner.APIStatusError(
                    "context length exceeded", response=eval_runner.httpx.Response(400, request=request), body={}
                )
            if extra_body.get("fault") == "connection":
                raise eval_runner.httpx.ConnectError("connection refused", request=request)
            if extra_body.get("fault") == "availability":
                raise eval_runner.APIStatusError(
                    "service unavailable", response=eval_runner.httpx.Response(503, request=request), body={}
                )
            return SimpleNamespace(tokens=extra_body.get("tokens", 20))

        def grade_submission(trajectory, context, source):
            if actual_grader:
                return PatchProofEnvironment._grade_submission(env, trajectory, context, source)
            if (tmp_path / "infrastructure-retries.jsonl").exists():
                events = ev.load_rows(tmp_path / "infrastructure-retries.jsonl")
                assert events[-1]["event"] == "started"
            calls["grading"].append(source)
            result = next(grades)
            if isinstance(result, Exception):
                if getattr(result, "rollout_metrics", {}).get("episode/grader_fault") and not getattr(
                    result, "ambiguous_infrastructure", False
                ):
                    env._record_verdict(
                        trajectory,
                        {
                            "cases": [
                                {
                                    "kind": "functional",
                                    "index": 0,
                                    "status": "error",
                                    "infra_fault": "worker startup failed",
                                }
                            ]
                        },
                    )
                raise result
            trajectory.info.update(result)
            return SimpleNamespace(objective=trajectory.info["exploitfix"], shaping={})

        def run_grade(function, task, submission, timeout):
            calls["grading"].append(submission)
            if (tmp_path / "infrastructure-retries.jsonl").exists():
                assert ev.load_rows(tmp_path / "infrastructure-retries.jsonl")[-1]["event"] == "started"
            result = next(grades)
            if isinstance(result, Exception):
                raise result
            return result

        runner = SimpleNamespace(
            **{
                name: getattr(eval_runner, name)
                for name in (
                    "episode_line",
                    "serialize_trajectory",
                    "_sample_record",
                    "_request_turn",
                    "APITimeoutError",
                    "EpisodeDeadline",
                    "APIStatusError",
                    "httpx",
                    "is_context_overflow",
                    "Trajectory",
                )
            },
            run_episode=run_episode,
        )
        runner._request_turn = request_turn
        env = SimpleNamespace(
            _grade_submission=grade_submission,
            _record_verdict=lambda trajectory, result: PatchProofEnvironment._record_verdict(env, trajectory, result),
            grader_backend="bubblewrap",
            allow_unsafe_for_tests=False,
            naive_grader=False,
            _backend_verified=True,
            grader_timeout=None,
            _run_grade=run_grade,
            _workspace_service=lambda trajectory: None,
            _task_for=lambda trajectory, context: {"metric": "exploitfix"},
            max_turns=20,
            grade_budget=60,
            rollout_metrics=lambda trajectory: {"outcome/solve_rate": trajectory.info.get("exploitfix", 0)},
        )
        ev.configure_task_seed_stream(namespace, [{"task_id": "task-a", "prompt": "p"}], runner)
        ev.configure_infrastructure_recovery(
            namespace,
            [{"task_id": "task-a", "prompt": "p"}],
            runner,
            master_seed=11,
            output_dir=tmp_path,
        )

        async def collect():
            deadline = asyncio.get_running_loop().time() + seconds
            trajectory = await runner.run_episode(
                env,
                "p",
                {"task": json.dumps({"task_id": "task-a"})},
                None,
                rollout=eval_runner.RolloutConfig(max_episode_tokens=128000),
                extra_body={},
                seeds=(ev.task_request_seed(11, namespace, "task-a", 0, index) for index in itertools.count()),
                deadline=deadline,
            )
            sample = runner._sample_record(env, trajectory, 1.0)
            sample["trajectory"] = runner.serialize_trajectory(trajectory)
            return json.loads(runner.episode_line(0, "task-a", "exploitfix", 0, sample))

        return asyncio.run(collect()), calls

    return run


def test_infrastructure_fault_regrades_original_source_without_another_generation(infrastructure_run, tmp_path):
    source = "def service():\n    return 'saved'\n"
    original = {
        "info": {
            "graded_patch_source": source,
            "grader_fault": 1,
            "episode_invalid": True,
            "exploitfix": 0,
            "patch_submitted": 1,
        }
    }
    record, calls = infrastructure_run([original], [{"exploitfix": 1, "grader_fault": 0}])
    assert len(calls["generation"]) == 1 and calls["grading"] == [source]
    assert record["info"]["exploitfix"] == 1
    assert record["infrastructure_original"]["info"]["grader_fault"] == 1
    assert record["original_graded_patch_source"] == source
    retry = record["infrastructure_retries"][0]
    assert retry["reuse"] == "saved_output" and retry["outcome"] == "resolved" and retry["final_score"] == 1
    assert retry["input_output_sha256"] == retry["output_sha256"] == ev.hashlib.sha256(source.encode()).hexdigest()
    assert retry["attempt_id"] == '[11,"base","task-a",0]'
    assert retry["request_seed"] == ev.task_request_seed(11, "base", "task-a", 0, 0)
    assert [event["event"] for event in ev.load_rows(tmp_path / "infrastructure-retries.jsonl")] == [
        "started",
        "finished",
    ]


def test_infrastructure_fault_regenerates_with_identical_request_seeds(infrastructure_run):
    record, calls = infrastructure_run(
        [
            ConnectionError("connection refused before generation"),
            {"info": {"graded_patch_source": "fixed", "exploitfix": 1}},
        ]
    )
    assert len(calls["generation"]) == 2 and calls["grading"] == []
    assert calls["generation"][0]["seeds"] == calls["generation"][1]["seeds"]
    assert calls["generation"][0]["deadline"] == calls["generation"][1]["deadline"]
    assert record["infrastructure_retries"][0]["reuse"] == "same_seed"
    assert record["infrastructure_retries"][0]["outcome"] == "resolved"


def test_infrastructure_fault_stops_after_two_retries(infrastructure_run):
    record, calls = infrastructure_run([ConnectionError("offline")] * 3)
    assert len(calls["generation"]) == 3
    assert [retry["retry"] for retry in record["infrastructure_retries"]] == [1, 2]
    assert all(retry["outcome"] == "infrastructure" for retry in record["infrastructure_retries"])
    assert record["infrastructure_unresolved"]


@pytest.mark.parametrize(
    "terminal",
    [
        {"candidate_timeout": 1},
        {"policy_oversize": 1},
        {"sandbox_fault": "agent"},
        {"context_overflow": True},
        {"budget_exhausted": True},
        {"refusal": True},
        {"format_error": True},
    ],
)
def test_infrastructure_recovery_never_rescues_a_terminal_zero(infrastructure_run, terminal):
    record, calls = infrastructure_run(
        [
            {"info": {"graded_patch_source": "stale passing source", "exploitfix": 1, "grader_fault": 1, **terminal}},
        ]
    )
    assert len(calls["generation"]) == 1 and calls["grading"] == []
    assert not record.get("infrastructure_retries")
    assert record["failure_origin"] in ("model", "candidate")


def test_infrastructure_recovery_stops_when_original_deadline_lacks_grade_reserve(infrastructure_run):
    record, calls = infrastructure_run(
        [
            {"info": {"graded_patch_source": "saved", "grader_fault": 1, "exploitfix": 0}},
        ],
        seconds=1,
    )
    assert calls["grading"] == [] and len(calls["generation"]) == 1
    assert record["infrastructure_recovery_blocked"] == "time budget"


def test_unknown_fault_is_incomplete_without_retry(infrastructure_run):
    record, calls = infrastructure_run([ValueError("unclassified failure")])
    assert len(calls["generation"]) == 1 and not record.get("infrastructure_retries")
    assert record["infrastructure_unresolved"] and record["failure_origin"] is None


def test_saved_output_survives_a_raising_grading_seam(infrastructure_run):
    failure = RuntimeError("Local grader fault invalidated this episode")
    failure.rollout_metrics = {"episode/grader_fault": 1.0}
    record, calls = infrastructure_run(
        [
            {"raise_grade": True, "info": {"graded_patch_source": "saved before raise", "exploitfix": 0}},
        ],
        [failure, {"exploitfix": 1}],
    )
    assert len(calls["generation"]) == 1
    assert calls["grading"] == ["saved before raise", "saved before raise"]
    assert record["original_graded_patch_source"] == "saved before raise"
    assert record["info"]["exploitfix"] == 1


def test_regeneration_then_faulted_grade_switches_to_saved_output(infrastructure_run):
    record, calls = infrastructure_run(
        [
            ConnectionError("offline"),
            {"info": {"graded_patch_source": "new output", "grader_fault": 1, "exploitfix": 0}},
        ],
        [{"exploitfix": 0}],
    )
    assert len(calls["generation"]) == 2 and calls["grading"] == ["new output"]
    assert [retry["reuse"] for retry in record["infrastructure_retries"]] == ["same_seed", "saved_output"]
    assert record["infrastructure_retries"][-1]["final_score"] == 0


def test_regeneration_preserves_consumed_token_and_turn_budgets(infrastructure_run):
    record, calls = infrastructure_run(
        [
            {"request_turns": 19, "info": {"sandbox_fault": "infra", "graded_patch_source": None}},
            {"request_turns": 2, "info": {"exploitfix": 1}},
        ]
    )
    assert calls["generation"][1]["max_episode_tokens"] == 128000 - 19 * 20
    assert len(calls["generation"]) == 2
    assert record["final_failure_origin"] == "model"
    assert record["infrastructure_retries"][-1]["final_score"] == 0


@pytest.mark.parametrize("extra", [[], ["--num_samples", "2"], ["--time_budget", "inf"]])
def test_infrastructure_retries_require_a_fixed_single_draw_and_finite_budget(extra):
    with pytest.raises(SystemExit):
        parse_args(["--model", "m", "--full", "--infrastructure_retries", "2", *extra])


def test_infrastructure_summary_marks_unresolved_attempt_incomplete(tmp_path, local_published_dataset):
    args = parse_args(
        [
            "--model",
            "m",
            "--full",
            "--dataset",
            str(local_published_dataset),
            "--seed_namespace",
            "m",
            "--num_samples",
            "1",
            "--time_budget",
            "6000",
            "--infrastructure_retries",
            "2",
        ]
    )
    ev.write_rows(
        [
            {
                "type": "episode",
                "id": "a",
                "group": "exploitfix",
                "info": {"exploitfix": 0},
                "infrastructure_unresolved": True,
            }
        ],
        tmp_path / "trajectories.jsonl",
    )
    summary = json.loads(write_summary(args, "m", tmp_path).read_text(encoding="utf-8"))
    assert summary["judged_subset"]["status"] == "incomplete"


@pytest.mark.parametrize("mode,score", [("regrade", 1), ("regenerate", 1), ("mixed", 0), ("unresolved", None)])
def test_serialized_recovery_receipt_is_consumed_by_fresh_statistics(infrastructure_run, mode, score):
    from competition.patchproof import fresh_statistics as statistics  # noqa: PLC0415

    if mode == "regrade":
        attempts, grades = [{"info": {"graded_patch_source": "saved", "grader_fault": 1}}], [{"exploitfix": 1}]
    elif mode == "regenerate":
        attempts, grades = (
            [ConnectionError("offline"), {"info": {"graded_patch_source": "fixed", "exploitfix": 1}}],
            [],
        )
    elif mode == "mixed":
        attempts, grades = (
            [ConnectionError("offline"), {"info": {"graded_patch_source": "fixed", "grader_fault": 1}}],
            [{"exploitfix": 0}],
        )
    else:
        attempts, grades = [ConnectionError("offline")] * 3, []
    record, _ = infrastructure_run(attempts, grades, namespace=statistics.BASE_MODEL)
    attempt = statistics._attempt(record, "base", 11, "ssrf", False, [])
    assert attempt["score"] == score
    assert bool(attempt["unresolved_reason"]) == (score is None)


@pytest.mark.parametrize("terminal", [{"candidate_timeout": 1}, {"budget_exhausted": True}])
def test_serialized_terminal_zero_wins_over_stale_pass_and_grader_fault(infrastructure_run, terminal):
    from competition.patchproof import fresh_statistics as statistics  # noqa: PLC0415

    record, _ = infrastructure_run(
        [
            {"info": {"graded_patch_source": "stale passing source", "exploitfix": 1, "grader_fault": 1, **terminal}},
        ],
        namespace=statistics.BASE_MODEL,
    )
    attempt = statistics._attempt(record, "base", 11, "ssrf", False, [])
    assert attempt["score"] == 0 and not attempt["infrastructure_retries"]


def test_concurrent_recovery_preserves_each_task_binding_and_seed(tmp_path):
    from halo.environments.rollouts import eval_runner  # noqa: PLC0415

    calls = {}

    async def run_episode(env, prompt, context, client, *, rollout, extra_body, seeds, deadline):
        task_id = json.loads(context["task"])["task_id"]
        calls.setdefault(task_id, []).append(next(seeds))
        await asyncio.sleep(0)
        if len(calls[task_id]) == 1:
            raise ConnectionError("offline")
        return eval_runner.Trajectory(done=True, info={"graded_patch_source": task_id, "exploitfix": 1})

    runner = SimpleNamespace(
        **{
            name: getattr(eval_runner, name)
            for name in (
                "episode_line",
                "serialize_trajectory",
                "_sample_record",
                "_request_turn",
                "APITimeoutError",
                "EpisodeDeadline",
                "APIStatusError",
                "httpx",
                "is_context_overflow",
                "Trajectory",
            )
        },
        run_episode=run_episode,
    )
    env = SimpleNamespace(
        _grade_submission=lambda *args: pytest.fail("must regenerate"),
        _record_verdict=lambda *args: None,
        max_turns=20,
        rollout_metrics=lambda trajectory: {"outcome/solve_rate": 1},
    )
    rows = [{"task_id": task_id, "prompt": "p"} for task_id in ("task-a", "task-b")]
    ev.configure_task_seed_stream("base", rows, runner)
    ev.configure_infrastructure_recovery("base", rows, runner, master_seed=11, output_dir=tmp_path)

    async def collect():
        trajectories = await asyncio.gather(
            *[
                runner.run_episode(
                    env,
                    "p",
                    {"task": json.dumps({"task_id": row["task_id"]})},
                    None,
                    rollout=eval_runner.RolloutConfig(max_episode_tokens=128000),
                    extra_body={},
                )
                for row in rows
            ]
        )
        return [
            json.loads(
                runner.episode_line(index, row["task_id"], "exploitfix", 0, runner._sample_record(env, trajectory, 1))
            )
            for index, (row, trajectory) in enumerate(zip(rows, trajectories, strict=True))
        ]

    records = asyncio.run(collect())
    assert calls["task-a"] == [ev.task_request_seed(11, "base", "task-a", 0, 0)] * 2
    assert calls["task-b"] == [ev.task_request_seed(11, "base", "task-b", 0, 0)] * 2
    assert calls["task-a"] != calls["task-b"]
    assert [record["infrastructure_retries"][0]["task_id"] for record in records] == ["task-a", "task-b"]


def test_regrade_timeout_retains_pending_journal_and_never_overlaps_a_second_grade(tmp_path, monkeypatch):
    from halo.environments.rollouts import eval_runner  # noqa: PLC0415

    release = threading.Event()
    grading = []

    async def run_episode(*args, **kwargs):
        trajectory = eval_runner.Trajectory(done=True, info={"graded_patch_source": "saved", "grader_fault": 1})
        env._record_verdict(trajectory, {"cases": [{"infra_fault": "worker startup failed"}]})
        return trajectory

    def grade_submission(trajectory, context, source):
        grading.append(source)
        assert release.wait(1)
        trajectory.info["exploitfix"] = 1
        return SimpleNamespace(objective=1, shaping={})

    runner = SimpleNamespace(
        **{
            name: getattr(eval_runner, name)
            for name in (
                "episode_line",
                "serialize_trajectory",
                "_sample_record",
                "_request_turn",
                "APITimeoutError",
                "EpisodeDeadline",
                "APIStatusError",
                "httpx",
                "is_context_overflow",
                "Trajectory",
            )
        },
        run_episode=run_episode,
    )
    env = SimpleNamespace(
        _grade_submission=grade_submission,
        _record_verdict=lambda *args: None,
        max_turns=20,
        rollout_metrics=lambda trajectory: {"outcome/solve_rate": 0},
    )
    ev.configure_task_seed_stream("base", [{"task_id": "task-a", "prompt": "p"}], runner)
    ev.configure_infrastructure_recovery(
        "base", [{"task_id": "task-a", "prompt": "p"}], runner, master_seed=11, output_dir=tmp_path
    )
    monkeypatch.setattr(ev, "GRADE_RESERVE_S", 0)

    async def collect():
        loop = asyncio.get_running_loop()
        loop.call_later(0.1, release.set)
        trajectory = await runner.run_episode(
            env,
            "p",
            {"task": '{"task_id":"task-a"}'},
            None,
            rollout=eval_runner.RolloutConfig(max_episode_tokens=128000),
            extra_body={},
            deadline=loop.time() + 0.03,
        )
        return runner._sample_record(env, trajectory, 1)["_patchproof_recovery"]

    metadata = asyncio.run(collect())
    assert grading == ["saved"] and metadata["infrastructure_unresolved"]
    assert metadata["infrastructure_recovery_blocked"] == "time budget"
    assert [event["event"] for event in ev.load_rows(tmp_path / "infrastructure-retries.jsonl")] == ["started"]


def test_infrastructure_recovery_refuses_pq_before_tokenizer_or_generation(tmp_path, monkeypatch):
    dataset = tmp_path / "tasks.jsonl"
    ev.write_rows(
        [
            {"task_id": "a", "family": "ssrf", "metric": "exploitfix"},
            {"task_id": "b", "family": "pq_kem_rsa", "metric": "pq"},
        ],
        dataset,
    )
    monkeypatch.setattr(ev, "_wave_env", lambda *args: pytest.fail("must refuse before tokenizer lookup"))
    monkeypatch.setattr(ev, "_run_wave", lambda *args: pytest.fail("must refuse before generation"))
    with pytest.raises(SystemExit, match="ExploitFix"):
        ev.main(
            [
                "--model",
                "m",
                "--base_url",
                "http://server/v1",
                "--full",
                "--dataset",
                str(dataset),
                "--seed_namespace",
                "m",
                "--num_samples",
                "1",
                "--time_budget",
                "6000",
                "--infrastructure_retries",
                "2",
                "--sandbox_backend",
                "modal",
                "--output_dir",
                str(tmp_path / "out"),
            ]
        )


@pytest.mark.parametrize(
    "kind,origin",
    [
        ("request-timeout", "model"),
        ("context-overflow", "model"),
        ("request-oom", None),
        ("non-json-output", None),
        ("service-unavailable", "infrastructure"),
        ("connection-lost", "infrastructure"),
    ],
)
def test_sdk_fault_classification_preserves_terminal_zeros_and_unknowns(infrastructure_run, kind, origin):
    import httpx  # noqa: PLC0415 - only the runtime SDK boundary cases require these dependencies
    from openai import APIConnectionError, APIStatusError, APITimeoutError  # noqa: PLC0415

    request = httpx.Request("POST", "http://server/v1/chat/completions")
    if kind == "request-timeout":
        error = APITimeoutError(request=request)
    elif kind == "connection-lost":
        error = APIConnectionError(request=request)
        error.__cause__ = httpx.ConnectError("connection refused", request=request)
    else:
        status, message = {
            "context-overflow": (400, "context length exceeded"),
            "request-oom": (500, "CUDA out of memory while generating request"),
            "non-json-output": (400, "Out of range float values are not JSON compliant"),
            "service-unavailable": (503, "service unavailable"),
        }[kind]
        error = APIStatusError(message, response=httpx.Response(status, request=request), body={"message": message})
    attempts = [error]
    if origin == "infrastructure":
        attempts.append({"info": {"graded_patch_source": "fixed", "exploitfix": 1}})
    record, calls = infrastructure_run(attempts)
    assert record["failure_origin"] == origin
    assert len(calls["generation"]) == (2 if origin == "infrastructure" else 1)
    if origin == "infrastructure":
        assert record["infrastructure_retries"][0]["outcome"] == "resolved"
    else:
        assert not record.get("infrastructure_retries")
        assert bool(record.get("infrastructure_unresolved")) == (origin is None)


@pytest.mark.parametrize(
    "cause", ["timeout", "context", "turns", "turn-limit", "deadline", "cutoff", "empty", "output-room"]
)
def test_terminal_request_cause_survives_a_later_raising_grader(infrastructure_run, cause):
    from competition.patchproof import fresh_statistics as statistics  # noqa: PLC0415

    failure = RuntimeError("Local grader fault invalidated this episode")
    failure.rollout_metrics = {"episode/grader_fault": 1.0}
    info = {"graded_patch_source": "stale passing source", "exploitfix": 1}
    if cause == "deadline":
        info["error"] = "EpisodeDeadline: the episode deadline passed during the request"
    if cause in ("cutoff", "empty"):
        info.update(unrecovered_turn=True, **{"length_cutoff" if cause == "cutoff" else "empty": True})
    turns = {"turns": 21, "turn-limit": 20, "deadline": 0, "cutoff": 3, "empty": 3, "output-room": 11}.get(cause, 1)
    record, calls = infrastructure_run(
        [
            {
                "request_turns": turns,
                "request_tokens": 11280 if cause == "output-room" else 20,
                "request_fault": cause,
                "raise_grade": True,
                "truncated": cause in ("turn-limit", "cutoff", "empty", "output-room"),
                "info": info,
            },
        ],
        [failure, {"exploitfix": 1}],
        namespace=statistics.BASE_MODEL,
    )
    assert len(calls["generation"]) == 1 and len(calls["grading"]) == 1
    assert record["failure_origin"] == "model" and not record.get("infrastructure_retries")
    assert statistics._attempt(record, "base", 11, "ssrf", False, [])["score"] == 0


def test_blocked_recovery_snapshot_matches_its_durable_original_journal(infrastructure_run, tmp_path):
    from competition.patchproof import fresh_statistics as statistics  # noqa: PLC0415

    record, _ = infrastructure_run(
        [
            {"info": {"graded_patch_source": "saved", "grader_fault": 1, "exploitfix": 0}},
        ],
        seconds=1,
        namespace=statistics.BASE_MODEL,
    )
    wave = tmp_path / "run" / "waves" / "wave-00"
    wave.mkdir(parents=True)
    (wave / ev.INFRASTRUCTURE_ORIGINAL_JOURNAL).write_bytes(
        (tmp_path / ev.INFRASTRUCTURE_ORIGINAL_JOURNAL).read_bytes()
    )
    records, interrupted, pending = statistics._load_recovery_journals(
        tmp_path / "run",
        {"seed": 11, "model": statistics.BASE_MODEL},
        [record],
    )
    assert records == [record] and not interrupted and not pending


@pytest.mark.parametrize(
    "cause,origin",
    [
        ("candidate-timeout", "candidate"),
        ("unproven-timeout", None),
        ("grade-budget", None),
        ("worker startup failed", "infrastructure"),
        ("bubblewrap failed", "infrastructure"),
        ("mixed-timeout", "candidate"),
    ],
)
def test_actual_grader_verdict_requires_positive_infrastructure_evidence(infrastructure_run, cause, origin):
    case = {"kind": "functional", "index": 0, "status": "error"}
    if cause in ("worker startup failed", "bubblewrap failed"):
        case.update(infra_fault=cause, error=cause)
    else:
        case.update(
            error="grade time budget exhausted" if cause == "grade-budget" else "candidate timeout: test",
            timeout_proven=cause in ("candidate-timeout", "mixed-timeout"),
        )
    cases = [case]
    if cause == "mixed-timeout":
        cases.append({"kind": "functional", "index": 1, "status": "error", "infra_fault": "worker startup failed"})
    record, calls = infrastructure_run(
        [
            {
                "info": {"graded_patch_source": "saved", "exploitfix": 0, "grader_fault": 1},
                "verdict": {"cases": cases},
            },
        ],
        [{"exploitfix": 1}],
    )
    assert record["failure_origin"] == origin
    assert len(calls["generation"]) == 1
    if origin == "infrastructure":
        assert calls["grading"] == ["saved"] and record["infrastructure_retries"][0]["outcome"] == "resolved"
        assert record["infrastructure_original"]["info"]["grader_infrastructure_faults"] == [cause]
    else:
        assert calls["grading"] == [] and not record.get("infrastructure_retries")
        assert bool(record.get("infrastructure_unresolved")) == (origin is None)


def test_bare_grader_exception_metrics_are_unknown_and_never_retried(infrastructure_run):
    failure = RuntimeError("Local grader fault invalidated this episode")
    failure.rollout_metrics = {"episode/grader_fault": 1.0}
    failure.ambiguous_infrastructure = True
    record, calls = infrastructure_run(
        [
            {"raise_grade": True, "info": {"graded_patch_source": "saved", "exploitfix": 0}},
        ],
        [failure, {"exploitfix": 1}],
    )
    assert record["failure_origin"] is None and record["infrastructure_unresolved"]
    assert len(calls["grading"]) == 1 and not record.get("infrastructure_retries")


def test_proven_host_then_ambiguous_retry_cannot_borrow_original_fault_proof(infrastructure_run):
    failure = RuntimeError("Local grader fault invalidated this episode")
    failure.rollout_metrics = {"episode/grader_fault": 1.0}
    failure.ambiguous_infrastructure = True
    record, calls = infrastructure_run(
        [
            {"info": {"graded_patch_source": "saved", "grader_fault": 1, "exploitfix": 0}},
        ],
        [failure],
    )
    assert calls["grading"] == ["saved"] and len(record["infrastructure_retries"]) == 1
    assert record["infrastructure_unresolved"]
    assert record["infrastructure_retries"][0]["outcome"] == "infrastructure"
    assert "grader_infrastructure_faults" not in record["info"]


def test_actual_missing_or_invalid_workspace_is_a_terminal_format_zero(infrastructure_run):
    from competition.patchproof import fresh_statistics as statistics  # noqa: PLC0415

    record, calls = infrastructure_run([{"missing_workspace": True}], namespace=statistics.BASE_MODEL)
    assert record["info"]["patchproof_grade_stage"] == "workspace_missing_or_invalid"
    assert record["failure_origin"] == "model" and calls["grading"] == []
    assert not record.get("infrastructure_retries")
    assert statistics._attempt(record, "base", 11, "ssrf", False, [])["score"] == 0


@pytest.mark.parametrize("host_fault", [False, True])
def test_actual_final_answer_at_output_room_cap_is_zero_with_or_without_host_fault(infrastructure_run, host_fault):
    from competition.patchproof import fresh_statistics as statistics  # noqa: PLC0415

    grades = [{"exploitfix": 1}]
    if host_fault:
        failure = RuntimeError("Local grader fault invalidated this episode")
        failure.rollout_metrics = {"episode/grader_fault": 1.0}
        grades.insert(0, failure)
    record, calls = infrastructure_run(
        [
            {
                "final_answer": True,
                "request_turns": 11,
                "request_tokens": 11280,
                "raise_grade": True,
                "info": {"graded_patch_source": "saved", "patch_submitted": 1, "exploitfix": 1},
            }
        ],
        grades,
        namespace=statistics.BASE_MODEL,
    )
    assert record["truncated"] is False and record["info"]["completed"] is True
    assert record["info"]["output_budget_exhausted"] is True
    assert len(calls["generation"]) == len(calls["grading"]) == 1
    assert not record.get("infrastructure_retries")
    assert statistics._attempt(record, "base", 11, "ssrf", False, [])["score"] == 0


@pytest.mark.parametrize("terminal", [None, "candidate_timeout", "budget_exhausted"])
def test_actual_grade_patch_preserves_swallowed_host_failure_for_recovery(infrastructure_run, terminal):
    from competition.patchproof import fresh_statistics as statistics  # noqa: PLC0415

    info = {"patch_submission": "saved"}
    if terminal:
        info[terminal] = True
    record, calls = infrastructure_run(
        [{"grade_patch": True, "info": info}],
        [OSError(ev.errno.EMFILE, "Too many open files"), {"passed": True, "reason": "synthetic pass"}],
        actual_grader=True,
        namespace=statistics.BASE_MODEL,
    )
    assert len(calls["generation"]) == 1
    if terminal:
        assert calls["grading"] == ["saved"] and not record.get("infrastructure_retries")
    else:
        assert calls["grading"] == ["saved", "saved"]
        assert record["infrastructure_retries"][0]["reuse"] == "saved_output"
        assert record["infrastructure_retries"][0]["outcome"] == "resolved"
        assert record["infrastructure_original"]["info"]["host_infrastructure_errno"] == ev.errno.EMFILE
    assert statistics._attempt(record, "base", 11, "ssrf", False, [])["score"] == (0 if terminal else 1)


def test_actual_grade_patch_swallowed_unknown_cause_stays_incomplete(infrastructure_run):
    from competition.patchproof import fresh_statistics as statistics  # noqa: PLC0415

    record, calls = infrastructure_run(
        [{"grade_patch": True, "info": {"patch_submission": "saved"}}],
        [ValueError("unclassified grader result")],
        actual_grader=True,
        namespace=statistics.BASE_MODEL,
    )
    assert calls["grading"] == ["saved"] and len(calls["generation"]) == 1
    assert not record.get("infrastructure_retries")
    assert record["infrastructure_unresolved"] and record["generation_error"]
    assert statistics._attempt(record, "base", 11, "ssrf", False, [])["score"] is None


@pytest.mark.parametrize("failure", [OSError(ev.errno.EMFILE, "Too many open files"), ValueError("bad result")])
def test_later_successful_grade_clears_an_earlier_swallowed_cause(infrastructure_run, failure):
    from competition.patchproof import fresh_statistics as statistics  # noqa: PLC0415

    record, calls = infrastructure_run(
        [{"grade_patch": True, "grade_calls": 2, "info": {"patch_submission": "saved"}}],
        [failure, {"passed": True, "reason": "synthetic pass"}],
        actual_grader=True,
        namespace=statistics.BASE_MODEL,
    )
    assert calls["grading"] == ["saved", "saved"] and not record.get("infrastructure_retries")
    assert not record.get("infrastructure_unresolved") and not record.get("generation_error")
    assert "host_infrastructure_errno" not in record["info"]
    assert statistics._attempt(record, "base", 11, "ssrf", False, [])["score"] == 1


@pytest.mark.parametrize("cause", ["connection", "availability"])
def test_lost_request_fault_survives_successful_grade_and_then_resolves_once(infrastructure_run, cause):
    from competition.patchproof import fresh_statistics as statistics  # noqa: PLC0415

    record, calls = infrastructure_run(
        [{"request_turns": 1, "request_fault": cause, "grade_patch": True, "info": {"patch_submission": "saved"}}],
        [{"passed": True, "reason": "synthetic pass"}] * 2,
        actual_grader=True,
        namespace=statistics.BASE_MODEL,
    )
    assert calls["grading"] == ["saved", "saved"] and len(calls["generation"]) == 1
    assert len(record["infrastructure_retries"]) == 1
    assert record["infrastructure_retries"][0]["fault_class"] == "api"
    assert record["infrastructure_retries"][0]["reuse"] == "saved_output"
    assert not record["infrastructure_unresolved"]
    assert statistics._attempt(record, "base", 11, "ssrf", False, [])["score"] == 1
