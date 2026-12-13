"""Exercise evaluation scoring and cloud resource boundaries without GPU allocation."""

import json
import os
import signal
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from competition.infra import run_eval


def arguments(*extra):
    return run_eval.parse_args(
        [
            "--provider",
            "hf",
            "--ref",
            "work",
            "--dataset",
            "owner/dataset",
            "--max-usd",
            "20",
            "--bucket",
            "owner/runs-bucket",
            *extra,
        ]
    )


@pytest.mark.parametrize(
    "extra",
    [
        ["--seeds", "1", "1", "3"],
        ["--seeds", "-1", "2", "3"],
        ["--seeds", "1", "2", "3", "4"],
        ["--timeout-seconds", "600"],
        ["--wave-size", "0"],
        ["--evaluator-cpu", "16"],
        ["--max-usd", "nan"],
        ["--gpu", "H100"],
        ["--adapter", "./adapter"],
    ],
)
def test_invalid_request_is_rejected_before_cloud_access(extra):
    with pytest.raises(SystemExit):
        arguments(*extra)


def test_broken_ref_and_uncommitted_dataset_fail_before_launch(monkeypatch):
    monkeypatch.setattr(
        run_eval,
        "read_ref_file",
        Mock(
            return_value="""
def parse_args():
    return Path('dataset')
"""
        ),
    )
    with pytest.raises(ValueError, match="module-level pathlib import"):
        run_eval.validate_ref("sha", "owner/dataset")
    read = Mock(
        side_effect=["from pathlib import Path\ndef parse_args(): return Path('dataset')", OSError("not in ref")]
    )
    monkeypatch.setattr(run_eval, "read_ref_file", read)
    with pytest.raises(OSError, match="not in ref"):
        run_eval.validate_ref("sha", "generated/sealed.jsonl")


ROWS = [
    {"task_id": "p1", "family": "pq_kem_rsa", "metric": "pq"},
    {"task_id": "p2", "family": "pq_kem_rsa", "metric": "pq"},
    {"task_id": "e1", "family": "sql_injection", "metric": "exploitfix"},
    {"task_id": "e2", "family": "sql_injection", "metric": "exploitfix"},
    {"task_id": "e3", "family": "ssrf", "metric": "exploitfix"},
]


def episode(task_id, **info):
    return {"type": "episode", "id": task_id, "reward": 1.15, "info": info}


def test_scores_use_each_metric_denominator_and_count_per_family():
    episodes = [
        {"type": "run_header"},
        episode("p1", pq_ready=1, exploitfix=1),
        episode("p2", pq_ready=0, exploitfix=1),
        episode("e1", exploitfix=1, pq_ready=1),
        episode("e2", exploitfix=1),
        episode("e3", exploitfix=0),
    ]
    result = run_eval.summarize_seed(episodes, ROWS, 42)
    assert result["ExploitFix@1"] == 2 / 3
    assert result["PQ-Ready@1"] == 1 / 2
    assert result["counts"] == {"pq": [1, 2], "exploitfix": [2, 3]}
    assert result["families"] == {
        "pq_kem_rsa": {"metric": "pq", "passed": 1, "total": 2},
        "sql_injection": {"metric": "exploitfix", "passed": 2, "total": 2},
        "ssrf": {"metric": "exploitfix", "passed": 0, "total": 1},
    }
    assert (result["items_planned"], result["items_scored"], result["generation_errors"]) == (5, 5, 0)


def test_unscored_items_and_lost_generations_are_counted_not_scored():
    episodes = [episode("e1", exploitfix=1), {"type": "episode", "id": "e2", "generation_error": "endpoint failed"}]
    result = run_eval.summarize_seed(episodes, ROWS, 42)
    assert result["counts"] == {"pq": [0, 0], "exploitfix": [1, 1]}
    assert result["PQ-Ready@1"] is None
    assert (result["items_planned"], result["items_scored"], result["generation_errors"]) == (5, 1, 1)


@pytest.mark.parametrize("info", [{"exploitfix": 0.5}, {"exploitfix": None}, {"exploitfix": 2}])
def test_invalid_objective_never_becomes_a_quality_score(info):
    with pytest.raises(ValueError, match="Invalid objective"):
        run_eval.summarize_seed([episode("e1", **info)], ROWS, 42)


def test_unplanned_repeated_or_missing_episodes_are_rejected():
    with pytest.raises(ValueError, match="unplanned or already scored"):
        run_eval.summarize_seed([episode("x9", exploitfix=1)], ROWS, 42)
    with pytest.raises(ValueError, match="unplanned or already scored"):
        run_eval.summarize_seed([episode("e1", exploitfix=1), episode("e1", exploitfix=0)], ROWS, 42)
    with pytest.raises(ValueError, match="scored no items"):
        run_eval.summarize_seed([], ROWS, 42)


def test_three_seed_worker_calls_real_wrapper_contract_and_collects_one_json(tmp_path, monkeypatch):
    """Execute the generated controller with a fake model boundary and real output files."""
    args = arguments()
    dataset = [
        {"prompt": "a", "task_id": "a", "family": "sql_injection", "metric": "exploitfix"},
        {"prompt": "b", "task_id": "b", "family": "pq_kem_rsa", "metric": "pq"},
    ]
    loading = ModuleType("halo.data.sources.loading")
    loading.load_dataset_split = Mock(return_value=dataset)
    monkeypatch.setitem(sys.modules, "halo.data.sources.loading", loading)
    monkeypatch.setattr(run_eval, "remote_setup", lambda _: "import os\nfrom pathlib import Path\n")
    response = Mock()
    response.__enter__ = Mock(return_value=SimpleNamespace(status=200))
    response.__exit__ = Mock(return_value=False)
    opener = Mock()
    opener.open.return_value = response
    monkeypatch.setattr("urllib.request.build_opener", Mock(return_value=opener))
    commands = []

    def evaluate(command, check):
        assert check is True
        assert command[1:3] == ["-m", "competition.patchproof.eval_patchproof"]
        assert command[command.index("--num_samples") + 1] == "1"
        assert command[command.index("--base_url") + 1] == "http://server:8000/v1"
        assert "--full" in command and "--extra" not in command
        assert command[command.index("--wave_size") + 1] == "32"
        assert command[command.index("--time_budget") + 1] == str((1800 - run_eval.STARTUP_RESERVE_S) // 3)
        assert "HF_TOKEN" not in os.environ
        output = Path(command[command.index("--output_dir") + 1])
        output.mkdir()
        output.joinpath("trajectories.jsonl").write_text(
            json.dumps(episode("a", exploitfix=1)) + "\n" + json.dumps(episode("b", pq_ready=0)) + "\n"
        )
        commands.append(command)

    monkeypatch.setattr("subprocess.run", evaluate)
    monkeypatch.setenv("HF_TOKEN", "test-credential")
    code = run_eval.evaluator_code(args, "source.tar", repr("http://server:8000/v1"), str(tmp_path))
    compile(code, "eval-worker", "exec")
    exec(code, {})
    output = json.loads(tmp_path.joinpath("results.json").read_text())
    assert len(commands) == 3
    assert [row["seed"] for row in output["seeds"]] == args.seeds
    assert all(row["ExploitFix@1"] == 1 and row["PQ-Ready@1"] == 0 for row in output["seeds"])
    assert output["seeds"][0]["families"]["sql_injection"] == {"metric": "exploitfix", "passed": 1, "total": 1}


def hf_api(monkeypatch):
    api = Mock()
    api.list_jobs_hardware.return_value = [
        SimpleNamespace(name="h200", unit_label="minute", unit_cost_usd=0.1),
        SimpleNamespace(name="cpu-basic", unit_label="minute", unit_cost_usd=0.01),
    ]
    api.bucket_info.return_value = SimpleNamespace(private=True)
    api.run_job.side_effect = [SimpleNamespace(id="gpu", url="gpu-url"), SimpleNamespace(id="cpu", url="cpu-url")]
    api.fetch_job_logs.return_value = []
    monkeypatch.setattr(run_eval, "HfApi", Mock(return_value=api))
    monkeypatch.setattr(run_eval.huggingface_hub, "__version__", "2.6.0")
    monkeypatch.setattr(run_eval, "project_secret", lambda _: "test-credential")
    return api


def test_hf_budget_covers_cpu_and_gpu_and_refuses_before_upload(tmp_path, monkeypatch):
    api = hf_api(monkeypatch)
    with pytest.raises(ValueError, match="exceeds --max-usd"):
        run_eval.run_hf(arguments("--max-usd", "3.1"), "sha", b"archive", tmp_path, {})
    api.run_job.assert_not_called()
    api.batch_bucket_files.assert_not_called()


def test_hf_second_job_creation_failure_still_cancels_gpu_and_preserves_redacted_logs(tmp_path, monkeypatch):
    api = hf_api(monkeypatch)
    api.run_job.side_effect = [SimpleNamespace(id="gpu", url="gpu-url"), RuntimeError("failed cpu creation")]
    api.inspect_job.return_value = SimpleNamespace(status=SimpleNamespace(stage="CANCELED"))
    api.fetch_job_logs.return_value = ["credential test-credential"]
    record = {}
    with pytest.raises(RuntimeError, match="failed cpu creation"):
        run_eval.run_hf(arguments(), "sha", b"clean archive", tmp_path, record)
    api.cancel_job.assert_called_once_with(job_id="gpu")
    assert record["jobs"][0]["after_cancel"] == "CANCELED"
    assert "test-credential" not in tmp_path.joinpath("server.txt").read_text()
    assert api.batch_bucket_files.call_args.kwargs == {"delete": [f"{tmp_path.name}/inputs/source.tar"]}


def test_hf_cleanup_attempts_every_job_and_refuses_pending_cancellation():
    api = Mock()
    api.cancel_job.side_effect = [OSError("offline"), None]
    api.inspect_job.return_value = SimpleNamespace(status=SimpleNamespace(stage="RUNNING"))
    errors = run_eval.cancel_hf(api, [{"id": "gpu"}, {"id": "cpu"}])
    assert len(errors) == 2
    assert api.cancel_job.call_count == 2


def test_hf_starting_state_and_token_free_evaluator_complete_successfully(tmp_path, monkeypatch):
    api = hf_api(monkeypatch)
    args = arguments()
    states = ["STARTING", "SCHEDULING", "RUNNING", "COMPLETED", "CANCELED", "COMPLETED"]
    api.inspect_job.side_effect = [SimpleNamespace(status=SimpleNamespace(stage=stage)) for stage in states]
    result = {"seeds": [{"seed": seed} for seed in args.seeds]}
    api.fetch_job_logs.side_effect = [[], [run_eval.RESULT_MARKER + json.dumps(result)]]
    monkeypatch.setattr(run_eval.time, "sleep", Mock())
    record = {}
    run_eval.run_hf(args, "sha", b"clean archive", tmp_path, record)
    assert record["result"] == result
    assert api.run_job.call_args_list[0].kwargs["secrets"] == {"HF_TOKEN": "test-credential"}
    assert api.run_job.call_args_list[1].kwargs["secrets"] is None


def test_modal_budget_refuses_before_app_or_secret_creation(tmp_path, monkeypatch):
    app = Mock()
    monkeypatch.setattr(run_eval.modal, "App", app)
    with pytest.raises(ValueError, match="exceeds --max-usd"):
        run_eval.run_modal(arguments("--provider", "modal", "--max-usd", "1"), b"archive", tmp_path, {})
    app.assert_not_called()


def test_modal_ceiling_covers_combined_gpu_timeout(tmp_path):
    args = arguments("--provider", "modal", "--max-usd", "100", "--dry-run")
    record = {}
    run_eval.run_modal(args, b"archive", tmp_path, record)
    rate = run_eval.modal_hourly_price(args.gpu, cpu=20, memory_gib=112)
    assert record["compute_ceiling_usd"] >= rate * (args.timeout_seconds + run_eval.SERVER_MARGIN_S) / 3600


def test_combined_worker_failed_preflight_never_starts_model(tmp_path, monkeypatch):
    real_path = Path

    def paths(*parts):
        if str(parts[0]).startswith(("/inputs", "/outputs")):
            return tmp_path.joinpath(str(parts[0]).lstrip("/"), *parts[1:])
        return real_path(*parts)

    monkeypatch.setattr(run_eval, "Path", paths)
    preflight = Mock(returncode=1)
    preflight.poll.return_value = 1
    launch = Mock(return_value=preflight)
    monkeypatch.setattr(run_eval.subprocess, "Popen", launch)
    volume = Mock()
    with pytest.raises(run_eval.subprocess.CalledProcessError):
        run_eval.combined_worker("probe", "download", "eval", b"archive", volume, Mock(), "/outputs/test")
    assert launch.call_count == 1
    assert launch.call_args.args[0][-1] == "probe"
    volume.reload.assert_called_once()
    volume.commit.assert_called_once()


def test_partial_or_duplicate_marker_cannot_be_published():
    complete = run_eval.RESULT_MARKER + json.dumps({"seeds": [{"seed": seed} for seed in (1, 2, 3)]})
    assert len(run_eval.parse_result(complete, [1, 2, 3])["seeds"]) == 3
    for output in ("", complete + "\n" + complete):
        with pytest.raises(ValueError):
            run_eval.parse_result(output, [1, 2, 3])


def test_server_adapter_command_and_remote_sources_compile():
    args = arguments("--adapter", "owner/adapter")
    command = run_eval.server_args(args)
    assert command[command.index("--tensor-parallel-size") + 1] == "1"
    assert "--enable-lora" in command
    adapter = json.loads(command[command.index("--lora-modules") + 1])
    assert adapter["path"] == "/tmp/patchproof-adapter"
    compile(run_eval.server_code(args, "/inputs/source.tar"), "server", "exec")


def test_unsubmitted_episode_counts_as_zero_without_using_shaped_tool_reward():
    record = {"type": "episode", "id": "p1", "reward": 0.4, "info": {}}
    assert run_eval.summarize_seed([record], ROWS, 42)["PQ-Ready@1"] == 0


def test_one_seed_and_larger_modal_evaluator_are_accepted_and_priced(tmp_path, monkeypatch):
    args = run_eval.parse_args(
        [
            "--provider",
            "modal",
            "--ref",
            "work",
            "--dataset",
            "d.jsonl",
            "--max-usd",
            "20",
            "--seeds",
            "7",
            "--evaluator-cpu",
            "16",
            "--dry-run",
        ]
    )
    assert args.seeds == [7]
    small = {}
    run_eval.run_modal(
        run_eval.parse_args(
            ["--provider", "modal", "--ref", "work", "--dataset", "d.jsonl", "--max-usd", "20", "--dry-run"]
        ),
        b"",
        tmp_path,
        small,
    )
    large = {}
    run_eval.run_modal(args, b"", tmp_path, large)
    assert large["compute_ceiling_usd"] == small["compute_ceiling_usd"]


def test_adapter_base_layers_and_sink_provenance_are_enforced():
    config = {
        "peft_type": "LORA",
        "r": 64,
        "target_modules": ["q_proj", "o_proj"],
        "base_model_name_or_path": "owner/base",
    }
    run_eval.validate_adapter(config, {"gpt_oss_attention_sinks": "live"}, "owner/base", "gpt_oss")
    for provenance in ({}, {"reset_sinks": True}, {"gpt_oss_attention_sinks": "neutralized"}):
        with pytest.raises(ValueError, match="sink"):
            run_eval.validate_adapter(config, provenance, "owner/base", "gpt_oss")
    with pytest.raises(ValueError, match="match --model"):
        run_eval.validate_adapter(config, {"reset_sinks": False}, "other/base", "gpt_oss")
    mlp = {**config, "target_modules": ["q_proj", "gate_proj", "up_proj", "down_proj"]}
    run_eval.validate_adapter(mlp, {}, "owner/base", "qwen3")
    with pytest.raises(ValueError, match="supported linear"):
        run_eval.validate_adapter(mlp, {"reset_sinks": False}, "owner/base", "gpt_oss")


def test_adapter_revision_is_pinned_before_launch(tmp_path, monkeypatch):
    args = arguments("--adapter", "owner/adapter")
    files = {
        "adapter_config.json": {
            "peft_type": "LORA",
            "r": 8,
            "target_modules": ["q_proj"],
            "base_model_name_or_path": args.model,
        },
        "config.json": {"model_type": "gpt_oss"},
        "training_provenance.json": {"reset_sinks": False},
    }
    for name, data in files.items():
        tmp_path.joinpath(name).write_text(json.dumps(data))
    api = Mock()
    api.model_info.return_value = SimpleNamespace(
        sha="a" * 40, siblings=[SimpleNamespace(rfilename=name) for name in files]
    )
    monkeypatch.setattr(run_eval, "HfApi", Mock(return_value=api))
    download = Mock(side_effect=lambda repo, filename, **kwargs: str(tmp_path / filename))
    monkeypatch.setattr(run_eval, "hf_hub_download", download)
    monkeypatch.setattr(run_eval, "project_secret", lambda _: "test-credential")
    run_eval.resolve_adapter(args)
    assert args.adapter_revision == "a" * 40
    assert all(
        call.kwargs["revision"] == "a" * 40 for call in download.call_args_list if call.args[0] == "owner/adapter"
    )


def test_sigterm_runs_provider_cleanup_and_restores_previous_handler(tmp_path, monkeypatch):
    previous = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(run_eval, "load_ref", Mock(return_value=("sha", b"archive")))
    monkeypatch.setattr(run_eval, "validate_ref", Mock())
    monkeypatch.setattr(run_eval, "validate_dataset", Mock())
    monkeypatch.setattr(run_eval, "new_run", Mock(return_value=(tmp_path, {})))
    monkeypatch.setattr(run_eval, "project_secret", lambda _: "test-credential")
    cleaned = []

    def provider(*_args):
        try:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        finally:
            cleaned.append(True)

    monkeypatch.setattr(run_eval, "run_hf", provider)
    with pytest.raises(SystemExit, match="SIGTERM"):
        run_eval.main(
            ["--provider", "hf", "--ref", "work", "--dataset", "owner/data", "--max-usd", "20", "--bucket", "owner/b"]
        )
    assert cleaned == [True]
    assert signal.getsignal(signal.SIGTERM) is previous


def test_hf_provider_requires_an_explicit_bucket(capsys):
    with pytest.raises(SystemExit):
        run_eval.parse_args(["--provider", "hf", "--ref", "work", "--dataset", "owner/data", "--max-usd", "20"])
    assert "--provider hf requires --bucket" in capsys.readouterr().err


def test_hub_eval_dataset_must_be_readable_without_credentials(monkeypatch):
    api = Mock()
    constructor = Mock(return_value=api)
    monkeypatch.setattr(run_eval, "HfApi", constructor)
    run_eval.validate_dataset("owner/dataset")
    constructor.assert_called_once_with(token=False)
    api.dataset_info.assert_called_once_with("owner/dataset")


@pytest.mark.parametrize(
    ("gpu", "scratch", "ram", "error"),
    [
        ("H100, 130000, 140000", 100, 64, "exactly one H200"),
        ("H200, 100000, 140000", 100, 64, "90 percent free"),
        ("H200, 130000, 140000", 99, 64, "100 GiB free scratch"),
        ("H200, 130000, 140000", 100, 63, "64 GiB available host RAM"),
        ("H200, 130000, 140000", 100, 64, None),
    ],
)
def test_server_checks_gpu_scratch_and_ram_before_model_download(monkeypatch, gpu, scratch, ram, error):
    setup = Mock(return_value="")
    monkeypatch.setattr(run_eval, "remote_setup", setup)
    monkeypatch.setattr(run_eval.subprocess, "check_output", Mock(return_value=gpu))
    monkeypatch.setattr("shutil.disk_usage", Mock(return_value=SimpleNamespace(free=scratch * 1024**3)))
    launch = Mock()
    proc = Mock(return_value=SimpleNamespace(read_text=lambda: f"MemAvailable: {ram * 1024**2} kB\n"))
    code = run_eval.server_code(arguments(), "/inputs/source.tar")
    setup.assert_called_once_with("/inputs/source.tar", serving=True)
    environ = {}
    namespace = {"Path": proc, "os": SimpleNamespace(execvp=launch, environ=environ)}
    if error:
        with pytest.raises(RuntimeError, match=error):
            exec(code, namespace)
        launch.assert_not_called()
    else:
        exec(code, namespace)
        launch.assert_called_once()
        assert environ["PYTHONPATH"] == run_eval.SERVER_PYTHONPATH


def test_combined_worker_preflight_precedes_model_and_redacts_persistent_logs(tmp_path, monkeypatch):
    real_path = Path

    def paths(*parts):
        if str(parts[0]).startswith(("/inputs", "/outputs")):
            return tmp_path.joinpath(str(parts[0]).lstrip("/"), *parts[1:])
        return real_path(*parts)

    monkeypatch.setattr(run_eval, "Path", paths)
    monkeypatch.setenv("HF_TOKEN", "test-credential")
    monkeypatch.setattr(run_eval.time, "sleep", Mock())
    monkeypatch.setattr(run_eval.os, "killpg", Mock(), raising=False)
    order = []

    def spawn(command, stdout, **kwargs):
        role = command[-1]
        order.append(role)
        stdout.write(role + " test-credential\n")
        stdout.flush()
        process = Mock(pid=123, returncode=0)
        if role == "preflight":
            process.poll.return_value = 0
        elif role == "server":
            process.poll.side_effect = [None, None]
        else:
            process.poll.side_effect = [None, 0, 0]
        return process

    monkeypatch.setattr(run_eval.subprocess, "Popen", spawn)
    volume, messages = Mock(), Mock()
    result = run_eval.combined_worker(
        "preflight", "server", "evaluator", b"archive", volume, messages, "/outputs/test"
    )
    assert order == ["preflight", "server", "evaluator"]
    assert result["returncode"] == 0 and "test-credential" not in result["logs"]
    assert "[REDACTED]" in tmp_path.joinpath("outputs/test/evaluator.txt").read_text()
    assert "test-credential" not in tmp_path.joinpath("outputs/test/server.txt").read_text()
    assert all("test-credential" not in call.args[0]["value"] for call in messages.put.call_args_list)
    volume.commit.assert_called_once()


def test_modal_uses_one_gpu_function_with_localhost_and_no_private_network(tmp_path, monkeypatch):
    worker = Mock()
    result = {"seeds": [{"seed": seed} for seed in arguments().seeds]}
    worker.spawn.return_value = Mock(object_id="gpu-call")
    worker.spawn.return_value.get.return_value = {"returncode": 0, "logs": run_eval.RESULT_MARKER + json.dumps(result)}
    app = Mock(app_id="app-id")
    app.function.return_value = lambda fn: worker
    app.run.return_value = nullcontext()
    monkeypatch.setattr(run_eval.modal, "App", Mock(return_value=app))
    messages = Mock(get_many=Mock(side_effect=[[], [{"type": "server_log", "value": "tail\n"}]]))
    monkeypatch.setattr(run_eval.modal.Queue, "ephemeral", Mock(return_value=nullcontext(messages)))
    entry = SimpleNamespace(type=run_eval.modal.volume.FileEntryType.FILE, path=f"{tmp_path.name}/server.txt")
    volume = Mock(iterdir=Mock(return_value=[entry]), read_file=Mock(return_value=[b"full\ntail\n"]))
    monkeypatch.setattr(run_eval.modal.Volume, "from_name", Mock(return_value=volume))
    monkeypatch.setattr(run_eval.modal.Secret, "from_dict", Mock())
    monkeypatch.setattr(run_eval, "evaluator_image", Mock())
    monkeypatch.setattr(run_eval, "project_secret", lambda _: "test-credential")
    record = {}
    run_eval.run_modal(arguments("--provider", "modal"), b"archive", tmp_path, record)
    assert app.function.call_count == 1
    resources = app.function.call_args.kwargs
    assert resources["cpu"] == (20, 20)
    assert resources["memory"] == (114688, 114688)
    assert "i6pn" not in resources
    assert record["modal_call_ids"] == ["gpu-call"]
    preflight, server, evaluator = worker.spawn.call_args.args[:3]
    assert "http://127.0.0.1:8000/v1" in evaluator
    assert run_eval.EVAL_PYTHON in evaluator
    assert "build_replay" in preflight
    assert "extractall" not in server and "extractall" not in evaluator
    worker.spawn.return_value.cancel.assert_called_once_with(terminate_containers=True)

    assert tmp_path.joinpath("server.txt").read_text() == "full\ntail\n"


def test_hung_preflight_stops_its_group_without_starting_model(tmp_path, monkeypatch):
    real_path = Path

    def paths(*parts):
        if str(parts[0]).startswith(("/inputs", "/outputs")):
            return tmp_path.joinpath(str(parts[0]).lstrip("/"), *parts[1:])
        return real_path(*parts)

    monkeypatch.setattr(run_eval, "Path", paths)
    preflight = Mock(pid=123)
    preflight.poll.return_value = None
    preflight.wait.side_effect = [
        run_eval.subprocess.TimeoutExpired("probe", 55),
        run_eval.subprocess.TimeoutExpired("probe", 2),
        None,
    ]
    launch = Mock(return_value=preflight)
    monkeypatch.setattr(run_eval.subprocess, "Popen", launch)
    monkeypatch.setattr(run_eval.signal, "SIGKILL", 9, raising=False)
    kill = Mock()
    monkeypatch.setattr(run_eval.os, "killpg", kill, raising=False)
    with pytest.raises(run_eval.subprocess.TimeoutExpired):
        run_eval.combined_worker("probe", "download", "eval", b"archive", Mock(), Mock(), "/outputs/test")
    assert launch.call_count == 1
    assert [call.kwargs.get("timeout") for call in preflight.wait.call_args_list] == [55, 2, None]
    assert kill.call_args_list[0].args == (123, signal.SIGTERM)
    assert kill.call_args_list[1].args == (123, signal.SIGKILL)
