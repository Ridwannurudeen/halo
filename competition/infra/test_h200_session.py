"""Exercise one-session launch safety without contacting Modal or allocating GPUs."""

import ast
import base64
import hashlib
import json
import signal
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from modal._vendor import cloudpickle

from competition.infra import h200_session as session


def arguments(*extra):
    return session.parse_args(["--hf-repo", "owner/zero", *extra])


def test_defaults_and_dependency_selection():
    assert arguments().steps == list(session.DEFAULT_STEPS)
    assert arguments("--steps", "replay,eval_sweep").steps == ["serve", "eval_sweep", "replay", "teardown"]
    assert arguments("--steps", "probe_calibrate").steps == ["serve", "zero_adapter", "probe_calibrate", "teardown"]
    assert arguments("--steps", "teardown").steps == ["teardown"]


@pytest.mark.parametrize(
    "extra",
    [
        ["--steps", "unknown"],
        ["--max-usd", "nan"],
        ["--max-usd", "0"],
        ["--timeout-seconds", "0"],
        ["--seed", "-1"],
        ["--hf-repo", "public path"],
        ["--eval-args=--full"],
        ["--eval-args=--ful"],
        ["--eval-args=--mod other/model"],
        ["--eval-args=--num_sample 3"],
        ["--eval-args=--extra --max_workers=1"],
        ["--eval-args", "'unclosed"],
    ],
)
def test_invalid_arguments_are_refused(extra):
    with pytest.raises(SystemExit):
        arguments(*extra)


def test_zero_adapter_destination_is_required_only_for_steps_using_it():
    with pytest.raises(SystemExit):
        session.parse_args([])
    assert session.parse_args(["--steps", "eval_sweep"]).hf_repo is None


def test_eval_arguments_preserve_quoting_and_future_flags():
    args = arguments("--eval-args", '--time_budget 6000 --request_timeout 600 --extra --label "two words"')
    assert args.eval_args == ["--time_budget", "6000", "--request_timeout", "600", "--extra", "--label", "two words"]


def test_start_cap_refuses_before_archive_or_modal(monkeypatch):
    archive, app = Mock(), Mock()
    monkeypatch.setattr(session, "load_ref", archive)
    monkeypatch.setattr(session.modal, "App", app)
    with pytest.raises(ValueError, match="exceeds --max-usd"):
        session.main(["--hf-repo", "owner/zero", "--max-usd", "0.01"])
    archive.assert_not_called()
    app.assert_not_called()


def test_guard_looks_ahead_to_next_poll_and_teardown():
    assert session.check_cost(100, 36, 2, 1000, now=150) == pytest.approx(0.5)
    with pytest.raises(TimeoutError, match="guard"):
        session.check_cost(100, 36, 1, 1000, now=150)
    with pytest.raises(TimeoutError, match="guard"):
        session.check_cost(100, 1, 100, 60, now=160)


def fake_source(monkeypatch, folder, errors=()):
    monkeypatch.setattr(session, "load_ref", Mock(return_value=("a" * 40, b"archive")))
    monkeypatch.setattr(session, "preflight", Mock(return_value=list(errors)))
    monkeypatch.setattr(session, "REPO", folder)


def test_dry_run_prints_plan_without_modal_or_local_output(tmp_path, monkeypatch, capsys):
    fake_source(monkeypatch, tmp_path, ["missing replay file"])
    app, secret, volume = Mock(), Mock(), Mock()
    monkeypatch.setattr(session.modal, "App", app)
    monkeypatch.setattr(session.modal.Secret, "from_name", secret)
    monkeypatch.setattr(session.modal.Volume, "from_name", volume)
    session.main(["--hf-repo", "owner/zero", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["source_errors"] == ["missing replay file"]
    assert plan["steps"] == list(session.DEFAULT_STEPS)
    assert "--max-num-seqs 64" in plan["launch_line"]
    assert "--enable-lora" in plan["launch_line"]
    assert plan["estimated_max_compute_usd"] < 25
    assert plan["commands"]["eval_sweep"][1][-1] == "64"
    assert plan["commands"]["gate"][1][plan["commands"]["gate"][1].index("--num_examples") + 1] == "408"
    assert list(tmp_path.iterdir()) == []
    for call in (app, secret, volume):
        call.assert_not_called()


def test_dry_run_plans_one_concurrency_32_eval_per_seed(tmp_path, monkeypatch, capsys):
    fake_source(monkeypatch, tmp_path, [])
    monkeypatch.setattr(session.modal, "App", Mock())
    monkeypatch.setattr(session.modal.Secret, "from_name", Mock())
    monkeypatch.setattr(session.modal.Volume, "from_name", Mock())
    session.main(["--steps", "eval_sweep", "--eval-seeds", "5", "6", "--dry-run"])
    commands = json.loads(capsys.readouterr().out)["commands"]["eval_sweep"]
    assert [(c[c.index("--seed") + 1], c[c.index("--output_dir") + 1]) for c in commands] == [
        ("5", "/outputs/eval_sweep/seed-5"),
        ("6", "/outputs/eval_sweep/seed-6"),
    ]


def test_uncommitted_environment_files_refuse_before_modal(tmp_path, monkeypatch):
    fake_source(monkeypatch, tmp_path, ["build_replay.py missing"])
    app = Mock()
    monkeypatch.setattr(session.modal, "App", app)
    with pytest.raises(ValueError, match="builder's files"):
        session.main(["--hf-repo", "owner/zero"])
    app.assert_not_called()


@pytest.mark.parametrize("failure", [None, RuntimeError("bad workload"), KeyboardInterrupt()])
def test_launch_line_recorded_and_session_saved_on_all_exits(tmp_path, monkeypatch, failure):
    fake_source(monkeypatch, tmp_path)
    previous = signal.getsignal(signal.SIGTERM)
    run = Mock(side_effect=failure)
    monkeypatch.setattr(session, "run_modal", run)
    if failure:
        with pytest.raises(type(failure)):
            session.main(["--hf-repo", "owner/zero"])
    else:
        session.main(["--hf-repo", "owner/zero"])
    folder = next((tmp_path / "competition/infra/runs").iterdir())
    record = json.loads((folder / "session.json").read_text())
    assert folder.name.endswith("-aaaaaaaa")
    assert (folder / "launch-line.txt").read_text().strip() == record["launch_line"]
    assert "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True" in record["modal_launch_line"]
    assert "--host 127.0.0.1" in record["modal_launch_line"]
    assert "--host 0.0.0.0" in record["launch_line"]
    assert record["status"] == ("failed" if failure else "completed")
    assert signal.getsignal(signal.SIGTERM) is previous


@pytest.mark.parametrize("paired", [False, True])
def test_remote_sources_compile_and_unpickle_without_competition_package(paired):
    compile(session.server_code(), "server", "exec")
    compile(session.workload_code(arguments(), "/outputs/run"), "workload", "exec")
    payload = base64.b64encode(cloudpickle.dumps(session.worker_functions(paired=paired))).decode()
    code = """
import base64, importlib.abc, sys
from modal._vendor import cloudpickle
class DenyCompetition(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith('competition'):
            raise ImportError('image has no checkout yet')
sys.meta_path.insert(0, DenyCompetition())
workers = cloudpickle.loads(base64.b64decode(sys.argv[1]))
assert len(workers) == 2
assert all(worker.__module__ is None for worker in workers)
"""
    subprocess.run([sys.executable, "-c", code, payload], check=True)


def mock_modal(monkeypatch, outcome=0):
    cpu_call, gpu_call = Mock(object_id="cpu"), Mock(object_id="gpu")
    cpu_call.get.return_value = 0
    gpu_call.get.side_effect = outcome if isinstance(outcome, BaseException) else None
    gpu_call.get.return_value = {"returncode": outcome, "logs": ""}
    cpu, gpu = Mock(), Mock()
    cpu.spawn.return_value, gpu.spawn.return_value = cpu_call, gpu_call
    functions = iter([cpu, gpu])
    app = Mock(app_id="app")
    app.workers = (cpu, gpu)
    app.function.side_effect = lambda **kwargs: lambda worker: next(functions)
    app.run.return_value = nullcontext()
    addresses, handoff = Mock(), Mock()
    addresses.get_many.return_value = []
    monkeypatch.setattr(session.modal, "App", Mock(return_value=app))
    monkeypatch.setattr(
        session.modal.Queue, "ephemeral", Mock(side_effect=[nullcontext(addresses), nullcontext(handoff)])
    )
    monkeypatch.setattr(session.modal.Secret, "from_name", Mock())
    monkeypatch.setattr(session.modal.Image, "from_registry", Mock(return_value=Mock()))
    volume = Mock()
    monkeypatch.setattr(session.modal.Volume, "from_name", Mock(return_value=volume))
    monkeypatch.setattr(session, "collect_outputs", Mock())
    return cpu_call, gpu_call, app, handoff


@pytest.mark.parametrize("outcome", [0, 1, RuntimeError("transport failed"), KeyboardInterrupt()])
def test_teardown_always_cancels_both_containers(tmp_path, monkeypatch, outcome):
    cpu, gpu, app, handoff = mock_modal(monkeypatch, outcome)
    record = {"hourly_compute_usd": 6.8}
    if outcome:
        with pytest.raises(type(outcome) if isinstance(outcome, BaseException) else RuntimeError):
            session.run_modal(arguments(), b"archive", tmp_path, record)
    else:
        session.run_modal(arguments(), b"archive", tmp_path, record)
    for call in (cpu, gpu):
        call.cancel.assert_called_once_with(terminate_containers=True)
    assert record["steps"]["teardown"]["status"] == "completed"
    specs = [call.kwargs for call in app.function.call_args_list]
    assert specs[0].get("gpu") is None and specs[1]["gpu"] == "H200"
    assert all("i6pn" not in spec and spec["retries"] == 0 for spec in specs)
    assert specs[1]["cpu"] == (20, 20)
    assert specs[1]["memory"] == (114688, 114688)
    assert specs[0]["volumes"] == specs[1]["volumes"]
    handoff.put.assert_not_called()


@pytest.mark.parametrize("fresh_paired", [False, True])
def test_mid_run_cost_stop_cleans_every_container(tmp_path, monkeypatch, fresh_paired):
    cpu, gpu, _, _ = mock_modal(monkeypatch)
    monkeypatch.setattr(session, "check_cost", Mock(side_effect=[0, TimeoutError("cost guard")]))
    args = session.parse_args(["--steps", "fresh_paired"]) if fresh_paired else arguments()
    with pytest.raises(TimeoutError, match="cost guard"):
        session.run_modal(args, b"archive", tmp_path, {"hourly_compute_usd": 6.8})
    for call in (cpu, gpu):
        call.cancel.assert_called_once_with(terminate_containers=True)


def test_artifact_download_failure_still_collects_server_logs(tmp_path, monkeypatch):
    mock_modal(monkeypatch)
    monkeypatch.setattr(session, "collect_outputs", Mock(side_effect=OSError("download failed")))
    record = {"hourly_compute_usd": 6.8}
    session.run_modal(arguments(), b"archive", tmp_path, record)
    assert record["artifact_errors"] == ["download: OSError"]
    assert (tmp_path / "server.txt").is_file()


@pytest.mark.parametrize("artifact_error", [False, True])
def test_missing_evidence_cannot_be_reported_as_completed(tmp_path, monkeypatch, artifact_error):
    fake_source(monkeypatch, tmp_path)

    def incomplete_run(args, archive, folder, record):
        record["steps"] = {
            "serve": {"status": "complete"},
            "replay": {"status": "pending" if not artifact_error else "complete"},
        }
        if artifact_error:
            record["artifact_errors"] = ["download: OSError"]

    monkeypatch.setattr(session, "run_modal", incomplete_run)
    session.main(["--steps", "replay"])
    folder = next((tmp_path / "competition/infra/runs").iterdir())
    assert json.loads((folder / "session.json").read_text())["status"] == "partial"


def test_failed_cpu_setup_records_call_id_and_does_not_start_gpu(tmp_path, monkeypatch):
    cpu, gpu, _, handoff = mock_modal(monkeypatch, 1)
    handoff.get.side_effect = session.queue.Empty
    cpu.get.return_value = 1
    record = {"hourly_compute_usd": 6.8}
    with pytest.raises(RuntimeError, match="before server launch"):
        session.run_modal(arguments(), b"archive", tmp_path, record)
    assert record["call_ids"] == ["cpu"]
    cpu.cancel.assert_called_once_with(terminate_containers=True)
    gpu.cancel.assert_not_called()


def test_cleanup_attempts_every_call_if_one_cancel_fails():
    cpu, gpu = Mock(object_id="cpu"), Mock(object_id="gpu")
    gpu.cancel.side_effect = OSError("lost")
    assert session.stop_calls([cpu, gpu]) == ["gpu: OSError"]
    cpu.cancel.assert_called_once_with(terminate_containers=True)


def test_collect_reads_volume_from_host_without_reload(tmp_path):
    volume = Mock()
    volume.iterdir.return_value = [
        SimpleNamespace(path="/run/replay/replay.jsonl", type=session.modal.volume.FileEntryType.FILE)
    ]
    volume.read_file.return_value = [b"one", b"two"]
    session.collect_outputs(volume, "run", tmp_path)
    assert (tmp_path / "replay/replay.jsonl").read_bytes() == b"onetwo"
    volume.reload.assert_not_called()


def test_image_version_and_runtime_lora_are_checked_before_exec():
    source = session.server_code()
    assert source.index("installed.version != '0.32.0'") < source.index("os.execvp")
    assert "/v1/load_lora_adapter" in source
    assert "VLLM_ALLOW_RUNTIME_LORA_UPDATING" in source


@pytest.mark.parametrize("failure", [{"returncode": 17, "logs": ""}, RuntimeError("GPU crashed")])
def test_gpu_failure_aborts_and_cancels_every_call(tmp_path, monkeypatch, failure):
    cpu, gpu, _, _ = mock_modal(monkeypatch)
    gpu.get.side_effect = [failure]
    with pytest.raises(RuntimeError):
        session.run_modal(arguments(), b"archive", tmp_path, {"hourly_compute_usd": 6.8})
    for call in (cpu, gpu):
        call.cancel.assert_called_once_with(terminate_containers=True)


def test_interrupted_cancellation_still_stops_every_call():
    cpu, gpu = Mock(object_id="cpu"), Mock(object_id="gpu")
    gpu.cancel.side_effect = KeyboardInterrupt()
    assert session.stop_calls([cpu, gpu]) == ["gpu: KeyboardInterrupt"]
    cpu.cancel.assert_called_once_with(terminate_containers=True)


def test_start_ceiling_includes_startup_and_cpu_preparation():
    args = arguments()
    assert session.start_ceiling(args) == args.timeout_seconds + 600 + 1500 + session.TEARDOWN_SECONDS


def test_incremental_server_logs_are_appended_in_batches(tmp_path):
    addresses = Mock()
    addresses.get_many.side_effect = [[{"type": "server_log", "value": "first\n"}], []]
    session.drain_server_logs(addresses, tmp_path)
    addresses.get_many.side_effect = [[{"type": "server_log", "value": "second\n"}], []]
    session.drain_server_logs(addresses, tmp_path)
    assert (tmp_path / "server.txt").read_text() == "first\nsecond\n"
    addresses.get.assert_not_called()


@pytest.mark.parametrize("steps,expected", [("eval_sweep", False), ("zero_adapter", True)])
def test_evaluator_and_server_receive_secret_only_for_upload(tmp_path, monkeypatch, steps, expected):
    _, _, app, _ = mock_modal(monkeypatch)
    session.run_modal(arguments("--steps", steps), b"archive", tmp_path, {"hourly_compute_usd": 6.8})
    assert bool(app.function.call_args_list[0].kwargs["secrets"]) is expected
    assert bool(app.function.call_args_list[1].kwargs["secrets"]) is expected
    session.modal.Volume.from_name.assert_called_once_with("halo-h200-sessions", create_if_missing=True, version=2)


@pytest.mark.parametrize("commit_fails", [False, True])
def test_cpu_worker_commits_prepared_before_ready_and_redacts(tmp_path, monkeypatch, commit_fails):
    monkeypatch.setenv("HF_TOKEN", "secret-value")

    def local_path(*parts):
        path = Path(*parts)
        if str(path).replace("\\", "/").startswith("/inputs"):
            return tmp_path / "inputs" / path.name if path.name != "inputs" else tmp_path / "inputs"
        return path

    monkeypatch.setattr(session, "Path", local_path)
    process = Mock(returncode=0)
    process.poll.return_value = 0
    output = tmp_path / "output"

    def spawn(*args, **kwargs):
        kwargs["stdout"].write("secret-value")
        kwargs["stdout"].flush()
        (output / "prepared.json").write_text("{}")
        return process

    monkeypatch.setattr(session.subprocess, "Popen", spawn)
    events = []

    def commit():
        assert (output / "prepared.json").is_file()
        events.append("commit")
        if commit_fails:
            raise OSError("commit failed")

    volume, handoff = Mock(), Mock()
    volume.commit.side_effect = commit
    handoff.put.side_effect = lambda *a, **k: events.append("ready")
    if commit_fails:
        with pytest.raises(OSError, match="commit failed"):
            session.session_worker("code", b"archive", volume, str(output), handoff)
        handoff.put.assert_not_called()
    else:
        assert session.session_worker("code", b"archive", volume, str(output), handoff) == 0
        assert events[:2] == ["commit", "ready"]
        handoff.get.assert_not_called()
    assert "secret-value" not in (output / "evaluator.txt").read_text()


def test_poll_wait_never_exceeds_session_deadline(tmp_path, monkeypatch):
    _, gpu, _, _ = mock_modal(monkeypatch)
    clock = iter([100, 100, 155, 156, 156, 156])
    monkeypatch.setattr(session.time, "monotonic", lambda: next(clock, 156))
    monkeypatch.setattr(session, "check_cost", Mock(return_value=0))
    session.run_modal(arguments("--timeout-seconds", "60"), b"archive", tmp_path, {"hourly_compute_usd": 6.8})
    assert gpu.get.call_args.kwargs["timeout"] <= 5


def test_cleanup_shields_signals_until_record_is_saved(tmp_path, monkeypatch):
    cpu, gpu, _, _ = mock_modal(monkeypatch, KeyboardInterrupt())
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def cancel(**kwargs):
        assert all(signal.getsignal(sig) == signal.SIG_IGN for sig in previous)

    cpu.cancel.side_effect = gpu.cancel.side_effect = cancel
    with pytest.raises(KeyboardInterrupt):
        session.run_modal(arguments(), b"archive", tmp_path, {"hourly_compute_usd": 6.8})
    assert (tmp_path / "session.json").is_file()
    assert all(signal.getsignal(sig) == previous[sig] for sig in previous)


@pytest.mark.parametrize("ready_at,succeeds", [(1700, True), (1801, False)])
def test_host_ready_deadline_allows_startup_and_bounds_setup(tmp_path, monkeypatch, ready_at, succeeds):
    cpu, gpu, app, handoff = mock_modal(monkeypatch)
    clock = [0]
    monkeypatch.setattr(session.time, "monotonic", lambda: clock[0])

    def ready(**kwargs):
        clock[0] += 100
        if clock[0] < ready_at:
            raise session.queue.Empty

    handoff.get.side_effect = ready

    def poll_cpu(**kwargs):
        if clock[0] < ready_at:
            raise TimeoutError
        return 0

    cpu.get.side_effect = poll_cpu
    if succeeds:
        session.run_modal(arguments(), b"archive", tmp_path, {"hourly_compute_usd": 6.8})
        assert app.function.call_count == 2
        assert gpu.cancel.called
    else:
        with pytest.raises(TimeoutError, match="Evaluator not ready"):
            session.run_modal(arguments(), b"archive", tmp_path, {"hourly_compute_usd": 6.8})
        gpu.cancel.assert_not_called()
    cpu.cancel.assert_called_once_with(terminate_containers=True)


def test_cpu_code_only_prepares_and_gpu_code_reads_prepared_locally():
    args = arguments("--steps", "gate")
    cpu = session.workload_code(args, "/outputs/run")
    gpu = session.gpu_workload_code(args, "/outputs/run")
    assert "prepare_workload(" in cpu and "run_workload(" not in cpu[cpu.index("prepare_workload({") :]
    assert "prepared.json" in gpu
    assert "http://127.0.0.1:8000/v1" in gpu
    assert "prepare_workload({" not in gpu
    assert "SERVER_URL" not in cpu + gpu


def test_session_source_has_no_private_network_path():
    source = Path(session.__file__).read_text()
    assert "i6pn" not in source
    assert 'partition="url"' not in source


def test_cpu_periodic_commits_withhold_incomplete_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-value")

    def local_path(*parts):
        path = Path(*parts)
        if str(path).replace("\\", "/").startswith("/inputs"):
            return tmp_path / "inputs" / path.name if path.name != "inputs" else tmp_path / "inputs"
        return path

    monkeypatch.setattr(session, "Path", local_path)
    output = tmp_path / "output"
    process = Mock(returncode=0)
    process.poll.side_effect = [None, 0, 0]
    stream = []

    def spawn(*args, **kwargs):
        stream.append(kwargs["stdout"])
        stream[0].write("secret-")
        stream[0].flush()
        (output / "prepared.json").write_text("{}")
        return process

    def finish_line(_seconds):
        stream[0].write("value\n")
        stream[0].flush()

    monkeypatch.setattr(session.subprocess, "Popen", spawn)
    monkeypatch.setattr(session.time, "sleep", finish_line)
    clock = iter(range(0, 2000, 61))
    monkeypatch.setattr(session.time, "monotonic", lambda: next(clock))
    committed = []
    volume = Mock()
    volume.commit.side_effect = lambda: committed.append((output / "evaluator.txt").read_text())
    assert session.session_worker("code", b"archive", volume, str(output), Mock()) == 0
    assert committed[0] == ""
    assert committed[-1] == "[REDACTED]\n"


def test_downloaded_server_log_does_not_duplicate_queue_tail(tmp_path, monkeypatch):
    mock_modal(monkeypatch)

    def collect(volume, prefix, folder):
        (folder / "server.txt").write_text("authoritative\n")

    monkeypatch.setattr(session, "collect_outputs", collect)

    def drain(messages, folder):
        with (folder / "server.txt").open("a") as stream:
            stream.write("tail\n")

    monkeypatch.setattr(session, "drain_server_logs", drain)
    session.run_modal(arguments(), b"archive", tmp_path, {"hourly_compute_usd": 6.8})
    assert (tmp_path / "server.txt").read_text() == "authoritative\n"


def test_ready_queue_timeout_racing_successful_cpu_exit_still_launches_gpu(tmp_path, monkeypatch):
    cpu, gpu, _, ready = mock_modal(monkeypatch)
    ready.get.side_effect = [session.queue.Empty(), "ready"]
    session.run_modal(arguments(), b"archive", tmp_path, {"hourly_compute_usd": 6.8})
    assert cpu.get.call_count == 2
    gpu.get.assert_called_once()


ADAPTERS = [
    "--volume-adapter",
    "ckpt-400=halo-sft-runs:runs/modal-sft-20261208-050213-d4ddb412/checkpoints/checkpoint-400",
    "--volume-adapter",
    "ckpt-500=halo-sft-runs:runs/modal-sft-20261208-050213-d4ddb412/checkpoints/checkpoint-500",
    "--volume-adapter",
    "ckpt-600=halo-sft-runs:runs/modal-sft-20261208-050213-d4ddb412/checkpoints/checkpoint-600",
]
SWEEP = ["--steps", "serve", "adapter_sweep", "teardown"]


@pytest.mark.parametrize(
    "spec",
    [
        "Bad=halo-sft-runs:runs/a",
        "bad_name=halo-sft-runs:runs/a",
        "=halo-sft-runs:runs/a",
        "base=halo-sft-runs:runs/a",
        "zero=halo-sft-runs:runs/a",
        "a=other-volume:runs/a",
        "a=halo-sft-runs:../runs/a",
        "a=halo-sft-runs:runs/../a",
        "a=halo-sft-runs:/runs/a",
        "a=halo-sft-runs:runs//a",
        "a=halo-sft-runs:",
        "a=halo-sft-runs:runs/a;rm -rf x",
        "a=halo-sft-runs:runs/$(id)",
        "a=halo-sft-runs:runs/a b",
        "a=halo-sft-runs:runs/`id`",
        "a=halo-sft-runs:runs\\a",
        "no-separators",
        "a=halo-sft-runs",
    ],
)
def test_bad_volume_adapter_specs_are_refused(spec):
    with pytest.raises(SystemExit):
        arguments("--volume-adapter", spec)


def test_duplicate_adapter_names_are_refused():
    with pytest.raises(SystemExit):
        arguments("--volume-adapter", "a=halo-sft-runs:x", "--volume-adapter", "a=halo-sft-runs:y")


def test_volume_adapters_parse_in_order_and_sweep_is_opt_in():
    args = arguments(*SWEEP, *ADAPTERS)
    assert [adapter.name for adapter in args.volume_adapters] == ["ckpt-400", "ckpt-500", "ckpt-600"]
    assert args.volume_adapters[0].volume == "halo-sft-runs"
    assert args.steps == ["serve", "adapter_sweep", "teardown"]
    assert "adapter_sweep" not in arguments().steps


def test_timeout_must_cover_the_expected_sweep_session():
    assert session.expected_seconds(arguments(*SWEEP, *ADAPTERS)) == 1500 + 4 * 300
    with pytest.raises(SystemExit):
        arguments(*SWEEP, *ADAPTERS, "--timeout-seconds", "2000")
    arguments(*SWEEP, *ADAPTERS, "--timeout-seconds", "2700")


def test_lora_modules_line_serves_every_adapter_with_the_existing_flags():
    adapters = arguments(*SWEEP, *ADAPTERS).volume_adapters
    argv = session.server_arguments(adapters=adapters)
    index = argv.index("--lora-modules")
    assert argv[index + 1 :] == [f"{a.name}=/tmp/adapters/{a.name}" for a in adapters]
    assert argv[index - 3 : index] == ["--enable-lora", "--max-lora-rank", "64"]
    assert "--lora-modules" not in session.server_arguments()
    assert repr(argv) in session.server_code(adapters=adapters)


def test_server_code_copies_then_validates_before_vllm_starts():
    adapters = arguments(*SWEEP, *ADAPTERS).volume_adapters
    source = session.server_code(adapters=adapters)
    compile(source, "server", "exec")
    assert "def validate_adapter(" in source
    assert (
        "('ckpt-500', 'halo-sft-runs', 'runs/modal-sft-20261208-050213-d4ddb412/checkpoints/checkpoint-500')" in source
    )
    assert "'/adapter-volumes'" in source and "'/tmp/adapters'" in source
    assert "validate_adapter(config, provenance, 'unsloth/gpt-oss-20b-BF16', 'gpt_oss')" in source
    assert (
        source.index("shutil.copytree")
        < source.index("validate_adapter(config, provenance, 'unsloth")
        < source.index("os.execvp")
    )
    assert "adapter_model.safetensors" in source and "symlink" in source
    assert session.server_code() == session.server_code(adapters=())
    assert "copytree" not in session.server_code()


def run_staging(tmp_path, monkeypatch, provenance):
    """Execute the generated staging code against a fake volume mount, with run_eval's own validator."""
    root = tmp_path / "mount" / "halo-sft-runs" / "runs" / "ck"
    root.mkdir(parents=True)
    (root / "adapter_model.safetensors").write_bytes(b"x")
    (root / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "target_modules": ["q_proj", "v_proj"],
                "r": 8,
                "base_model_name_or_path": session.MODEL,
            }
        )
    )
    if provenance is not None:
        (root / "training_provenance.json").write_text(json.dumps(provenance))
    code = session.adapter_staging_code([session.VolumeAdapter("ck", "halo-sft-runs", "runs/ck")])
    code = code.replace("/adapter-volumes", (tmp_path / "mount").as_posix()).replace(
        "/tmp/adapters", (tmp_path / "adapters").as_posix()
    )
    namespace = {"Path": Path}
    exec(code, namespace)
    return tmp_path / "adapters" / "ck"


def test_staging_copies_and_accepts_live_sink_provenance(tmp_path, monkeypatch):
    target = run_staging(tmp_path, monkeypatch, {"reset_sinks": False, "gpt_oss_attention_sinks": "live"})
    assert (target / "adapter_model.safetensors").is_file()


@pytest.mark.parametrize("provenance", [None, {}, {"reset_sinks": True}, {"gpt_oss_attention_sinks": "trainable"}])
def test_staging_fails_closed_without_live_sink_provenance(tmp_path, monkeypatch, provenance):
    with pytest.raises(ValueError, match="attention sinks|provenance"):
        run_staging(tmp_path, monkeypatch, provenance)


def test_staging_refuses_a_path_that_escapes_the_volume(tmp_path):
    (tmp_path / "mount" / "halo-sft-runs").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    code = session.adapter_staging_code([session.VolumeAdapter("ck", "halo-sft-runs", "runs/ck")])
    code = code.replace("/adapter-volumes", (tmp_path / "mount").as_posix())
    with pytest.raises(RuntimeError, match="inside its volume"):
        exec(code, {"Path": Path})


def test_volumes_are_mounted_read_only_on_the_server_only(tmp_path, monkeypatch):
    _, _, app, _ = mock_modal(monkeypatch)
    mounted = Mock()
    session.modal.Volume.from_name.side_effect = lambda name, **kwargs: mounted if name == "halo-sft-runs" else Mock()
    session.run_modal(arguments(*SWEEP, *ADAPTERS), b"archive", tmp_path, {"hourly_compute_usd": 6.8})
    cpu_spec, gpu_spec = (call.kwargs for call in app.function.call_args_list)
    assert gpu_spec["volumes"]["/adapter-volumes/halo-sft-runs"] is mounted.read_only.return_value
    assert list(cpu_spec["volumes"]) == ["/outputs"]
    session.modal.Volume.from_name.assert_any_call("halo-sft-runs")
    assert mounted.read_only.call_count == 1
    assert not any(call.kwargs.get("create_if_missing") for call in session.modal.Volume.from_name.call_args_list[1:])


def test_adapter_sweep_commands_are_per_model_on_advisory_never_sealed(monkeypatch):
    args = arguments(*SWEEP, *ADAPTERS)
    plan = session.command_plan(args, "a" * 40)["adapter_sweep"]
    assert list(plan) == ["base", "ckpt-400", "ckpt-500", "ckpt-600"]
    for name, entry in plan.items():
        argv = entry["eval"]
        assert argv[0] == "python"
        assert argv[argv.index("--model") + 1] == session.MODEL
        assert argv[argv.index("--dataset") + 1] == "competition/patchproof/data/advisory.jsonl"
        assert argv[argv.index("--num_examples") + 1] == "55"
        assert argv[argv.index("--seed") + 1] == str(args.seed)
        assert ("--served_name" in argv) == (name != "base")
        if name != "base":
            assert argv[argv.index("--served_name") + 1] == name
        assert argv[argv.index("--output_dir") + 1] == f"/outputs/adapter_sweep/{name}/eval"
        assert "--full" in argv and "replay" not in entry
        assert not any("sealed" in token for token in argv)
    assert "sealed" not in json.dumps(plan)
    assert "sealed.jsonl" not in Path(session.h200_workload.__file__).read_text().split("def eval_command")[0]


def test_replay_slice_runs_per_model_only_when_requested():
    args = arguments("--steps", "adapter_sweep,replay", *ADAPTERS)
    plan = session.command_plan(args, "a" * 40)["adapter_sweep"]
    models = [command[command.index("--model") + 1] for command in plan["ckpt-500"]["replay"]]
    assert models == ["ckpt-500"]
    base = plan["base"]["replay"][0]
    assert base[base.index("--model") + 1] == session.MODEL
    assert base[base.index("--total") + 1] == str(session.h200_workload.REGRESSION_TOTAL)
    assert base[base.index("--output") + 1] == "/outputs/adapter_sweep/base/replay/regression.jsonl"
    assert "replay" not in session.command_plan(arguments(*SWEEP, *ADAPTERS), "a" * 40)["adapter_sweep"]["base"]


def test_preflight_requires_the_advisory_split_in_the_archive(monkeypatch):
    seen = []
    monkeypatch.setattr(session.subprocess, "run", Mock())
    monkeypatch.setattr(session, "read_ref_file", lambda sha, path: seen.append(path) or "")
    session.preflight("sha", ["adapter_sweep"])
    assert session.h200_workload.ADVISORY_DATASET in seen


def test_dry_run_reports_wall_estimate_and_ceiling(tmp_path, monkeypatch, capsys):
    fake_source(monkeypatch, tmp_path)
    session.main([*SWEEP, *ADAPTERS, "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["steps"] == ["serve", "adapter_sweep", "teardown"]
    assert plan["estimated_wall_seconds"] == 2700
    assert plan["estimated_expected_compute_usd"] < plan["estimated_max_compute_usd"]
    assert "--lora-modules ckpt-400=/tmp/adapters/ckpt-400" in plan["modal_launch_line"]
    assert "--lora-modules" not in plan["launch_line"]
    assert [entry["name"] for entry in plan["volume_adapters"]] == ["ckpt-400", "ckpt-500", "ckpt-600"]


def test_sweep_dataset_defaults_to_advisory_and_offers_only_two_choices():
    assert arguments(*SWEEP, *ADAPTERS).sweep_dataset == "advisory"
    assert arguments(*SWEEP, "--sweep-dataset", "train-pq").sweep_dataset == "train-pq"
    for choice in ("sealed", "headroom", "competition/patchproof/data/sealed.jsonl", "Advisory"):
        with pytest.raises(SystemExit):
            arguments(*SWEEP, "--sweep-dataset", choice)
    options = session.workload_options(arguments(*SWEEP, "--sweep-dataset", "train-pq"))
    assert options["sweep_dataset"] == "train-pq"


def test_train_pq_plan_sets_dataset_and_num_examples_from_the_ref_row_count(monkeypatch):
    monkeypatch.setattr(session, "read_ref_file", lambda sha, path: '{"a": 1}\n' * 7 if "train-pq" in path else "")
    plan = session.command_plan(arguments(*SWEEP, "--sweep-dataset", "train-pq", *ADAPTERS), "a" * 40)["adapter_sweep"]
    for entry in plan.values():
        argv = entry["eval"]
        assert argv[argv.index("--dataset") + 1] == "competition/patchproof/data/train-pq.jsonl"
        assert argv[argv.index("--num_examples") + 1] == "7"
        assert "sealed" not in " ".join(argv) and "headroom" not in " ".join(argv)


def test_timeout_covers_the_regression_slice_per_model():
    plain = arguments(*SWEEP, *ADAPTERS)
    with_replay = arguments("--steps", "serve", "adapter_sweep", "replay", "teardown", *ADAPTERS)
    models = 1 + len(plain.volume_adapters)
    assert (
        session.expected_seconds(with_replay) - session.expected_seconds(plain) == models * session.REGRESSION_SECONDS
    )
    with pytest.raises(SystemExit):
        arguments("--steps", "adapter_sweep", "replay", *ADAPTERS[2:], "--timeout-seconds", "2700")
    arguments("--steps", "adapter_sweep", "replay", *ADAPTERS[2:], "--timeout-seconds", "2760")


def test_dry_run_for_train_pq_gate_reports_the_dataset_and_estimate(tmp_path, monkeypatch, capsys):
    fake_source(monkeypatch, tmp_path)
    session.main(
        [
            "--steps",
            "serve",
            "adapter_sweep",
            "replay",
            "teardown",
            "--sweep-dataset",
            "train-pq",
            *ADAPTERS[2:],
            "--dry-run",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["sweep_dataset"] == "train-pq"
    assert plan["estimated_wall_seconds"] == 1500 + 3 * (300 + 120)


MERGED = "gudman1/patchproof-gptoss20b-sft600-merged"
BUCKET_PATH = "task05/grpo-20261209-abcd1234/checkpoints/checkpoint-10"


def adapter_files(base, provenance=None):
    config = {"peft_type": "LORA", "target_modules": ["q_proj", "v_proj"], "r": 32, "base_model_name_or_path": base}
    files = {"adapter_model.safetensors": b"x", "adapter_config.json": json.dumps(config).encode()}
    if provenance is not None:
        files["training_provenance.json"] = json.dumps(provenance).encode()
    return files


LIVE = {"reset_sinks": False, "gpt_oss_attention_sinks": "live"}


class FakeApi:
    """A stand-in for huggingface_hub.HfApi inside the generated staging code."""

    private = True
    sha = "c" * 40
    files = adapter_files(MERGED, LIVE)
    calls = []

    def __init__(self, token=None):
        assert token == "hf-test-token"

    def model_info(self, repo, revision=None):
        self.calls.append(("model_info", repo, revision))
        return SimpleNamespace(private=self.private, sha=self.sha)

    def bucket_info(self, bucket):
        self.calls.append(("bucket_info", bucket))
        return SimpleNamespace(private=self.private)

    def list_bucket_tree(self, bucket, prefix=None, recursive=None):
        self.calls.append(("list_bucket_tree", bucket, prefix, recursive))
        entries = [SimpleNamespace(path=prefix + name, type="file") for name in self.files]
        entries.append(SimpleNamespace(path=prefix + "optimizer.pt", type="file"))
        entries.append(SimpleNamespace(path=prefix + "rng", type="directory"))
        return entries

    def download_bucket_files(self, bucket, pairs):
        self.calls.append(("download", bucket, sorted(Path(target).name for _, target in pairs)))
        for item, target in pairs:
            Path(target).write_bytes(self.files[Path(item.path).name])


def fake_hub(monkeypatch, **overrides):
    api = type("Api", (FakeApi,), {"calls": [], **overrides})

    def snapshot_download(repo, revision=None, local_dir=None, token=None):
        api.calls.append(("snapshot_download", repo, revision))
        for name, data in api.files.items():
            Path(local_dir, name).parent.mkdir(parents=True, exist_ok=True)
            Path(local_dir, name).write_bytes(data)

    monkeypatch.setenv("HF_TOKEN", "hf-test-token")
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(HfApi=api, snapshot_download=snapshot_download)
    )
    return api


def stage(tmp_path, adapters, base_model=session.MODEL):
    code = session.adapter_staging_code(adapters, base_model)
    code = code.replace("/tmp/adapters", (tmp_path / "adapters").as_posix())
    exec(code, {"Path": Path})
    return tmp_path / "adapters"


@pytest.mark.parametrize(
    "spec",
    [
        "Bad=owner/repo",
        "ok=owner",
        "ok=owner/repo@",
        "ok=owner/repo@../x",
        "ok=owner/../repo",
        "ok=/repo",
        "ok=owner/repo name",
        "ok=owner/repo;id",
        "base=owner/repo",
        "zero=owner/repo",
    ],
)
def test_bad_hub_adapter_specs_are_refused(spec):
    with pytest.raises(SystemExit):
        arguments("--hub-adapter", spec)


@pytest.mark.parametrize(
    "spec",
    [
        "Bad=owner/bucket:runs/a",
        "ok=owner/bucket",
        "ok=owner:runs/a",
        "ok=owner/bucket:",
        "ok=owner/bucket:/runs/a",
        "ok=owner/bucket:runs/../a",
        "ok=owner/bucket:runs//a",
        "ok=owner/bucket:runs/a b",
        "ok=owner/bucket:runs/$(id)",
        "base=owner/bucket:runs/a",
    ],
)
def test_bad_bucket_adapter_specs_are_refused(spec):
    with pytest.raises(SystemExit):
        arguments("--bucket-adapter", spec)


def test_hub_and_bucket_adapters_parse_and_join_the_sweep():
    args = arguments(
        *SWEEP,
        "--hub-adapter",
        f"sft={MERGED}@main",
        "--hub-adapter",
        "pinned=owner/lora",
        "--bucket-adapter",
        f"grpo-10=owner/runs-bucket:{BUCKET_PATH}",
    )
    assert args.hub_adapters == [
        session.HubAdapter("sft", MERGED, "main"),
        session.HubAdapter("pinned", "owner/lora", None),
    ]
    assert args.bucket_adapters == [session.BucketAdapter("grpo-10", "owner/runs-bucket", BUCKET_PATH)]
    assert [a.name for a in session.sweep_adapters(args)] == ["sft", "pinned", "grpo-10"]
    assert session.expected_seconds(args) == 1500 + 4 * 300
    plan = session.command_plan(args, "a" * 40)["adapter_sweep"]
    assert list(plan) == ["base", "sft", "pinned", "grpo-10"]
    argv = session.server_arguments(adapters=session.sweep_adapters(args))
    assert argv[argv.index("--lora-modules") + 1 :] == [f"{n}=/tmp/adapters/{n}" for n in ("sft", "pinned", "grpo-10")]


def test_adapter_names_must_be_unique_across_every_kind():
    with pytest.raises(SystemExit):
        arguments("--volume-adapter", "a=halo-sft-runs:x", "--hub-adapter", "a=owner/repo")
    with pytest.raises(SystemExit):
        arguments("--hub-adapter", "a=owner/repo", "--bucket-adapter", "a=owner/bucket:x")


def test_base_model_defaults_to_the_public_checkpoint_and_must_be_a_hub_id():
    assert arguments().base_model == session.MODEL
    assert arguments("--base-model", MERGED).base_model == MERGED
    for bad in ("nolimit", "a/b/c", "owner/../x", "owner/name;id", "/abs", "owner/ name"):
        with pytest.raises(SystemExit):
            arguments("--base-model", bad)


def test_base_model_is_served_scored_and_the_adapter_base():
    args = arguments(*SWEEP, "--base-model", MERGED, "--hub-adapter", f"grpo={MERGED}")
    argv = session.server_arguments(base_model=MERGED)
    assert argv[argv.index("serve") + 1] == MERGED
    assert argv[argv.index("--served-model-name") + 1] == MERGED
    assert session.server_arguments()[session.server_arguments().index("serve") + 1] == session.MODEL
    source = session.server_code(adapters=session.sweep_adapters(args), base_model=MERGED)
    compile(source, "server", "exec")
    assert f"validate_adapter(config, provenance, '{MERGED}', 'gpt_oss')" in source
    assert session.MODEL not in source.split("def validate_adapter")[1].split("os.execvp")[0]
    plan = session.command_plan(args, "a" * 40)["adapter_sweep"]
    for entry in plan.values():
        assert entry["eval"][entry["eval"].index("--model") + 1] == MERGED
    assert session.workload_options(args)["model"] == MERGED
    assert MERGED in session.judge_launch_line(args) and session.MODEL not in session.judge_launch_line(args)


def test_dry_run_reports_the_base_model_and_every_adapter_kind(tmp_path, monkeypatch, capsys):
    fake_source(monkeypatch, tmp_path)
    session.main(
        [
            *SWEEP,
            "--base-model",
            MERGED,
            "--hub-adapter",
            f"sft={MERGED}",
            "--bucket-adapter",
            f"grpo-10=owner/runs-bucket:{BUCKET_PATH}",
            "--dry-run",
        ]
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["model"] == MERGED
    assert plan["hub_adapters"] == [{"name": "sft", "repo": MERGED, "revision": None}]
    assert plan["bucket_adapters"] == [{"name": "grpo-10", "bucket": "owner/runs-bucket", "path": BUCKET_PATH}]
    assert f"vllm serve {MERGED}" in plan["modal_launch_line"]
    assert plan["estimated_wall_seconds"] == 1500 + 3 * 300


def test_validate_adapter_accepts_the_base_model_it_was_given_and_no_other(tmp_path):
    adapter = {"peft_type": "LORA", "target_modules": ["q_proj"], "r": 32, "base_model_name_or_path": MERGED}
    session.run_eval.validate_adapter(adapter, LIVE, MERGED, "gpt_oss")
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        session.run_eval.validate_adapter(adapter, LIVE, session.MODEL, "gpt_oss")
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        session.run_eval.validate_adapter(
            {**adapter, "base_model_name_or_path": session.MODEL}, LIVE, MERGED, "gpt_oss"
        )


def test_hub_adapter_is_staged_from_a_private_repo_pinned_to_its_commit(tmp_path, monkeypatch, capsys):
    api = fake_hub(monkeypatch)
    root = stage(tmp_path, [session.HubAdapter("sft", MERGED, "main")], MERGED)
    assert (root / "sft" / "adapter_model.safetensors").is_file()
    assert ("model_info", MERGED, "main") in api.calls
    assert ("snapshot_download", MERGED, "c" * 40) in api.calls
    assert "H200_ADAPTER_VALIDATED=sft" in capsys.readouterr().out


def test_hub_adapter_fails_closed(tmp_path, monkeypatch):
    fake_hub(monkeypatch, private=False)
    with pytest.raises(RuntimeError, match="not private"):
        stage(tmp_path, [session.HubAdapter("sft", MERGED, None)], MERGED)
    fake_hub(monkeypatch, sha=None)
    with pytest.raises(RuntimeError, match="resolve"):
        stage(tmp_path / "b", [session.HubAdapter("sft", MERGED, None)], MERGED)
    fake_hub(monkeypatch, files=adapter_files(MERGED))
    with pytest.raises(ValueError, match="provenance"):
        stage(tmp_path / "c", [session.HubAdapter("sft", MERGED, None)], MERGED)
    fake_hub(monkeypatch, files=adapter_files(session.MODEL, LIVE))
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        stage(tmp_path / "d", [session.HubAdapter("sft", MERGED, None)], MERGED)
    fake_hub(monkeypatch, files={"adapter_config.json": b"{}"})
    with pytest.raises(RuntimeError, match="adapter_model.safetensors"):
        stage(tmp_path / "e", [session.HubAdapter("sft", MERGED, None)], MERGED)


def test_bucket_adapter_is_staged_from_a_private_bucket_with_only_the_adapter_files(tmp_path, monkeypatch, capsys):
    api = fake_hub(monkeypatch)
    root = stage(tmp_path, [session.BucketAdapter("grpo-10", "owner/runs-bucket", BUCKET_PATH)], MERGED)
    assert sorted(path.name for path in (root / "grpo-10").iterdir()) == [
        "adapter_config.json",
        "adapter_model.safetensors",
        "training_provenance.json",
    ]
    assert ("list_bucket_tree", "owner/runs-bucket", BUCKET_PATH + "/", False) in api.calls
    assert "H200_ADAPTER_VALIDATED=grpo-10" in capsys.readouterr().out


def test_bucket_adapter_fails_closed(tmp_path, monkeypatch):
    spec = [session.BucketAdapter("grpo-10", "owner/runs-bucket", BUCKET_PATH)]
    fake_hub(monkeypatch, private=False)
    with pytest.raises(RuntimeError, match="not private"):
        stage(tmp_path, spec, MERGED)
    fake_hub(monkeypatch, files={"adapter_model.safetensors": b"x"})
    with pytest.raises(RuntimeError, match="no adapter files"):
        stage(tmp_path / "b", spec, MERGED)
    fake_hub(monkeypatch, files=adapter_files(MERGED, {"reset_sinks": True}))
    with pytest.raises(ValueError, match="attention sinks"):
        stage(tmp_path / "c", spec, MERGED)
    fake_hub(monkeypatch)
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        stage(tmp_path / "d", spec, session.MODEL)


def test_volume_adapter_is_validated_against_the_given_base(tmp_path):
    root = tmp_path / "mount" / "halo-sft-runs" / "runs" / "ck"
    root.mkdir(parents=True)
    for name, data in adapter_files(MERGED, LIVE).items():
        (root / name).write_bytes(data)
    code = session.adapter_staging_code([session.VolumeAdapter("ck", "halo-sft-runs", "runs/ck")], MERGED)
    code = code.replace("/adapter-volumes", (tmp_path / "mount").as_posix()).replace(
        "/tmp/adapters", (tmp_path / "adapters").as_posix()
    )
    exec(code, {"Path": Path})
    assert (tmp_path / "adapters" / "ck" / "adapter_model.safetensors").is_file()
    wrong = session.adapter_staging_code([session.VolumeAdapter("ck", "halo-sft-runs", "runs/ck")])
    wrong = wrong.replace("/adapter-volumes", (tmp_path / "mount").as_posix()).replace(
        "/tmp/adapters", (tmp_path / "other").as_posix()
    )
    with pytest.raises(ValueError, match="base_model_name_or_path"):
        exec(wrong, {"Path": Path})


def test_server_receives_the_secret_for_private_hub_reads_only(tmp_path, monkeypatch):
    for extra, expected in (
        ([], False),
        (["--base-model", MERGED], True),
        (["--hub-adapter", f"a={MERGED}"], True),
        (["--bucket-adapter", f"a=owner/runs-bucket:{BUCKET_PATH}"], True),
    ):
        _, _, app, _ = mock_modal(monkeypatch)
        session.run_modal(
            arguments("--steps", "eval_sweep", *extra), b"archive", tmp_path, {"hourly_compute_usd": 6.8}
        )
        cpu_spec, gpu_spec = (call.kwargs for call in app.function.call_args_list)
        assert bool(gpu_spec["secrets"]) is expected
        assert not cpu_spec["secrets"]


BENCH = ["--steps", "serve", "bench", "teardown"]


@pytest.mark.parametrize("revision", ["", "../main", "a..b", "main;id", "two words", "a\\b"])
def test_invalid_base_revisions_are_refused(revision):
    with pytest.raises(SystemExit):
        session.parse_args([*BENCH, "--base-revision", revision])


def test_base_revision_requires_bench_and_defaults_to_unpinned():
    assert session.parse_args(BENCH).base_revision is None
    for step in ("serve", "fresh_paired", "adapter_sweep"):
        with pytest.raises(SystemExit):
            session.parse_args(["--steps", step, "--base-revision", "main"])


@pytest.mark.parametrize("revision", [None, "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"])
def test_bench_revision_is_recorded_in_plan_session_and_real_server(tmp_path, monkeypatch, capsys, revision):
    fake_source(monkeypatch, tmp_path)
    _, _, app, _ = mock_modal(monkeypatch)
    extra = ["--base-revision", revision] if revision else []
    argv = [*BENCH, *extra]
    session.main([*argv, "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan.get("base_revision") == revision
    assert ("base_revision" in plan) is bool(revision)
    session.main(argv)
    folder = next((tmp_path / "competition/infra/runs").iterdir())
    record = json.loads((folder / "session.json").read_text())
    assert record.get("base_revision") == revision
    assert ("base_revision" in record) is bool(revision)
    source = app.workers[1].spawn.call_args.args[1]
    compile(source, "bench server", "exec")
    for flag in ("--revision", "--tokenizer-revision"):
        for line in (plan["launch_line"], plan["modal_launch_line"], record["modal_launch_line"]):
            assert (f"{flag} {revision}" in line) is bool(revision)
        assert (repr(flag) in source) is bool(revision)
        if revision:
            assert f"{flag!r}, {revision!r}" in source


def test_bench_follows_adapter_sweep_and_is_opt_in():
    assert session.STEPS.index("bench") == session.STEPS.index("adapter_sweep") + 1
    assert "bench" not in arguments().steps
    assert arguments("--steps", "bench,adapter_sweep").steps == ["serve", "adapter_sweep", "bench", "teardown"]


def test_bench_plan_is_one_lm_eval_run_per_model_and_benchmark_with_matching_endpoint_and_limits():
    args = arguments(*BENCH, "--seed", "20270401", *ADAPTERS)
    plan = session.command_plan(args, "a" * 40)["bench"]
    assert list(plan) == ["base", "ckpt-400", "ckpt-500", "ckpt-600"]
    for name, runs in plan.items():
        served = session.MODEL if name == "base" else name
        assert [run[run.index("--tasks") + 1] for run in runs] == ["ifeval", "gsm8k_cot_llama", "mmlu_pro"]
        assert [run[run.index("--limit") + 1] for run in runs] == ["200", "250", "15"]
        for run in runs:
            assert run[:4] == ["python", "-m", "lm_eval", "run"]
            assert run[run.index("--model") + 1] == "local-chat-completions"
            model_args = dict(item.split("=", 1) for item in run[run.index("--model_args") + 1].split(","))
            assert model_args["model"] == served
            assert model_args["base_url"] == "http://127.0.0.1:8000/v1/chat/completions"
            assert model_args["num_concurrent"] == "32"
            assert run[run.index("--seed") + 1] == "20270401"
            assert "--apply_chat_template" in run
            assert run[run.index("--gen_kwargs") + 1] == "max_gen_toks=8192"
        assert [run[run.index("--output_path") + 1] for run in runs] == [
            f"/outputs/bench/{name}/{bench}" for bench in ("ifeval", "gsm8k", "mmlu_pro")
        ]
        assert ["--fewshot_as_multiturn" in run for run in runs] == [False, True, True]
    assert "bench" not in session.command_plan(arguments(*SWEEP, *ADAPTERS), "a" * 40)


def test_timeout_must_cover_the_bench_time_of_every_served_model():
    args = arguments(*BENCH, *ADAPTERS[:2])
    assert session.expected_seconds(args) == 1500 + 2 * session.BENCH_MODEL_SECONDS
    arguments(*BENCH, *ADAPTERS[:2], "--timeout-seconds", str(session.expected_seconds(args)))
    with pytest.raises(SystemExit):
        arguments(*BENCH, *ADAPTERS[:2], "--timeout-seconds", str(session.expected_seconds(args) - 1))
    both = arguments("--steps", "adapter_sweep", "bench", *ADAPTERS[:2])
    assert session.expected_seconds(both) == 1500 + 2 * (300 + session.BENCH_MODEL_SECONDS)


def test_dry_run_shows_the_bench_commands_and_the_pinned_version(tmp_path, monkeypatch, capsys):
    fake_source(monkeypatch, tmp_path)
    session.main([*BENCH, *ADAPTERS[:2], "--timeout-seconds", "3600", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert plan["steps"] == ["serve", "bench", "teardown"]
    assert plan["bench"]["lm_eval"] == "0.4.13"
    assert list(plan["commands"]["bench"]) == ["base", "ckpt-400"]
    assert plan["estimated_wall_seconds"] == 3600


def test_only_the_bench_step_installs_the_pinned_lm_eval_into_the_image(monkeypatch):
    image = Mock()
    monkeypatch.setattr(session, "evaluator_image", Mock(return_value=image))
    assert session.serving_image(arguments(*SWEEP)) is image
    image.run_commands.assert_not_called()
    session.serving_image(arguments(*BENCH))
    installs = image.run_commands.call_args.args
    assert installs[0] == f"{session.EVAL_PYTHON} -m pip install 'lm_eval[api,ifeval]==0.4.13'"
    assert "punkt_tab" in installs[1]


def test_bench_can_select_ifeval_and_override_generation_tokens():
    args = session.parse_args(
        [
            *BENCH,
            "--bench-tasks",
            "ifeval",
            "--bench-max-gen-toks",
            "16384",
            "--bench-record-metadata",
            "--seed",
            "20270401",
        ]
    )
    options = session.workload_options(args)
    assert options["bench_tasks"] == ["ifeval"]
    assert options["bench_max_gen_toks"] == 16384
    assert options["bench_record_metadata"] is True
    commands = session.command_plan(args, "a" * 40)["bench"]["base"]
    assert len(commands) == 1
    assert commands[0][commands[0].index("--tasks") + 1] == "ifeval"
    assert commands[0][commands[0].index("--gen_kwargs") + 1] == "max_gen_toks=16384"
    assert commands[0][commands[0].index("--seed") + 1] == "20270401"
    assert session.expected_seconds(args) == 1500 + 2 * session.BENCH_MODEL_SECONDS
    assert session.expected_seconds(args) == session.expected_seconds(
        session.parse_args([*BENCH, "--bench-max-gen-toks", "16384"])
    )


@pytest.mark.parametrize(
    "extra",
    [
        ["--bench-max-gen-toks", "0"],
        ["--bench-max-gen-toks", "131072"],
        ["--bench-tasks", "unknown"],
        ["--bench-tasks", "ifeval", "ifeval"],
    ],
)
def test_invalid_bench_overrides_are_refused(extra):
    with pytest.raises(SystemExit):
        session.parse_args([*BENCH, *extra])


def test_bench_overrides_cannot_silently_apply_to_other_steps():
    for extra in (
        ["--bench-max-gen-toks", "16384"],
        ["--bench-tasks", "ifeval"],
        ["--bench-record-metadata"],
    ):
        with pytest.raises(SystemExit):
            session.parse_args(["--steps", "fresh_paired", *extra])


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_ifeval_diagnostic_controls_reach_plan_and_both_remote_workers(tmp_path, monkeypatch, capsys, temperature):
    fake_source(monkeypatch, tmp_path)
    app = Mock()
    monkeypatch.setattr(session.modal, "App", app)
    argv = [
        *BENCH,
        "--bench-tasks",
        "ifeval",
        "--bench-record-metadata",
        "--bench-max-gen-toks",
        "16384",
        "--bench-temperature",
        str(temperature),
        "--bench-top-p",
        "1",
        "--bench-thinking-token-budget",
        "8192",
        "--seed",
        "20270103",
        "--dry-run",
    ]
    session.main(argv)
    plan = json.loads(capsys.readouterr().out)
    run = plan["commands"]["bench"]["base"][0]
    settings = run[run.index("--gen_kwargs") + 1 : run.index("--output_path")]
    assert settings == ["max_gen_toks=16384", f"temperature={temperature}", "top_p=1.0", "thinking_token_budget=8192"]
    assert "seed=20270103" in run[run.index("--model_args") + 1]
    args = session.parse_args(argv)
    for source, function in (
        (session.workload_code(args, "/outputs/run"), "prepare_workload"),
        (session.gpu_workload_code(args, "/outputs/run"), "run_workload"),
    ):
        tree = ast.parse(source)
        calls = [
            node
            for node in tree.body
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == function
        ]
        options = ast.literal_eval(calls[-1].value.args[0])
        assert options["bench_temperature"] == temperature
        assert options["bench_top_p"] == 1.0
        assert options["bench_thinking_token_budget"] == 8192
    app.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--bench-temperature", "nan"),
        ("--bench-temperature", "inf"),
        ("--bench-temperature", "-1"),
        ("--bench-top-p", "nan"),
        ("--bench-top-p", "inf"),
        ("--bench-top-p", "0"),
        ("--bench-top-p", "1.01"),
        ("--bench-thinking-token-budget", "0"),
        ("--bench-thinking-token-budget", "-1"),
        ("--bench-thinking-token-budget", "16384"),
        ("--bench-thinking-token-budget", "8192.0"),
    ],
)
def test_invalid_ifeval_diagnostic_controls_are_refused(flag, value):
    with pytest.raises(SystemExit):
        session.parse_args(
            [
                *BENCH,
                "--bench-tasks",
                "ifeval",
                "--bench-record-metadata",
                "--bench-max-gen-toks",
                "16384",
                flag,
                value,
            ]
        )


@pytest.mark.parametrize(
    "context",
    [
        ["--steps", "eval_sweep"],
        [*BENCH],
        [*BENCH, "--bench-tasks", "ifeval"],
        [*BENCH, "--bench-tasks", "ifeval", "gsm8k", "--bench-record-metadata"],
        ["--steps", "bench", "eval_sweep", "--bench-tasks", "ifeval", "--bench-record-metadata"],
    ],
)
@pytest.mark.parametrize(
    "flag,value", [("--bench-temperature", "1"), ("--bench-top-p", "1"), ("--bench-thinking-token-budget", "4096")]
)
def test_ifeval_diagnostic_controls_require_isolated_recorded_ifeval(context, flag, value):
    with pytest.raises(SystemExit):
        session.parse_args([*context, flag, value])


def test_ifeval_six_dollar_guard_refuses_before_archive_and_modal(monkeypatch):
    archive, app = Mock(), Mock()
    monkeypatch.setattr(session, "load_ref", archive)
    monkeypatch.setattr(session.modal, "App", app)
    with pytest.raises(ValueError, match="exceeds --max-usd"):
        session.main(
            [
                *BENCH,
                "--bench-tasks",
                "ifeval",
                "--bench-max-gen-toks",
                "16384",
                "--timeout-seconds",
                "3600",
                "--max-usd",
                "6",
                "--dry-run",
            ]
        )
    archive.assert_not_called()
    app.assert_not_called()


def test_fresh_paired_is_opt_in_and_locks_models_seeds_and_task_file():
    args = session.parse_args(["--steps", "fresh_paired"])
    assert args.steps == ["serve", "fresh_paired", "teardown"]
    assert "fresh_paired" not in session.DEFAULT_STEPS
    blocks = session.fresh_paired_plan(args, "/outputs/run")
    assert [(block["seed"], block["role"]) for block in blocks] == [
        (11, "base"),
        (11, "sft"),
        (22, "sft"),
        (22, "base"),
        (33, "base"),
        (33, "sft"),
        (44, "sft"),
        (44, "base"),
    ]
    revisions = {
        session.MODEL: "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e",
        MERGED: "3efb2bd29265f4ad6fa6a1e0579c102397f5aa20",
    }
    for block in blocks:
        server, evaluate = block["server"], block["eval"]
        assert server[server.index("serve") + 1] == block["model"]
        assert server[server.index("--revision") + 1] == revisions[block["model"]]
        assert evaluate[evaluate.index("--model") + 1] == block["model"]
        assert evaluate[evaluate.index("--seed_namespace") + 1] == block["model"]
        assert evaluate[evaluate.index("--seed") + 1] == str(block["seed"])
        assert evaluate[evaluate.index("--num_examples") + 1] == "75"
        assert evaluate[evaluate.index("--num_samples") + 1] == "1"
        assert evaluate[evaluate.index("--dataset") + 1] == session.FRESH_DATASET
        assert evaluate[evaluate.index("--require_dataset_sha256") + 1] == session.FRESH_DATASET_SHA256
        assert evaluate[evaluate.index("--require_contract_sha256") + 1] == session.FRESH_CONTRACT_SHA256
        assert evaluate[evaluate.index("--infrastructure_retries") + 1] == "2"
        assert evaluate[evaluate.index("--output_dir") + 1] == block["output"]
        assert "--full" in evaluate and "--adapter" not in evaluate


@pytest.mark.parametrize(
    "extra",
    [
        ["--steps", "fresh_paired", "replay"],
        ["--steps", "fresh_paired", "--base-model", MERGED],
        ["--steps", "fresh_paired", "--hub-adapter", "sft=owner/lora"],
        ["--steps", "fresh_paired", "--eval-seeds", "1"],
        ["--steps", "fresh_paired", "--eval-args=--no_fresh"],
    ],
)
def test_fresh_paired_refuses_profile_overrides(extra):
    with pytest.raises(SystemExit):
        session.parse_args(extra)


def test_fresh_paired_dry_run_has_eight_pinned_blocks_and_allocates_nothing(tmp_path, monkeypatch, capsys):
    fake_source(monkeypatch, tmp_path)
    app, secret, volume = Mock(), Mock(), Mock()
    monkeypatch.setattr(session.modal, "App", app)
    monkeypatch.setattr(session.modal.Secret, "from_name", secret)
    monkeypatch.setattr(session.modal.Volume, "from_name", volume)
    session.main(["--steps", "fresh_paired", "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    assert len(plan["commands"]["fresh_paired"]) == 8
    assert plan["fresh_paired"]["attempts"] == 600
    assert plan["fresh_paired"]["recovery"] == {
        "max_retries_per_attempt": 2,
        "fault_classes": ["host", "api", "sandbox"],
        "saved_output": "regrade",
        "missing_output": "regenerate_same_seed_stream",
        "receipt_file": "infrastructure-retries.jsonl",
        "receipt_schema": "patchproof-infrastructure-retry-v2",
        "unresolved_status": "INCOMPLETE",
        "unresolved_exit_code": 2,
    }
    assert plan["fresh_paired"]["infrastructure_sha256"]
    assert list(tmp_path.iterdir()) == []
    for call in (app, secret, volume):
        call.assert_not_called()


def test_fresh_paired_worker_restarts_serially_and_retains_each_first_attempt(tmp_path, monkeypatch):
    args = session.parse_args(["--steps", "fresh_paired"])
    blocks = session.fresh_paired_plan(args, str(tmp_path))
    for block in blocks:
        block["code"] = "server"
    worker = session.worker_functions(paired=True)[1]
    calls = []

    def combined(preflight, server, evaluate, archive, volume, messages, output):
        calls.append((server, evaluate, output))
        Path(output).mkdir(parents=True)
        (Path(output) / "trajectories.jsonl").write_text(
            "".join(
                json.dumps({"type": "episode", "id": f"task-{index}", "sample_index": 0}) + "\n" for index in range(75)
            )
        )
        return {"returncode": 0, "logs": ""}

    monkeypatch.setitem(worker.__globals__, "combined_worker", combined)
    volume = Mock()
    outcome = worker("preflight", blocks, ["evaluate"] * 8, b"archive", volume, Mock(), str(tmp_path))
    assert outcome["returncode"] == 0
    assert [call[2] for call in calls] == [block["output"] for block in blocks]
    assert all(len((Path(block["output"]) / "trajectories.jsonl").read_text().splitlines()) == 75 for block in blocks)
    detail = json.loads((tmp_path / "workload.json").read_text())["fresh_paired"]
    assert detail["status"] == "complete" and len(detail["runs"]) == 8
    assert all(run["infrastructure_retries"] == [] for run in detail["runs"])


@pytest.mark.parametrize("count,returncode,complete", [(74, 0, False), (75, 0, True), (75, 3, True)])
def test_fresh_paired_census_uses_retained_attempts_before_legacy_exit_status(
    tmp_path, monkeypatch, count, returncode, complete
):
    args = session.parse_args(["--steps", "fresh_paired"])
    block = session.fresh_paired_plan(args, str(tmp_path))[0]
    block["code"] = "server"
    worker = session.worker_functions(paired=True)[1]

    def combined(*args):
        output = Path(block["output"])
        output.mkdir(parents=True)
        (output / "trajectories.jsonl").write_text(
            "".join(
                json.dumps({"type": "episode", "id": f"task-{index}", "sample_index": 0}) + "\n"
                for index in range(count)
            )
        )
        return {"returncode": returncode, "logs": ""}

    monkeypatch.setitem(worker.__globals__, "combined_worker", combined)
    outcome = worker("preflight", [block], ["evaluate"], b"archive", Mock(), Mock(), str(tmp_path))
    detail = json.loads((tmp_path / "workload.json").read_text())["fresh_paired"]
    assert detail["runs"][0]["attempts_recorded"] == count
    assert detail["runs"][0]["census_complete"] is complete
    assert (outcome["returncode"] == 0) is complete
    assert detail["confirmatory_status"] == ("requires_analysis" if complete else "INCOMPLETE")


def test_fresh_paired_generated_worker_sources_compile():
    args = session.parse_args(["--steps", "fresh_paired"])
    compile(session.workload_code(args, "/outputs/run"), "fresh CPU preparation", "exec")
    for block in session.fresh_paired_plan(args, "/outputs/run"):
        source = session.server_code(base_model=block["model"], revision=block["revision"])
        compile(source, "pinned full model server", "exec")
        assert repr(block["server"]) in source
        compile(session.fresh_eval_code(block), "fixed fresh evaluation", "exec")


def test_fresh_paired_stages_one_pinned_tokenizer_and_then_runs_offline(tmp_path, monkeypatch):
    args = session.parse_args(["--steps", "fresh_paired"])
    block = session.fresh_paired_plan(args, str(tmp_path))[0]
    Path(block["output"]).mkdir(parents=True)
    model, revision = session.FRESH_MODELS[0][1:]
    cache = tmp_path / "hub"
    constants = SimpleNamespace(HF_HUB_CACHE=str(cache), HF_HUB_OFFLINE=False)
    calls = []

    def cached(repo, name, revision=None):
        if revision is None:
            reference = cache / ("models--" + repo.replace("/", "--")) / "refs/main"
            if not reference.is_file():
                return None
            revision = reference.read_text()
        path = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / name
        return str(path) if path.is_file() else None

    def download(repo, name, revision=None):
        calls.append((repo, name, revision))
        path = cache / ("models--" + repo.replace("/", "--")) / "snapshots" / revision / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("pinned " + name)
        return str(path)

    staged = []

    def resolve(path):
        assert session.os.environ["HF_TOKEN"] and session.os.environ["HF_HUB_OFFLINE"] == "0"
        staged.append(path)

    def evaluate(argv):
        assert session.os.environ["HF_HUB_OFFLINE"] == "1" and constants.HF_HUB_OFFLINE
        assert all(name not in session.os.environ for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"))
        return 0

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            constants=constants,
            try_to_load_from_cache=cached,
            hf_hub_download=download,
        ),
    )
    monkeypatch.setitem(sys.modules, "competition.patchproof.eval_patchproof", SimpleNamespace(main=evaluate))
    monkeypatch.setitem(sys.modules, "competition.patchproof.datasets", SimpleNamespace(resolve_dataset_path=resolve))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(session.os, "chdir", Mock())
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", session.os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("HALO_IN_CONTAINER", "0")
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        monkeypatch.setenv(name, "private-hub-token-for-staging-only")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    code = session.fresh_eval_code(block)
    with pytest.raises(SystemExit) as exited:
        exec(code, {})
    assert exited.value.code == 0
    assert staged == [session.FRESH_DATASET]
    assert calls == [(model, name, revision) for name in ("config.json", "tokenizer_config.json", "tokenizer.json")]
    artifact = json.loads((Path(block["output"]) / "contract-model.json").read_text())
    assert artifact["model"] == model and artifact["revision"] == revision and len(artifact["files"]) == 3
    tracked = tmp_path / session.FRESH_DATASET
    tracked.parent.mkdir(parents=True)
    tracked.write_text("tasks\n")
    with pytest.raises(SystemExit) as exited:
        exec(code, {})
    assert exited.value.code == 0
    assert staged == [session.FRESH_DATASET]


def test_fresh_paired_launch_plan_uses_one_gpu_worker_and_eight_serial_blocks(tmp_path, monkeypatch):
    _, _, app, _ = mock_modal(monkeypatch)
    args = session.parse_args(["--steps", "fresh_paired"])
    session.run_modal(args, b"archive", tmp_path, {"hourly_compute_usd": 6.832})
    cpu_spec, gpu_spec = (call.kwargs for call in app.function.call_args_list)
    assert cpu_spec.get("gpu") is None and gpu_spec["gpu"] == "H200"
    assert not cpu_spec["secrets"] and gpu_spec["secrets"]
    blocks, eval_codes = app.workers[1].spawn.call_args.args[1:3]
    assert len(blocks) == len(eval_codes) == 8
    assert [(block["seed"], block["role"]) for block in blocks] == [
        (11, "base"),
        (11, "sft"),
        (22, "sft"),
        (22, "base"),
        (33, "base"),
        (33, "sft"),
        (44, "sft"),
        (44, "base"),
    ]


def read_fresh_ref(sources):
    def read(sha, path):
        if path in sources:
            return sources[path]
        if path in (session.FRESH_DATASET, session.DATASET_MANIFEST):
            raise subprocess.CalledProcessError(128, ["git", "show", path])
        return ""

    return read


@pytest.mark.parametrize(
    "registration,supports_recovery",
    [
        ("# --infrastructure_retries is not implemented\n", False),
        ('parser.add_argument("--infrastructure_retries", type=int, choices=[0])\n', False),
        ('parser.add_argument("--infrastructure_retries", type=int, choices=[0, 2])\n', True),
        ('parser.add_argument("--infrastructure_retries",\n', False),
    ],
)
def test_fresh_preflight_requires_a_registered_two_retry_evaluator(monkeypatch, registration, supports_recovery):
    contract = "rollout_max_tokens: 12288\n"
    source = 'parser.add_argument("--seed_namespace")\n'
    source += 'parser.add_argument("--require_contract_sha256")\n'
    source += 'parser.add_argument("--require_dataset_sha256")\n'
    source += registration
    sources = {
        session.DATASET_MANIFEST: json.dumps(
            {session.FRESH_DATASET: {"sha256": session.FRESH_DATASET_SHA256, "rows": 75}}
        ),
        "competition/patchproof/configs/eval-contract-gptoss-20b.yaml": contract,
        session.run_eval.EVALUATOR: source,
    }
    monkeypatch.setattr(session.subprocess, "run", Mock())
    monkeypatch.setattr(session, "read_ref_file", read_fresh_ref(sources))
    monkeypatch.setattr(session, "FRESH_CONTRACT_SHA256", hashlib.sha256(contract.encode()).hexdigest())
    errors = session.preflight("sha", ["fresh_paired"])
    assert (not errors) is supports_recovery
    if not supports_recovery:
        assert any("Fresh evaluator recovery" in error for error in errors)


PIN = hashlib.sha256(b"tasks\n").hexdigest()


@pytest.mark.parametrize(
    "tracked,manifest,accepted",
    [
        (None, {session.FRESH_DATASET: {"sha256": PIN, "rows": 75}}, True),
        ("tasks\n", None, True),
        ("other\n", {session.FRESH_DATASET: {"sha256": PIN, "rows": 75}}, False),
        (None, None, False),
        (None, {}, False),
        (None, "not json", False),
        (None, [], False),
        (None, {session.FRESH_DATASET: PIN}, False),
        (None, {session.FRESH_DATASET: {"sha256": "0" * 64, "rows": 75}}, False),
        (None, {session.FRESH_DATASET: {"sha256": PIN, "rows": 74}}, False),
    ],
)
def test_fresh_preflight_accepts_a_tracked_or_manifest_pinned_task_file(monkeypatch, tracked, manifest, accepted):
    contract = "rollout_max_tokens: 12288\n"
    source = "".join(
        f'parser.add_argument("{flag}")\n'
        for flag in ("--seed_namespace", "--require_contract_sha256", "--require_dataset_sha256")
    )
    source += 'parser.add_argument("--infrastructure_retries", type=int, choices=[0, 2])\n'
    sources = {
        "competition/patchproof/configs/eval-contract-gptoss-20b.yaml": contract,
        session.run_eval.EVALUATOR: source,
    }
    if tracked is not None:
        sources[session.FRESH_DATASET] = tracked
    if manifest is not None:
        sources[session.DATASET_MANIFEST] = manifest if isinstance(manifest, str) else json.dumps(manifest)
    monkeypatch.setattr(session.subprocess, "run", Mock())
    monkeypatch.setattr(session, "read_ref_file", read_fresh_ref(sources))
    monkeypatch.setattr(session, "FRESH_DATASET_SHA256", PIN)
    monkeypatch.setattr(session, "FRESH_CONTRACT_SHA256", hashlib.sha256(contract.encode()).hexdigest())
    errors = session.preflight("sha", ["fresh_paired"])
    assert errors == ([] if accepted else ["Fresh fixed task file pin differs from the predeclared 75 tasks"])


def test_fresh_worker_keeps_unresolved_receipts_and_completes_remaining_census(tmp_path, monkeypatch):
    blocks = session.fresh_paired_plan(session.parse_args(["--steps", "fresh_paired"]), str(tmp_path))
    for block in blocks:
        block["code"] = "server"
    worker = session.worker_functions(paired=True)[1]
    calls = []
    receipts = [
        {
            "schema": "patchproof-infrastructure-retry-v2",
            "attempt_id": '[11,"unsloth/gpt-oss-20b-BF16","task-0",0]',
            "retry": retry,
            "fault_class": "api",
            "reuse": "same_seed",
            "outcome": "infrastructure",
        }
        for retry in (1, 2)
    ]

    def combined(preflight, server, evaluate, archive, volume, messages, output):
        calls.append(output)
        folder = Path(output)
        folder.mkdir(parents=True)
        first = output == blocks[0]["output"]
        records = [
            {"type": "episode", "id": f"task-{index}", "sample_index": 0, "info": {"exploitfix": 0}}
            for index in range(75)
        ]
        if first:
            records[0]["infrastructure_retries"] = receipts
            (folder / "infrastructure-retries.jsonl").write_text(
                "".join(json.dumps(receipt) + "\n" for receipt in receipts)
            )
        (folder / "trajectories.jsonl").write_text("".join(json.dumps(record) + "\n" for record in records))
        return {"returncode": 2 if first else 3, "logs": "retained evaluator logs"}

    monkeypatch.setitem(worker.__globals__, "combined_worker", combined)
    outcome = worker("preflight", blocks, ["evaluate"] * 8, b"archive", Mock(), Mock(), str(tmp_path))
    detail = json.loads((tmp_path / "workload.json").read_text())["fresh_paired"]
    assert outcome["returncode"] == 2
    assert calls == [block["output"] for block in blocks]
    assert detail["status"] == "incomplete" and detail["confirmatory_status"] == "INCOMPLETE"
    assert [run["status"] for run in detail["runs"]] == ["incomplete", *["complete"] * 7]
    assert all(run["census_complete"] and run["attempts_recorded"] == 75 for run in detail["runs"])
    assert detail["runs"][0]["infrastructure_retries"] == receipts
    assert (Path(blocks[0]["output"]) / "infrastructure-retries.jsonl").is_file()
    assert all((Path(block["output"]) / "trajectories.jsonl").is_file() for block in blocks)


def test_fresh_incomplete_workload_keeps_guard_and_normal_teardown(tmp_path, monkeypatch):
    cpu, gpu, app, _ = mock_modal(monkeypatch, 2)
    record = {"hourly_compute_usd": 6.832}
    guard = Mock(return_value=0)
    monkeypatch.setattr(session, "check_cost", guard)
    args = session.parse_args(["--steps", "fresh_paired"])
    session.run_modal(args, b"archive", tmp_path, record)
    assert record["confirmatory_status"] == "INCOMPLETE"
    assert guard.call_count >= 2
    assert len(app.workers[1].spawn.call_args.args[1]) == 8
    cpu.cancel.assert_called_once_with(terminate_containers=True)
    gpu.cancel.assert_called_once_with(terminate_containers=True)


def test_fresh_incomplete_session_is_not_reported_as_failed_or_completed(tmp_path, monkeypatch):
    fake_source(monkeypatch, tmp_path)

    def incomplete_run(args, archive, folder, record):
        record["confirmatory_status"] = "INCOMPLETE"
        record["steps"] = {
            "serve": {"status": "incomplete"},
            "fresh_paired": {"status": "incomplete", "confirmatory_status": "INCOMPLETE"},
            "teardown": {"status": "completed"},
        }

    monkeypatch.setattr(session, "run_modal", incomplete_run)
    assert session.main(["--steps", "fresh_paired"]) == 2
    folder = next((tmp_path / "competition/infra/runs").iterdir())
    record = json.loads((folder / "session.json").read_text())
    assert record["status"] == "incomplete" and record["confirmatory_status"] == "INCOMPLETE"


STRENGTH = ["--steps", "strength", "--timeout-seconds", "21600", "--max-usd", "48"]


def test_strength_is_an_opt_in_fixed_profile_with_pinned_adapters():
    args = session.parse_args(STRENGTH)
    assert args.steps == ["serve", "strength", "teardown"]
    assert "strength" not in session.DEFAULT_STEPS
    assert args.base_revision == "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
    assert [adapter.name for adapter in args.volume_adapters] == [
        "sft600",
        "s100",
        "s085",
        "s070",
        "s050",
        "s001",
        "ck100",
        "ck200",
        "ck300",
        "ck400",
        "ck500",
    ]
    assert args.volume_adapters[0].path.endswith("modal-sft-20261208-050213-d4ddb412/checkpoints/checkpoint-600")
    assert all(adapter.volume == "halo-sft-runs" for adapter in args.volume_adapters)
    assert session.hub_secret_needed(args)
    assert session.STRENGTH_MERGED == (MERGED, "3efb2bd29265f4ad6fa6a1e0579c102397f5aa20")


@pytest.mark.parametrize(
    "extra",
    [
        ["--steps", "strength", "replay"],
        ["--steps", "strength", "bench"],
        ["--base-model", MERGED],
        ["--volume-adapter", "x=halo-sft-runs:runs/x"],
        ["--hub-adapter", "x=owner/lora"],
        ["--eval-args=--no_fresh"],
        ["--eval-seeds", "20270104"],
        ["--seed", "20270104"],
        ["--bench-tasks", "ifeval"],
        ["--bench-record-metadata"],
        ["--base-revision", "main"],
        ["--timeout-seconds", "3600"],
    ],
)
def test_strength_refuses_profile_overrides(extra):
    with pytest.raises(SystemExit):
        session.parse_args([*STRENGTH, *extra])


def test_strength_server_keeps_every_adapter_resident_and_other_profiles_unchanged():
    args = session.parse_args(STRENGTH)
    argv = session.server_arguments(adapters=args.volume_adapters, strength=True)
    assert argv[argv.index("--max-num-seqs") + 1] == "192"
    assert argv[argv.index("--max-loras") + 1] == argv[argv.index("--max-cpu-loras") + 1] == "11"
    default = session.server_arguments(adapters=args.volume_adapters)
    assert default[default.index("--max-num-seqs") + 1] == "64"
    assert "--max-loras" not in default


def test_strength_phases_serve_the_merged_repo_alone_then_the_base_with_adapters():
    args = session.parse_args(STRENGTH)
    merged, main = session.strength_phases(args, "/outputs/run")
    assert merged["output"] == "/outputs/run/merged-phase" and main["output"] == "/outputs/run"
    assert f"'--revision', '{session.STRENGTH_MERGED[1]}'" in merged["server"]
    assert f"'--tokenizer-revision', '{session.STRENGTH_MERGED[1]}'" in merged["server"]
    assert "--lora-modules" not in merged["server"] and "--max-loras" not in merged["server"]
    assert "'strength_merged'" in merged["workload"] and repr(MERGED) in merged["workload"]
    assert "Path('/outputs/run/merged-phase'))" in merged["workload"]
    assert "'--max-loras', '11'" in main["server"] and "'s085=/tmp/adapters/s085'" in main["server"]
    assert "'adapter_root': '/tmp/adapters'" in main["workload"] and "Path('/outputs/run'))" in main["workload"]
    for phase in (merged, main):
        compile(phase["server"], "server", "exec")
        compile(phase["workload"], "workload", "exec")


def test_phased_worker_runs_phases_in_order_and_stops_at_the_first_failure(monkeypatch):
    calls = []

    def combined(preflight, server, workload, archive, volume, messages, output):
        calls.append((server, workload, output))
        return {"returncode": 1 if server == "fail" else 0, "logs": ""}

    monkeypatch.setattr(session, "combined_worker", combined)
    phases = [{"server": name, "workload": name + "-load", "output": "/o/" + name} for name in ("a", "fail", "c")]
    assert session.phased_session_worker("pre", phases, b"", None, None)["returncode"] == 1
    assert calls == [("a", "a-load", "/o/a"), ("fail", "fail-load", "/o/fail")]
    calls.clear()
    assert session.phased_session_worker("pre", phases[::2], b"", None, None)["returncode"] == 0
    assert [call[0] for call in calls] == ["a", "c"]


def test_phased_worker_unpickles_without_competition_package():
    payload = base64.b64encode(cloudpickle.dumps(session.worker_functions(phased=True))).decode()
    code = """
import base64, importlib.abc, sys
from modal._vendor import cloudpickle
class DenyCompetition(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.startswith('competition'):
            raise ImportError('image has no checkout yet')
sys.meta_path.insert(0, DenyCompetition())
workers = cloudpickle.loads(base64.b64decode(sys.argv[1]))
assert workers[1].__name__ == 'phased_session_worker'
assert all(worker.__module__ is None for worker in workers)
"""
    subprocess.run([sys.executable, "-c", code, payload], check=True)


def test_strength_dry_run_lists_every_declared_cell_within_the_guard(tmp_path, monkeypatch, capsys):
    fake_source(monkeypatch, tmp_path)
    app = Mock()
    monkeypatch.setattr(session.modal, "App", app)
    session.main([*STRENGTH, "--dry-run"])
    plan = json.loads(capsys.readouterr().out)
    app.assert_not_called()
    assert not (tmp_path / "competition/infra/runs").exists()
    strength = plan["commands"]["strength"]
    assert len(strength["ifeval"]) == plan["strength"]["ifeval_cells"] == 52
    assert sorted(strength["dev"]) == sorted(session.h200_workload.STRENGTH_SCORED)
    assert sorted(strength["rehearsal"]) == ["base", "merged", "s001", "sft600"]
    assert plan["estimated_max_compute_usd"] <= 48
    assert plan["estimated_expected_compute_usd"] < 30
    dev = strength["dev"]["s085"]
    assert dev[dev.index("--seed") + 1] == "20270101" and dev[dev.index("--served_name") + 1] == "s085"
    assert "--full" not in dev and "--dataset" not in dev
    assert "--served_name" not in strength["dev"]["base"]
    arm_a = " ".join(strength["ifeval"]["A-20270401/s050"])
    assert "max_gen_toks=16384 temperature=0 --output_path" in arm_a and "--limit 200" in arm_a
    arm_d = " ".join(strength["ifeval"]["D-20270402/ck100"])
    assert "temperature=0.7 top_p=0.95 top_k=-1 min_p=0.0 repetition_penalty=1.0" in arm_d
    assert "seed=20270402" in arm_d and "--seed 20270402" in arm_d
    rehearsal = " ".join(strength["rehearsal"]["merged"])
    assert f"model={MERGED}" in rehearsal and "max_gen_toks=512 temperature=0 return_token_ids=True" in rehearsal
    assert "--limit 20" in rehearsal
