"""Exercise SFT launch validation, compute limits and unconditional shutdown without a GPU."""

import json
import signal
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from competition.infra import modal_sft

BASE_ARGS = ["--ref", "work", "--config", "examples/custom.yaml", "--dataset", "owner/data", "--max-usd", "10"]

GPTOSS_RECIPE = """use_peft: true
model_name_or_path: unsloth/gpt-oss-20b-BF16
reset_sinks: false
attn_implementation: eager
lora_target_modules: [q_proj, k_proj, v_proj, o_proj]
moe_balancing: none
"""


@pytest.mark.parametrize("extra", ["packing: true", "padding_free: true", "moe_balancing: auto"])
def test_gptoss_preflight_rejects_incompatible_rows_and_balancing(extra):
    with pytest.raises(ValueError, match="packing|padding_free|moe_balancing"):
        recipe = GPTOSS_RECIPE.replace("moe_balancing: none\n", "") if "moe_balancing" in extra else GPTOSS_RECIPE
        modal_sft.prepare_config(recipe + extra, modal_sft.parse_args(BASE_ARGS), "/output")


def test_sft_eval_is_disabled_unless_explicitly_enabled():
    recipe = GPTOSS_RECIPE + "eval_strategy: steps\ngenerate_eval_examples: true\n"
    config = modal_sft.prepare_config(recipe, modal_sft.parse_args(BASE_ARGS), "/output")
    assert config["eval_strategy"] == "no"
    assert config["generate_eval_examples"] is False
    args = modal_sft.parse_args(BASE_ARGS + ["--enable-eval"])
    assert modal_sft.prepare_config(recipe, args, "/output")["eval_strategy"] == "steps"


@pytest.mark.parametrize("step", [3, 135])
def test_final_save_uses_actual_final_step_not_periodic_checkpoint(monkeypatch, tmp_path, step):
    trainer = Mock()
    trainer.args.output_dir = str(tmp_path)
    trainer.state.global_step = trainer.state.max_steps = step
    trainer.state.save_to_json.side_effect = lambda path: Path(path).write_text(json.dumps({"global_step": step}))
    script = SimpleNamespace(run_trainer=Mock())
    monkeypatch.setitem(sys.modules, "halo.entrypoints.script", script)

    def run_path(path, run_name):
        script.run_trainer(trainer, Mock(), method_name="SFT")

    monkeypatch.setattr("runpy.run_path", run_path)
    exec(modal_sft.final_save_script(), {})
    trainer.save_model.assert_called_once_with(str(tmp_path))
    assert json.loads((tmp_path / "trainer_state.json").read_text())["global_step"] == step


def test_short_training_is_not_exported_as_complete(monkeypatch, tmp_path):
    trainer = Mock()
    trainer.state.global_step, trainer.state.max_steps = 100, 135
    script = SimpleNamespace(run_trainer=Mock())
    monkeypatch.setitem(sys.modules, "halo.entrypoints.script", script)
    monkeypatch.setattr("runpy.run_path", lambda *a, **k: script.run_trainer(trainer, Mock()))
    with pytest.raises(RuntimeError, match="final planned global_step"):
        exec(modal_sft.final_save_script(), {})
    trainer.save_model.assert_not_called()


@pytest.mark.parametrize(
    "extra",
    [
        ["--gpu", "B200"],
        ["--timeout-seconds", "0"],
        ["--timeout-seconds", "86401"],
        ["--max-usd", "nan"],
        ["--max-usd", "-1"],
        ["--max-steps", "0"],
        ["--save-steps", "0"],
        ["--dataset-jsonl", "missing.jsonl"],
    ],
)
def test_invalid_arguments_refused(extra):
    with pytest.raises(SystemExit):
        modal_sft.parse_args(BASE_ARGS + extra)


def test_local_jsonl_and_hf_dataset_are_explicit(tmp_path):
    data = tmp_path / "data.jsonl"
    data.write_text('{"messages": []}\n', encoding="utf-8")
    args = modal_sft.parse_args(BASE_ARGS[:4] + ["--dataset-jsonl", str(data), "--max-usd", "1"])
    config = modal_sft.prepare_config("use_peft: true\nmodel_name_or_path: owner/model", args, "/output")
    assert config["dataset"] == ["/inputs/dataset.jsonl"]
    assert config["output_dir"] == "/output"
    assert config["push_to_hub"] is False
    assert config["report_to"] == "none"
    assert config["save_only_model"] is True


@pytest.mark.parametrize(
    "text",
    [
        "use_peft: false",
        "use_peft: true\nexpert_parallel_size: 8",
        "use_peft: true\nattn_implementation: flash_attention_4",
        "[]",
    ],
)
def test_incompatible_config_refused_before_launch(text):
    with pytest.raises(ValueError):
        modal_sft.prepare_config(text, modal_sft.parse_args(BASE_ARGS), "/output")


def test_step_override_preserves_model_and_recipe_settings():
    config = modal_sft.prepare_config(
        "use_peft: true\nmodel_name_or_path: owner/model\nlora_r: 64\nmax_steps: 500",
        modal_sft.parse_args(BASE_ARGS + ["--max-steps", "3", "--save-steps", "1"]),
        "/output",
    )
    assert config["model_name_or_path"] == "owner/model"
    assert config["lora_r"] == 64
    assert config["max_steps"] == 3
    assert config["save_steps"] == 1


def test_yaml_12_recipe_values_keep_halo_semantics():
    config = modal_sft.prepare_config(
        "use_peft: true\nlearning_rate: 3e-6\neval_strategy: no",
        modal_sft.parse_args(BASE_ARGS),
        "/output",
    )
    assert config["learning_rate"] == 3e-6
    assert config["eval_strategy"] == "no"


@pytest.mark.parametrize("extra", ["", "reset_sinks: true", "reset_sinks: false\nlora_modules_to_save: [lm_head]"])
def test_unservable_gptoss_recipe_is_refused(extra):
    recipe = "use_peft: true\nmodel_name_or_path: unsloth/gpt-oss-20b-BF16\n" + extra
    with pytest.raises(ValueError, match="GPT-OSS adapters for vLLM"):
        modal_sft.prepare_config(recipe, modal_sft.parse_args(BASE_ARGS), "/output")


def test_budget_stops_before_source_upload_or_cloud_calls(monkeypatch):
    snapshot = Mock()
    create = Mock()
    monkeypatch.setattr(modal_sft, "load_ref", snapshot)
    monkeypatch.setattr(modal_sft.modal.Sandbox, "create", create)
    with pytest.raises(ValueError, match="exceeds --max-usd"):
        modal_sft.main(BASE_ARGS + ["--max-usd", "0.01"])
    snapshot.assert_not_called()
    create.assert_not_called()


@pytest.mark.parametrize("failure", [None, OSError("stream disconnected"), KeyboardInterrupt()])
def test_sandbox_terminates_on_success_error_and_interrupt(monkeypatch, tmp_path, failure):
    app = MagicMock()
    monkeypatch.setattr(modal_sft.modal, "App", Mock(return_value=app))
    sandbox = Mock(object_id="sb-test", returncode=0)
    sandbox.stdout = iter(["credential=secret-value\n"])
    sandbox.stderr.read.return_value = ""
    sandbox.wait.side_effect = failure
    create = Mock(return_value=sandbox)
    monkeypatch.setattr(modal_sft.modal.Sandbox, "create", create)
    monkeypatch.setattr(modal_sft.modal.Secret, "from_dict", Mock())
    record = {}

    def call():
        modal_sft.run_sandbox(
            Mock(), Mock(), "pass", modal_sft.parse_args(BASE_ARGS), tmp_path, record, {"HF_TOKEN": "secret-value"}
        )

    if failure is None:
        call()
    else:
        with pytest.raises(type(failure)):
            call()
    sandbox.terminate.assert_called_once_with(wait=True)
    assert create.call_args.kwargs["timeout"] == 1800
    assert create.call_args.kwargs["gpu"] == "H200"
    assert create.call_args.kwargs["cpu"] == (4, 4)
    assert create.call_args.kwargs["memory"] == (81920, 81920)
    assert json.loads((tmp_path / "run.json").read_text())["terminated"] is True
    assert "secret-value" not in (tmp_path / "trainer.txt").read_text()


def test_cleanup_failure_recorded_without_masking_original_error(monkeypatch, tmp_path):
    monkeypatch.setattr(modal_sft.modal, "App", Mock(return_value=MagicMock()))
    sandbox = Mock(object_id="sb-test", returncode=0)
    sandbox.stdout = iter([])
    sandbox.wait.side_effect = RuntimeError("original failure")
    sandbox.terminate.side_effect = OSError("cleanup failure")
    monkeypatch.setattr(modal_sft.modal.Sandbox, "create", Mock(return_value=sandbox))
    with pytest.raises(RuntimeError, match="original failure"):
        modal_sft.run_sandbox(Mock(), Mock(), "pass", modal_sft.parse_args(BASE_ARGS), tmp_path, {}, {})
    record = json.loads((tmp_path / "run.json").read_text())
    assert record["cleanup_error"] == "OSError: cleanup failure"


@pytest.mark.parametrize("source", [None, "hub", "local"])
def test_remote_bootstrap_keeps_output_empty_and_exports_latest_adapter(monkeypatch, tmp_path, capsys, source):
    output = tmp_path / "checkpoints"
    config = {"output_dir": str(output)}
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(sha="b" * 40)
    monkeypatch.setattr("huggingface_hub.HfApi", Mock(return_value=api))
    if source == "hub":
        config["model_name_or_path"] = "owner/model"
    if source == "local":
        local = tmp_path / "local-model"
        local.mkdir()
        config["model_name_or_path"] = str(local)
    monkeypatch.setenv("HF_TOKEN", "test-secret-for-redaction")
    monkeypatch.setattr(modal_sft, "redacted_remote_script", lambda code: code)
    monkeypatch.setattr(modal_sft, "remote_setup", lambda: "import os, sys\nfrom pathlib import Path\n")
    command = modal_sft.build_remote_command(config, None, "a" * 40)
    command = command.replace("Path('/tmp/modal-sft.yaml')", f"Path({str(tmp_path / 'config.yaml')!r})")
    compile(command, "modal-sft-remote", "exec")

    def train(argv, **kwargs):
        assert not output.exists()
        assert argv[2] == "-c"
        assert "trainer.save_model" in argv[3]
        for step in (1, 10):
            checkpoint = output / f"checkpoint-{step}"
            checkpoint.mkdir(parents=True)
            (checkpoint / "adapter_config.json").write_text("{}")
            (checkpoint / "adapter_model.safetensors").write_text(str(step))
        (output / "adapter_config.json").write_text("{}")
        (output / "adapter_model.safetensors").write_text("13")
        (output / "trainer_state.json").write_text(json.dumps({"global_step": 13, "max_steps": 13}))
        process = MagicMock()
        process.__enter__.return_value = process
        process.stdout = iter(["test-secret-for-redaction\n"])
        process.wait.return_value = 0
        return process

    monkeypatch.setattr(modal_sft, "logger", Mock())
    monkeypatch.setattr("subprocess.Popen", train)
    sync = Mock()
    monkeypatch.setattr("subprocess.run", sync)
    monkeypatch.setattr("subprocess.check_output", lambda *args, **kwargs: "NVIDIA H200, 140000, 141000\n")
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=200 * 1024**3))
    read_text = Path.read_text

    def read(path, *args, **kwargs):
        if path.as_posix() == "/proc/meminfo":
            return f"MemAvailable: {80 * 1024**2} kB\n"
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    exec(command, {})
    assert (tmp_path / "adapter/adapter_model.safetensors").read_text() == "13"
    sync.assert_called_once_with(["sync", "/mnt/halo"], check=True)
    provenance = json.loads((tmp_path / "adapter/training_provenance.json").read_text())
    assert provenance["source_commit"] == "a" * 40
    assert provenance["global_step"] == 13
    assert "test-secret-for-redaction" not in capsys.readouterr().out
    if source == "hub":
        assert provenance["model_revision"] == "b" * 40
        api.repo_info.assert_called_once_with("owner/model", repo_type="model", revision=None)
    else:
        api.repo_info.assert_not_called()


def test_sigterm_enters_cleanup_path():
    with pytest.raises(KeyboardInterrupt):
        modal_sft.stop_on_signal(signal.SIGTERM, None)


def test_public_upload_target_refused_before_gpu(monkeypatch):
    monkeypatch.setattr(modal_sft, "load_ref", lambda ref: ("a" * 40, b"archive"))
    monkeypatch.setattr(modal_sft, "read_ref_file", lambda ref, path: "use_peft: true")
    monkeypatch.setattr(modal_sft, "project_secret", lambda name: "secret-value")
    api = Mock()
    api.repo_info.return_value = SimpleNamespace(private=False)
    monkeypatch.setattr(modal_sft, "HfApi", Mock(return_value=api))
    create = Mock()
    monkeypatch.setattr(modal_sft.modal.Sandbox, "create", create)
    with pytest.raises(ValueError, match="PRIVATE"):
        modal_sft.main(BASE_ARGS + ["--hf-repo", "owner/public", "--hf-token-from-host"])
    create.assert_not_called()


def _launch_capturing_secrets(monkeypatch, tmp_path, extra):
    monkeypatch.setattr(modal_sft, "load_ref", lambda ref: ("a" * 40, b"archive"))
    monkeypatch.setattr(modal_sft, "read_ref_file", lambda *a: "use_peft: true")
    monkeypatch.setattr(modal_sft, "new_run", lambda *a: (tmp_path, {}))
    monkeypatch.setattr(modal_sft, "project_secret", lambda name: "host-login-sentinel")
    monkeypatch.setattr(modal_sft.modal.Image, "from_registry", Mock(return_value=MagicMock()))
    monkeypatch.setattr(modal_sft.modal.Volume, "from_name", Mock())
    launch = Mock()
    monkeypatch.setattr(modal_sft, "run_sandbox", launch)
    modal_sft.main(BASE_ARGS + extra)
    return launch.call_args


def test_public_training_forwards_no_host_hub_login_unless_asked(monkeypatch, tmp_path):
    call = _launch_capturing_secrets(monkeypatch, tmp_path, [])
    assert call.args[6] == {}
    assert call.kwargs["modal_secrets"] is None


def test_host_hub_login_is_forwarded_only_with_explicit_opt_in(monkeypatch, tmp_path):
    call = _launch_capturing_secrets(monkeypatch, tmp_path, ["--hf-token-from-host"])
    assert call.args[6] == {"HF_TOKEN": "host-login-sentinel"}


def test_named_secret_and_host_login_are_exclusive():
    with pytest.raises(SystemExit):
        modal_sft.parse_args(BASE_ARGS + ["--secret", "halo-hf", "--hf-token-from-host"])


def test_replay_source_is_kept_with_teacher(tmp_path):
    replay = tmp_path / "replay.jsonl"
    replay.write_text('{"messages": []}\n')
    args = modal_sft.parse_args(BASE_ARGS + ["--replay-jsonl", str(replay)])
    config = modal_sft.prepare_config("use_peft: true", args, "/output")
    assert config["dataset"] == ["owner/data", "/inputs/replay.jsonl"]
    args = modal_sft.parse_args(BASE_ARGS + ["--replay-dataset", "owner/replay@train"])
    assert modal_sft.prepare_config("use_peft: true", args, "/output")["dataset"] == [
        "owner/data",
        "owner/replay@train",
    ]


def test_dry_run_has_no_secret_or_cloud_access(monkeypatch, tmp_path):
    monkeypatch.setattr(modal_sft, "load_ref", lambda ref: ("a" * 40, b"archive"))
    monkeypatch.setattr(modal_sft, "read_ref_file", lambda *a: "use_peft: true\nmodel_name_or_path: owner/base")
    monkeypatch.setattr(modal_sft, "new_run", lambda *a: (tmp_path, {}))
    secret, cloud = Mock(side_effect=AssertionError("secret read")), Mock(side_effect=AssertionError("cloud call"))
    monkeypatch.setattr(modal_sft, "project_secret", secret)
    monkeypatch.setattr(modal_sft.modal.Secret, "from_name", cloud)
    monkeypatch.setattr(modal_sft.modal.Sandbox, "create", cloud)
    result = modal_sft.main(BASE_ARGS + ["--secret", "halo-hf", "--replay-dataset", "owner/replay", "--dry-run"])
    assert result["status"] == "dry-run"
    assert result["config"]["dataset"] == ["owner/data", "owner/replay"]
    assert "model_revision" in result["command"]
    assert "training_provenance.json" in result["command"]
    secret.assert_not_called()
    cloud.assert_not_called()


def test_remote_hub_exception_redacts_named_secret_and_all_tracebacks(monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "named-modal-secret-value")
    monkeypatch.setattr(modal_sft, "remote_setup", lambda: "import os, sys\nfrom pathlib import Path\n")
    api = Mock()
    api.repo_info.side_effect = RuntimeError("upload failed named-modal-secret-value")
    monkeypatch.setattr("huggingface_hub.HfApi", Mock(return_value=api))
    command = modal_sft.build_remote_command({"model_name_or_path": "owner/model"}, None, "a" * 40)
    with pytest.raises(SystemExit) as stopped:
        exec(command, {})
    assert stopped.value.code == 1
    output = capsys.readouterr()
    assert "named-modal-secret-value" not in output.out + output.err
    assert "[REDACTED]" in output.err


def test_merge_stage_label_and_failed_cleanup_are_persisted_under_signal_shield(monkeypatch, tmp_path):
    app = Mock(return_value=MagicMock())
    monkeypatch.setattr(modal_sft.modal, "App", app)
    sandbox = Mock(object_id="sb-test", returncode=0)
    sandbox.stdout = iter([])
    sandbox.stderr.read.return_value = ""

    def terminate(**kwargs):
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
        raise OSError("teardown failed")

    sandbox.terminate.side_effect = terminate
    monkeypatch.setattr(modal_sft.modal.Sandbox, "create", Mock(return_value=sandbox))
    with pytest.raises(OSError, match="teardown failed"):
        modal_sft.run_sandbox(Mock(), Mock(), "pass", modal_sft.parse_args(BASE_ARGS), tmp_path, {}, {}, stage="merge")
    app.assert_called_once_with("halo-modal-merge")
    record = json.loads((tmp_path / "run.json").read_text())
    assert record["status"] == "failed"
    assert record["cleanup_error"] == "OSError: teardown failed"


def test_named_secret_host_failures_redact_all_sensitive_values(monkeypatch, tmp_path):
    monkeypatch.setattr(modal_sft, "sensitive_values", lambda: ("modal-token-secret-value",))
    monkeypatch.setattr(modal_sft.modal, "App", Mock(return_value=MagicMock()))
    sandbox = Mock(object_id="sb-test", returncode=0)
    sandbox.stdout = iter([])
    sandbox.wait.side_effect = RuntimeError("transport modal-token-secret-value")
    monkeypatch.setattr(modal_sft.modal.Sandbox, "create", Mock(return_value=sandbox))
    with pytest.raises(RuntimeError):
        modal_sft.run_sandbox(Mock(), Mock(), "pass", modal_sft.parse_args(BASE_ARGS), tmp_path, {}, {})
    persisted = (tmp_path / "run.json").read_text()
    assert "modal-token-secret-value" not in persisted
    assert "[REDACTED]" in persisted


def test_lost_client_connection_leaves_sandbox_running_under_its_timeout(monkeypatch, tmp_path):
    app = MagicMock()
    app_cls = Mock(return_value=app)
    monkeypatch.setattr(modal_sft.modal, "App", app_cls)
    sandbox = Mock(object_id="sb-test", returncode=0)
    sandbox.stdout = iter([])
    sandbox.wait.side_effect = modal_sft.modal.exception.ConnectionError("getaddrinfo failed")
    create = Mock(return_value=sandbox)
    monkeypatch.setattr(modal_sft.modal.Sandbox, "create", create)
    with pytest.raises(modal_sft.modal.exception.ConnectionError):
        modal_sft.run_sandbox(Mock(), Mock(), "pass", modal_sft.parse_args(BASE_ARGS), tmp_path, {}, {})
    app.run.assert_called_once_with(detach=True)
    sandbox.terminate.assert_not_called()
    assert create.call_args.kwargs["timeout"] == 1800
    record = json.loads((tmp_path / "run.json").read_text())
    assert record["status"] == "detached"
    assert "terminated" not in record
