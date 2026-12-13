"""Host validation and portable serving commands never allocate compute."""

import shlex
from unittest.mock import Mock, call

import pytest

from competition.infra import eval_runtime
from competition.infra import h200_session as session

PARSER = """
import argparse
_DEFAULT_SEED = 20261205
RESERVED_EXTRA_FLAGS = ('--request_timeout', '--model')
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--time_budget', type=float)
    parser.add_argument('--no_fresh', action='store_true')
    parser.add_argument('--fresh_seed', type=int)
    parser.add_argument('--extra', nargs=argparse.REMAINDER)
"""


def archived_sources(monkeypatch, *, contract="rollout_max_tokens: 12288\n"):
    files = {
        session.run_eval.EVALUATOR: PARSER,
        "competition/patchproof/serving.py": "parser.add_argument('--health_timeout', type=float)",
        "competition/patchproof/configs/eval-contract-gptoss-20b.yaml": contract,
    }
    monkeypatch.setattr(session.subprocess, "run", Mock())
    monkeypatch.setattr(session, "read_ref_file", lambda sha, path: files.get(path, ""))


def test_context_window_matches_runtime_and_has_contract_headroom(monkeypatch):
    archived_sources(monkeypatch)
    argv = session.server_arguments()
    assert argv[argv.index("--max-model-len") + 1] == "131072"
    assert repr(argv) in session.server_code()
    assert session.preflight("sha", ["eval_sweep"]) == []
    assert any("headroom" in error for error in session.preflight("sha", ["eval_sweep"], max_model_len=16384))
    archived_sources(monkeypatch, contract="rollout_max_tokens: 100000\n")
    assert any("headroom" in error for error in session.preflight("sha", ["eval_sweep"]))


def test_portable_line_pins_image_and_static_adapter():
    line = session.judge_launch_line(session.parse_args(["--hf-repo", "owner/zero"]))
    argv = shlex.split(line)
    assert argv[:2] == ["docker", "run"]
    assert session.SERVER_IMAGE in argv
    assert "VLLM_SERVER_DEV_MODE=0" in argv
    assert "VLLM_ALLOW_RUNTIME_LORA_UPDATING=False" in argv
    assert argv[argv.index("--entrypoint") + 1] == "vllm"
    assert argv[argv.index(session.SERVER_IMAGE) + 1] == "serve"
    assert argv[argv.index("--host") + 1] == "0.0.0.0"
    assert argv[argv.index("--chat-template") + 1] == "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    assert "--enable-prefix-caching" in argv
    assert argv[argv.index("--lora-modules") + 1] == "patchproof=owner/zero"
    assert "/tmp/halo-source" not in line
    assert "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True" not in line
    assert "$PWD/jinja-templates:/jinja-templates:ro" in line
    no_adapter = session.judge_launch_line(session.parse_args(["--steps", "serve"]))
    assert "--lora-modules" not in no_adapter


@pytest.mark.parametrize(
    "extra", [["--request_timeout", "600"], ["--time_budget", "bad"], ["--extra", "--request_time", "600"]]
)
def test_invalid_eval_options_are_rejected_before_modal(monkeypatch, extra):
    archived_sources(monkeypatch)
    assert session.preflight("sha", ["eval_sweep"], eval_args=extra)


def test_eval_parser_checks_seed_and_accepts_archived_serving_flags(monkeypatch):
    archived_sources(monkeypatch)
    assert session.preflight("sha", ["eval_sweep"], seed=20261205)
    assert session.preflight("sha", ["eval_sweep"], eval_args=["--fresh_seed=20261205", "--no_fresh"])
    assert not session.preflight("sha", ["eval_sweep"], seed=20261205, eval_args=["--no_fresh"])
    assert not session.preflight("sha", ["eval_sweep"], eval_args=["--time_budget", "6000", "--health_timeout", "600"])


def test_eval_parser_accepts_path_converter():
    session.validate_eval_args([PARSER + "\nparser.add_argument('--file', type=Path)"], ["--file", "data.jsonl"], 42)


@pytest.mark.parametrize("converter", ["custom_type", "module.convert"])
def test_unsupported_eval_converter_is_a_preflight_error(monkeypatch, converter):
    archived_sources(monkeypatch)
    monkeypatch.setattr(
        session, "read_ref_file", lambda sha, path: PARSER + f"\nparser.add_argument('--file', type={converter})"
    )
    errors = session.preflight("sha", ["eval_sweep"])
    assert any("Unsupported evaluator type" in error for error in errors)


@pytest.mark.parametrize("backend,valid", [("bubblewrap", True), ("modal", True), ("remote", True), ("local", False)])
def test_eval_parser_resolves_archived_backend_choices(monkeypatch, backend, valid):
    archived_sources(monkeypatch)
    files = {
        session.run_eval.EVALUATOR: PARSER
        + "\nparser.add_argument('--sandbox_backend', choices=list(ISOLATED_AGENT_BACKENDS))",
        "competition/patchproof/sandbox_policy.py": "ISOLATED_AGENT_BACKENDS = ('bubblewrap', 'modal', 'remote')",
        "competition/patchproof/configs/eval-contract-gptoss-20b.yaml": "rollout_max_tokens: 12288",
    }
    monkeypatch.setattr(session, "read_ref_file", lambda sha, path: files.get(path, ""))
    assert bool(session.preflight("sha", ["eval_sweep"], eval_args=["--sandbox_backend", backend])) is not valid


def test_unresolved_eval_choices_fail_without_executing_source():
    with pytest.raises(ValueError, match="Unsupported evaluator choices"):
        session.validate_eval_args(["parser.add_argument('--mode', choices=get_choices())"], [], 42)


def test_runtime_preflight_uses_eval_venv_and_one_deadline(monkeypatch):
    calls = []
    clock = iter([100, 101, 110, 115, 120])
    monkeypatch.setattr(session.subprocess, "run", lambda argv, **kwargs: calls.append((argv, kwargs)))
    monkeypatch.setattr(session.time, "monotonic", lambda: next(clock))
    exec(eval_runtime.runtime_preflight_code(), {})
    assert len(calls) == 4
    assert all(argv[0] == eval_runtime.EVAL_PYTHON for argv, _ in calls)
    assert [kwargs["timeout"] for _, kwargs in calls] == [119, 110, 105, 100]
    assert all(kwargs["check"] for _, kwargs in calls)
    assert calls[0][0][1] == "-c"
    assert "BubblewrapSandbox" in calls[0][0][2]
    assert calls[1][0][1:] == ["competition/patchproof/eval_patchproof.py", "--help"]
    assert calls[2][0][1:] == ["-c", "import scripts.environments.inference.eval_env"]
    assert calls[3][0][1:] == ["competition/patchproof/build_replay.py", "--help"]


def test_failed_runtime_preflight_stops_before_model_download(monkeypatch):
    calls = []

    def fail(argv, **kwargs):
        calls.append(argv)
        raise session.subprocess.CalledProcessError(1, argv)

    monkeypatch.setattr(session.subprocess, "run", fail)
    code = eval_runtime.runtime_preflight_code() + "\nmodel_download()\n"
    download = Mock()
    with pytest.raises(session.subprocess.CalledProcessError):
        exec(code, {"model_download": download})
    assert len(calls) == 1
    download.assert_not_called()


def test_evaluator_image_preserves_server_environment(monkeypatch):
    image = Mock()
    image.env.return_value = image
    image.entrypoint.return_value = image
    image.apt_install.return_value = image
    image.run_commands.return_value = image
    registry = Mock(return_value=image)
    monkeypatch.setattr(eval_runtime.modal.Image, "from_registry", registry)
    assert eval_runtime.evaluator_image() is image
    assert registry.call_args.args == (session.SERVER_IMAGE,)
    image.env.assert_called_once_with({"PYTHONPATH": ""})
    assert image.apt_install.call_args_list == [call("bubblewrap"), call("uidmap")]
    commands = "\n".join(argument for invocation in image.run_commands.call_args_list for argument in invocation.args)
    assert "python -m venv --copies --system-site-packages /usr/local/evalenv" in commands
    assert "/usr/local/evalenv/bin/python -m pip install ray==2.58.0 datasets==5.0.1" in commands
    assert "Base distributions unchanged; vLLM import PASS" in commands
    assert "PATH=" not in commands
