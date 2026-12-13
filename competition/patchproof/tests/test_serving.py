"""Serving-lifecycle tests: the compose environment, the served-model plan, and the /health poll."""

import http.server
import subprocess as _sp
import threading

import pytest

from competition.patchproof.eval_patchproof import parse_args
from competition.patchproof.serving import (
    ComposeRunner,
    build_serve_plan,
    compose_env,
    health_url,
    wait_until_healthy,
)

pytestmark = pytest.mark.cpu


def test_compose_env_sets_model_devices_and_port():
    env = compose_env("openai/gpt-oss-20b", gpus="0,1", tp=2, port=8001)
    assert env["VLLM_MODEL"] == "openai/gpt-oss-20b"
    assert env["VLLM_CUDA_DEVICES"] == "0,1"
    assert env["VLLM_TP"] == "2"
    assert env["VLLM_PORT"] == "8001"


def test_compose_env_lora_adapter_serves_under_patchproof():
    env = compose_env("unsloth/gpt-oss-20b-BF16", adapter="org/patchproof-lora")
    assert "--enable-lora" in env["VLLM_EXTRA_ARGS"]
    assert "patchproof=org/patchproof-lora" in env["VLLM_EXTRA_ARGS"]


def test_compose_env_keeps_extra_args_without_adapter():
    env = compose_env("x/y", extra_args=["--enable-prefix-caching"])
    assert env["VLLM_EXTRA_ARGS"] == "--max-num-seqs 64 --enable-prefix-caching"


def test_compose_env_sets_gptoss_parser_and_chat_template_vars():
    env = compose_env("openai/gpt-oss-20b")
    assert env["VLLM_TOOL_PARSER_PLUGIN"] == "/opt/gpt_oss_text_tool_parser.py"
    assert env["VLLM_TOOL_PARSER"] == "gpt_oss_text"
    assert env["VLLM_REASONING_PARSER_PLUGIN"] == "/opt/gpt_oss_reasoning_parser.py"
    assert env["VLLM_REASONING_PARSER"] == "openai_gptoss"
    assert env["VLLM_CHAT_TEMPLATE"] == "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"


def test_compose_env_omits_gptoss_vars_for_other_models():
    env = compose_env("Qwen/Qwen3.5-20B")
    assert "VLLM_TOOL_PARSER_PLUGIN" not in env
    assert "VLLM_TOOL_PARSER" not in env
    assert "VLLM_REASONING_PARSER_PLUGIN" not in env
    assert "VLLM_REASONING_PARSER" not in env
    assert "VLLM_CHAT_TEMPLATE" not in env


_GPTOSS_KEYS = (
    "VLLM_TOOL_PARSER_PLUGIN",
    "VLLM_TOOL_PARSER",
    "VLLM_REASONING_PARSER_PLUGIN",
    "VLLM_REASONING_PARSER",
    "VLLM_CHAT_TEMPLATE",
)


def test_compose_env_serves_the_shipped_checkpoint_like_its_base():
    # The checkpoint ID spells the family "gptoss"; it must get the same parsers and template as its base.
    tuned = compose_env("gudman1/patchproof-gptoss20b-sft600-merged")
    base = compose_env("unsloth/gpt-oss-20b-BF16")
    assert {key: tuned[key] for key in _GPTOSS_KEYS} == {key: base[key] for key in _GPTOSS_KEYS}


def test_compose_env_pins_the_shipped_checkpoint_revision():
    revision = "3efb2bd29265f4ad6fa6a1e0579c102397f5aa20"
    tuned = compose_env("gudman1/patchproof-gptoss20b-sft600-merged")["VLLM_EXTRA_ARGS"].split()
    assert tuned[tuned.index("--revision") + 1] == revision
    assert tuned[tuned.index("--tokenizer-revision") + 1] == revision
    assert "--revision" not in compose_env("unsloth/gpt-oss-20b-BF16")["VLLM_EXTRA_ARGS"]


@pytest.mark.parametrize(
    "model", ["gudman1/patchproof-gptoss20b-sft600-merged", "unsloth/gpt-oss-20b-BF16", "openai/gpt-oss-20b"]
)
def test_manifest_eval_command_self_managed_server_gets_gptoss_parsers(model):
    args = parse_args(["--model", model, "--seed", "20270101", "--concurrency", "32"])
    _, served, env = build_serve_plan(args, environ={}, which=lambda _: "/usr/bin/docker")
    assert served == model
    expected = compose_env("openai/gpt-oss-20b")
    assert {key: env[key] for key in _GPTOSS_KEYS} == {key: expected[key] for key in _GPTOSS_KEYS}


def test_compose_env_sets_scratch_and_pinned_vllm_image(monkeypatch, tmp_path):
    # Findings #31/#38: a clean shell has no HALO_SCRATCH; compose_env must supply one and pin the tag.
    monkeypatch.delenv("HALO_SCRATCH", raising=False)
    monkeypatch.delenv("VLLM_IMAGE", raising=False)
    env = compose_env("unsloth/gpt-oss-20b-BF16")
    assert env["HALO_SCRATCH"]
    assert env["VLLM_IMAGE"] == "halo:vllm-0.32.0-1.3.0"


def test_compose_env_respects_caller_scratch_and_image(monkeypatch):
    monkeypatch.setenv("HALO_SCRATCH", "/mnt/data/scratch")
    monkeypatch.setenv("VLLM_IMAGE", "registry.example.com/halo:vllm-custom")
    env = compose_env("x/y")
    assert env["HALO_SCRATCH"] == "/mnt/data/scratch"
    assert env["VLLM_IMAGE"] == "registry.example.com/halo:vllm-custom"


def test_compose_env_adapter_sets_max_lora_rank_64():
    env = compose_env("unsloth/gpt-oss-20b-BF16", adapter="org/patchproof-lora")
    assert "--max-lora-rank" in env["VLLM_EXTRA_ARGS"]
    assert "64" in env["VLLM_EXTRA_ARGS"].split()


def _serve(port: int, status: int = 200):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(status)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", port), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def test_wait_until_healthy_returns_when_endpoint_answers():
    server = _serve(0)
    port = server.server_address[1]
    try:
        wait_until_healthy(health_url(port), timeout=10, interval=0.05)
    finally:
        server.shutdown()


def test_wait_until_healthy_raises_after_timeout():
    # A server that keeps answering 503 (model still loading): the poll never succeeds.
    server = _serve(0, status=503)
    port = server.server_address[1]
    try:
        with pytest.raises(TimeoutError):
            wait_until_healthy(health_url(port), timeout=0.3, interval=0.05)
    finally:
        server.shutdown()


def test_build_serve_plan_base_url_bypasses_compose():
    args = type("Args", (), {"base_url": "http://h:9000/v1", "model": None, "adapter": None})()
    base_url, served_model, env = build_serve_plan(args)
    assert base_url == "http://h:9000/v1"
    assert served_model is None
    assert env == {}


def test_build_serve_plan_base_url_keeps_served_model_name():
    args = type("Args", (), {"base_url": "http://h:9000/v1", "model": "openai/gpt-oss-20b", "adapter": None})()
    base_url, served_model, env = build_serve_plan(args)
    assert base_url == "http://h:9000/v1"
    assert served_model == "openai/gpt-oss-20b"
    assert env == {}


def test_build_serve_plan_base_url_with_adapter_serves_patchproof():
    args = type(
        "Args", (), {"base_url": "http://h:9000/v1", "model": "openai/gpt-oss-20b", "adapter": "org/pp-lora"}
    )()
    base_url, served_model, env = build_serve_plan(args)
    assert base_url == "http://h:9000/v1"
    assert served_model == "patchproof"
    assert env == {}


def test_build_serve_plan_requires_model_without_base_url():
    args = type("Args", (), {"base_url": None, "model": None})()
    with pytest.raises(SystemExit):
        build_serve_plan(args)


def test_runner_commands_are_compose_up_and_down(monkeypatch):
    runner = ComposeRunner()
    assert runner._base() == ["docker", "compose", "-f", runner.compose_file]
    # The up/down methods append the right subcommand and service to the base.
    recorded = []

    def fake_run(cmd, **kwargs):
        recorded.append(cmd)
        return _sp.CompletedProcess(cmd, 0)

    monkeypatch.setattr(_sp, "run", fake_run)
    up_env = {"VLLM_MODEL": "x/y"}
    up = ComposeRunner()
    up.up(up_env)
    down = ComposeRunner()
    down.down()
    assert recorded[0] == ["docker", "compose", "-f", runner.compose_file, "up", "-d", "vllm-server"]
    assert recorded[1] == ["docker", "compose", "-f", runner.compose_file, "down", "--remove-orphans"]
