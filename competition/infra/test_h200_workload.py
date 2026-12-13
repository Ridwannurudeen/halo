"""Exercise H200 workload transitions and HTTP boundaries without GPU allocation."""

import io
import json
import sys
import threading
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call
from urllib.request import Request, urlopen

import pytest

from competition.infra import h200_workload


@pytest.fixture(autouse=True)
def no_external_work(monkeypatch):
    monkeypatch.setattr(
        h200_workload.urllib.request, "urlopen", Mock(side_effect=AssertionError("Unexpected HTTP request"))
    )
    monkeypatch.setattr(h200_workload.subprocess, "run", Mock(side_effect=AssertionError("Unexpected subprocess")))


def test_health_precedes_measurements_and_normalizes_url(tmp_path, monkeypatch):
    response = MagicMock(status=200)
    response.__enter__.return_value = response
    request = Mock(return_value=response)
    monkeypatch.setattr(h200_workload.urllib.request, "urlopen", request)
    monkeypatch.setattr(h200_workload, "request_json", Mock(return_value={"data": [{"id": "base"}]}))
    result = h200_workload.run_workload({"steps": ["serve", "teardown"]}, "http://server:8000/v1/", tmp_path)
    assert result["serve"]["status"] == "complete"
    request.assert_called_once_with("http://server:8000/health", timeout=5)


@pytest.mark.parametrize("failure", [OSError("not ready"), None])
def test_health_timeout_records_failure_and_never_runs_workloads(tmp_path, monkeypatch, failure):
    response = MagicMock(status=503)
    response.__enter__.return_value = response
    monkeypatch.setattr(h200_workload.urllib.request, "urlopen", Mock(side_effect=failure, return_value=response))
    monkeypatch.setattr(h200_workload.time, "monotonic", Mock(side_effect=[0, 601, 602]))
    replay = Mock()
    monkeypatch.setattr(h200_workload, "command", replay)
    with pytest.raises(TimeoutError, match="600 seconds"):
        h200_workload.run_workload({"steps": ["replay"]}, "http://server/v1", tmp_path)
    replay.assert_not_called()
    assert json.loads((tmp_path / "workload.json").read_text())["serve"]["status"] == "failed"


@pytest.mark.parametrize(
    ("returncode", "allow_short", "succeeds"), [(0, False, True), (1, True, True), (1, False, False), (2, True, False)]
)
def test_command_streams_logs_and_only_accepts_explicit_short_result(
    tmp_path, monkeypatch, returncode, allow_short, succeeds
):
    monkeypatch.setenv("HF_TOKEN", "test-credential")
    monkeypatch.setenv("WORKLOAD_TEST_VALUE", "preserved")
    argv = ["python", "build_replay.py", "--total", "50"]

    def run(command, *, stdout, stderr, env, check):
        assert command == argv
        assert "HF_TOKEN" not in env
        assert env["WORKLOAD_TEST_VALUE"] == "preserved"
        assert check is False
        stdout.write("replay summary\n")
        stderr.write("diagnostic\n")
        return SimpleNamespace(returncode=returncode)

    monkeypatch.setattr(h200_workload.subprocess, "run", run)
    output = tmp_path / "replay.stdout.txt"
    if succeeds:
        assert h200_workload.command(argv, output, allow_short=allow_short) == "replay summary\n"
    else:
        with pytest.raises(RuntimeError, match=f"build_replay.py exited {returncode}"):
            h200_workload.command(argv, output, allow_short=allow_short)
    assert output.read_text() == "replay summary\n"
    assert output.with_suffix(".stderr.txt").read_text() == "diagnostic\n"
    assert json.loads(output.with_suffix(".command.json").read_text()) == argv


@pytest.mark.parametrize(
    ("rows", "candidates", "bad", "proceed", "fraction"),
    [
        (1, 100, 29, True, 0.29),
        (1, 100, 30, False, 0.30),
        (1, 100, 31, False, 0.31),
        (0, 100, 0, False, 0),
        (1, 0, 0, False, 1),
    ],
)
def test_replay_requires_kept_rows_and_strictly_less_than_thirty_percent_parser_drops(
    rows, candidates, bad, proceed, fraction
):
    summary = {"rows": rows, "sources": {"first": {"candidates": candidates, "reasoning_shape": bad}}}
    assert h200_workload.replay_continue(summary) == (proceed, fraction)


def test_replay_drop_fraction_uses_all_candidates_and_only_parser_reasons():
    summary = {
        "rows": 1,
        "sources": {
            "first": {"candidates": 100, "reasoning_shape": 10, "text_after_call": 20, "unparsed_call": 5},
            "second": {
                "candidates": 200,
                "reasoning_shape": 15,
                "text_after_call": 20,
                "unparsed_call": 19,
                "validation": 100,
                "duplicate": 50,
            },
        },
    }
    proceed, fraction = h200_workload.replay_continue(summary)
    assert proceed is True
    assert fraction == pytest.approx(89 / 300)


def test_replay_summary_finds_pretty_json_among_logs_and_unrelated_objects():
    summary = {"rows": 20, "sources": {"first": {"candidates": 25}}, "short": True}
    stdout = 'starting {not JSON}\n{"progress": 4}\n' + json.dumps(summary, indent=2) + "\nfinished"
    assert h200_workload.replay_summary(stdout) == summary


@pytest.mark.parametrize("stdout", ["no summary", '{"rows": 1, "sources": {}}', '{"rows":'])
def test_replay_summary_refuses_missing_or_incomplete_summary(stdout):
    with pytest.raises(ValueError, match="Replay did not emit its summary JSON"):
        h200_workload.replay_summary(stdout)


@pytest.mark.parametrize(
    ("pilot_rows", "bad", "short", "totals", "status"),
    [
        (1, 29, False, [50, 1500], "complete"),
        (1, 29, True, [50, 1500], "partial"),
        (1, 30, False, [50], "stopped"),
        (0, 0, False, [50], "stopped"),
    ],
)
def test_replay_pilot_controls_full_run_and_probe_continues(
    tmp_path, monkeypatch, pilot_rows, bad, short, totals, status
):
    health = Mock(return_value={"status": "complete", "models": ["owner/model"], "wall_seconds": 0})
    monkeypatch.setattr(h200_workload, "wait_for_health", health)
    commands = []

    def run(argv, output, *, allow_short=False):
        commands.append(argv)
        if "--total" in argv:
            assert allow_short is True
            total = int(argv[argv.index("--total") + 1])
            target = Path(argv[argv.index("--output") + 1])
            target.write_text('{"row": "kept"}\n')
            summary = {
                "rows": pilot_rows if total == 50 else 1500,
                "sources": {"first": {"candidates": 100, "reasoning_shape": bad}},
                "short": short if total == 1500 else False,
            }
            return "progress\n" + json.dumps(summary)
        assert argv[1] == "competition/patchproof/regression_probe.py"
        assert "--calibrate" in argv
        assert argv[argv.index("--candidate_model") + 1] == "zero"
        Path(argv[argv.index("--calibration") + 1]).write_text('{"band": 0.02}')
        return "calibrated"

    monkeypatch.setattr(h200_workload, "command", run)
    result = h200_workload.run_workload(
        {"steps": ["serve", "replay", "probe_calibrate", "teardown"], "model": "owner/model"},
        "http://server:8000/v1",
        tmp_path,
    )
    assert [int(argv[argv.index("--total") + 1]) for argv in commands if "--total" in argv] == totals
    assert result["replay"]["status"] == status
    assert result["probe_calibrate"]["status"] == "complete"
    assert result["probe_calibrate"]["calibration"] == {"band": 0.02}
    assert set(result) == {"serve", "replay", "probe_calibrate"}
    health.assert_called_once_with("http://server:8000/v1", tmp_path)
    assert json.loads((tmp_path / "workload.json").read_text()) == result
    saved = json.loads((tmp_path / "replay" / "replay.summary.json").read_text())
    assert saved == result["replay"][str(totals[-1])]
    if status == "stopped":
        assert (tmp_path / "replay" / "replay.jsonl").read_bytes() == (
            tmp_path / "replay" / "pilot.jsonl"
        ).read_bytes()


@pytest.mark.parametrize("concurrent_parser", [False, True])
@pytest.mark.parametrize("extras", [[], ["--full"], ["--time_budget", "60", "--extra", "--max_tokens", "512"]])
def test_eval_command_routes_concurrency_to_supported_parser(tmp_path, monkeypatch, concurrent_parser, extras):
    parser = tmp_path / "competition" / "patchproof" / "eval_patchproof.py"
    parser.parent.mkdir(parents=True)
    parser.write_text(
        'parser.add_argument(\n    "--concurrency", type=int)\n' if concurrent_parser else "# archived parser\n"
    )
    monkeypatch.chdir(tmp_path)
    options = {"model": "owner/model", "seed": 42, "eval_args": extras}
    argv = h200_workload.eval_command(options, "http://server:8000/v1", Path("results"), 64)
    assert argv[argv.index("--model") + 1] == options["model"]
    assert argv[argv.index("--seed") + 1] == "42"
    if concurrent_parser:
        assert argv[argv.index("--concurrency") + 1] == "64"
        if extras:
            assert argv[-len(extras) :] == extras
        else:
            assert "--extra" not in argv
        assert "--max_workers" not in argv
        assert "--wave_size" not in argv
    else:
        assert argv[argv.index("--wave_size") + 1] == "152"
        assert argv[argv.index("--extra") + 1 : argv.index("--extra") + 3] == ["--max_workers", "64"]
        assert argv.count("--extra") == 1
        assert "--concurrency" not in argv
        if "--extra" in extras:
            assert argv[-2:] == ["--max_tokens", "512"]
    assert options["eval_args"] == extras


@pytest.mark.parametrize("concurrent_parser", [False, True])
def test_gate_eval_uses_whole_set_and_ignores_sweep_overrides(tmp_path, monkeypatch, concurrent_parser):
    parser = tmp_path / "competition" / "patchproof" / "eval_patchproof.py"
    parser.parent.mkdir(parents=True)
    parser.write_text("parser.add_argument('--concurrency')" if concurrent_parser else "# archived parser\n")
    monkeypatch.chdir(tmp_path)
    argv = h200_workload.eval_command(
        {"model": "owner/model", "seed": 42, "eval_args": ["--time_budget", "1"]},
        "http://server:8000/v1",
        Path("results"),
        32,
        gate=Path("gate.jsonl"),
    )
    assert "--full" in argv
    assert argv[argv.index("--dataset") + 1] == "gate.jsonl"
    assert argv[argv.index("--num_examples") + 1] == "408"
    assert argv[argv.index("--num_samples") + 1] == "1"
    assert argv[argv.index("--max_turns") + 1] == "20"
    assert "--time_budget" not in argv
    assert argv[argv.index("--concurrency" if concurrent_parser else "--max_workers") + 1] == "32"
    if not concurrent_parser:
        assert argv[argv.index("--wave_size") + 1] == "408"


def test_evaluation_metrics_count_tokens_deadlines_and_family_objectives(tmp_path):
    summary = {"exploitfix@1": 1.0, "pq_ready@1": 0.5, "judged_subset": {"status": "complete"}}
    (tmp_path / "summary-seed42.json").write_text(json.dumps(summary))
    records = [
        {"type": "header", "stats": {"completion_tokens": 10000, "deadline_cut": True}},
        {
            "type": "episode",
            "id": "q1",
            "group": "pq",
            "info": {"pq_ready": 1, "exploitfix": 0},
            "stats": {"completion_tokens": 10},
        },
        {
            "type": "episode",
            "id": "q2",
            "info": {"metric": "pq", "pq_ready": 0, "exploitfix": 1},
            "stats": {"completion_tokens": 20, "deadline_cut": True},
        },
        {
            "type": "episode",
            "id": "e1",
            "group": "exploitfix",
            "info": {"pq_ready": 0, "exploitfix": 1},
            "stats": {"completion_tokens": 100},
        },
        {
            "type": "episode",
            "id": "e2",
            "generation_error": "endpoint failed",
            "stats": {"completion_tokens": 200, "deadline_cut": True},
        },
    ]
    (tmp_path / "trajectories.jsonl").write_text("\n".join(json.dumps(record) for record in records) + "\n\n")
    dataset = tmp_path / "gate.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"task_id": task, "family": family})
            for task, family in [
                ("q1", "pq_kem_rsa"),
                ("q2", "pq_kem_rsa"),
                ("e1", "sql_injection"),
                ("e2", "sql_injection"),
            ]
        )
    )
    result = h200_workload.evaluation_metrics(tmp_path, 4, 120, dataset)
    assert result["wall_seconds"] == 4
    assert result["tokens_per_second"] == 30
    assert result["completion_tokens"] == {"mean": 82.5, "p50": 20, "p90": 200, "p99": 200}
    assert result["episodes_cut_by_deadline"] == 2
    assert {key: result[key] for key in summary} == summary
    assert result["families"] == {
        "pq_kem_rsa": {"passed": 1, "total": 2, "pass_rate": 0.5},
        "sql_injection": {"passed": 1, "total": 1, "pass_rate": 1.0},
    }


def test_evaluation_metrics_empty_episodes_have_no_token_quantiles(tmp_path):
    (tmp_path / "summary-seed42.json").write_text(
        json.dumps({"exploitfix@1": None, "pq_ready@1": None, "judged_subset": {}})
    )
    (tmp_path / "trajectories.jsonl").write_text("")
    result = h200_workload.evaluation_metrics(tmp_path, 2, 0)
    assert result["completion_tokens"] == {"mean": None, "p50": None, "p90": None, "p99": None}
    assert result["episodes_cut_by_deadline"] == 0
    assert "families" not in result


@pytest.mark.parametrize("count", [0, 2])
def test_evaluation_metrics_requires_one_summary(tmp_path, count):
    for seed in range(count):
        (tmp_path / f"summary-seed{seed}.json").write_text("{}")
    with pytest.raises(ValueError, match="exactly one summary"):
        h200_workload.evaluation_metrics(tmp_path, 1, 0)


def test_generation_counter_sums_model_labels_and_ignores_other_metrics(monkeypatch):
    metrics = b'vllm:generation_tokens_total{model_name="base"} 1.5e2\nvllm:generation_tokens_total{model_name="zero"} 25\nvllm:generation_tokens_total 5\nvllm:prompt_tokens_total 9000\n'
    request = Mock(return_value=io.BytesIO(metrics))
    monkeypatch.setattr(h200_workload.urllib.request, "urlopen", request)
    assert h200_workload.generation_counter("http://server:8000/v1/") == 180
    request.assert_called_once_with("http://server:8000/metrics", timeout=30)


def test_generation_counter_refuses_missing_metric(monkeypatch):
    monkeypatch.setattr(h200_workload.urllib.request, "urlopen", Mock(return_value=io.BytesIO(b"other_metric 1\n")))
    with pytest.raises(ValueError, match="generation_tokens_total"):
        h200_workload.generation_counter("http://server:8000/v1")


def test_request_json_accepts_plain_text_lora_load_response(monkeypatch):
    request = Mock(side_effect=[io.BytesIO(b"Success: LoRA adapter loaded"), io.BytesIO(b'{"choices": [{}]}')])
    monkeypatch.setattr(h200_workload.urllib.request, "urlopen", request)
    payload = {"lora_name": "zero", "lora_path": "owner/private"}
    assert h200_workload.request_json("http://server/v1/load_lora_adapter", payload, allow_text=True) == {
        "response": "Success: LoRA adapter loaded"
    }
    assert h200_workload.request_json("http://server/v1/chat/completions", {"model": "zero"}) == {"choices": [{}]}
    sent = request.call_args_list[0].args[0]
    assert json.loads(sent.data) == payload
    assert sent.get_header("Authorization") == "Bearer EMPTY"


def test_zero_adapter_uses_zero_b_matrices_and_text_load_boundary(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "model_type": "gpt_oss",
                "hidden_size": 64,
                "head_dim": 16,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
            }
        )
    )
    generator = Mock()
    generator.manual_seed.return_value = generator
    torch = SimpleNamespace(
        Generator=Mock(return_value=generator),
        randn=Mock(return_value=MagicMock()),
        zeros=Mock(return_value=object()),
        float32=object(),
    )
    api = Mock()
    api.model_info.return_value = SimpleNamespace(private=True)
    hub = SimpleNamespace(HfApi=Mock(return_value=api), hf_hub_download=Mock(return_value=str(config)))
    safetensors = SimpleNamespace(save_file=Mock())
    imports = Mock(side_effect={"torch": torch, "huggingface_hub": hub, "safetensors.torch": safetensors}.__getitem__)
    monkeypatch.setattr(h200_workload.importlib, "import_module", imports)
    monkeypatch.setenv("HF_TOKEN", "test-credential")
    request = Mock(side_effect=[{"response": "Success"}, {"choices": [{"message": {"content": "OK"}}]}])
    monkeypatch.setattr(h200_workload, "request_json", request)
    options = {"hf_repo": "owner/private", "model": "owner/model", "seed": 42}
    for name in ("HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        monkeypatch.setenv(name, "test-credential")
    h200_workload.prepare_zero_adapter(options, tmp_path)
    request.assert_not_called()
    assert "HF_TOKEN" not in h200_workload.os.environ
    assert "HUGGING_FACE_HUB_TOKEN" not in h200_workload.os.environ
    assert "HF_HUB_TOKEN" not in h200_workload.os.environ
    result = h200_workload.zero_adapter(options, "http://server:8000/v1/", tmp_path)
    assert result == {"hub_id": "owner/private", "rank": 8, "zero_b_matrices": True, "answered": True}
    api.create_repo.assert_called_once_with("owner/private", private=True, exist_ok=True)
    assert api.model_info.call_count == 2
    generator.manual_seed.assert_called_once_with(42)
    assert torch.randn.call_args_list == [call(8, 64, generator=generator, dtype=torch.float32)] * 4
    assert torch.zeros.call_args_list == [call(64, 8, dtype=torch.float32), call(32, 8, dtype=torch.float32)] * 2
    weights = safetensors.save_file.call_args.args[0]
    assert len(weights) == 8
    assert all(value is torch.zeros.return_value for name, value in weights.items() if ".lora_B." in name)
    adapter_config = json.loads((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert adapter_config["target_modules"] == ["q_proj", "v_proj"]
    assert adapter_config["r"] == 8
    assert request.call_args_list[0] == call(
        "http://server:8000/v1/load_lora_adapter",
        {"lora_name": "zero", "lora_path": "owner/private"},
        allow_text=True,
    )
    assert request.call_args_list[1].args[0] == "http://server:8000/v1/chat/completions"
    assert request.call_args_list[1].args[1]["model"] == "zero"
    assert json.loads((tmp_path / "response.json").read_text())["choices"][0]["message"]["content"] == "OK"


def test_null_metrics_and_zero_elapsed(tmp_path):
    (tmp_path / "summary-seed42.json").write_text(
        json.dumps(
            {
                "exploitfix@1": None,
                "pq_ready@1": None,
                "judged_subset": {},
            }
        )
    )
    (tmp_path / "trajectories.jsonl").write_text(
        json.dumps(
            {
                "type": "episode",
                "id": "a",
                "stats": None,
                "info": {"exploitfix": None},
            }
        )
        + "\n"
    )
    dataset = tmp_path / "gate.jsonl"
    dataset.write_text('{"task_id":"a","family":"sql_injection"}\n')
    result = h200_workload.evaluation_metrics(tmp_path, 0, 0, dataset)
    assert result["tokens_per_second"] is None
    assert result["seconds_per_episode"] == 0
    assert result["families"]["sql_injection"]["passed"] == 0


def test_seconds_per_episode_uses_actual_finished_wave_episodes(tmp_path):
    summary = {
        "exploitfix@1": 0,
        "pq_ready@1": None,
        "judged_subset": {"waves": [{"wave": 0, "seconds": 12, "items": 100}]},
    }
    (tmp_path / "summary-seed42.json").write_text(json.dumps(summary))
    episode = json.dumps({"type": "episode", "stats": None}) + "\n"
    (tmp_path / "trajectories.jsonl").write_text(episode * 2)
    wave = tmp_path / "waves" / "wave-00"
    wave.mkdir(parents=True)
    (wave / "trajectories.partial.jsonl").write_text(episode * 2 + '{"type":')
    result = h200_workload.evaluation_metrics(tmp_path, 20, 0)
    assert result["seconds_per_episode"] == 10
    assert result["waves"] == [{"wave": 0, "episodes": 2, "seconds_per_episode": 6}]


@pytest.mark.parametrize(
    "agent_ok,grader_status", [(True, "passed"), (False, "passed"), (True, "error"), (True, "failed")]
)
def test_cpu_sandbox_probe_executes_both_real_boundaries(monkeypatch, agent_ok, grader_status):
    agent = Mock()
    agent.run.return_value = SimpleNamespace(ok=agent_ok, stdout="agent sandbox ready\n")
    monkeypatch.setitem(
        sys.modules, "halo.environments.sandbox.bubblewrap", SimpleNamespace(BubblewrapSandbox=lambda: agent)
    )
    grade = Mock(return_value={"status": grader_status})
    monkeypatch.setitem(
        sys.modules,
        "competition.patchproof.grader",
        SimpleNamespace(run_case=grade),
    )
    run = Mock()
    monkeypatch.setattr(h200_workload.subprocess, "run", run)
    if agent_ok and grader_status == "passed":
        exec(h200_workload.SANDBOX_PROBE, {})
        grade.assert_called_once_with(
            {"allowed_imports": [], "vulnerable_source": "def probe():\n    return 7\n"},
            "def probe():\n    return 7\n",
            "assert service.probe() == 7",
            timeout=10,
            backend="bubblewrap",
        )
        run.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="probe failed"):
            exec(h200_workload.SANDBOX_PROBE, {})
    if not agent_ok:
        grade.assert_not_called()


@pytest.mark.parametrize("filename", ["trajectories.jsonl", "trajectories.partial.jsonl"])
def test_failed_wave_contributes_no_episodes(tmp_path, filename):
    (tmp_path / "summary-seed42.json").write_text(
        json.dumps(
            {
                "exploitfix@1": None,
                "pq_ready@1": None,
                "judged_subset": {"waves": [{"wave": 0, "seconds": 12, "status": "failed"}]},
            }
        )
    )
    (tmp_path / "trajectories.jsonl").write_text("")
    wave = tmp_path / "waves" / "wave-00"
    wave.mkdir(parents=True)
    (wave / filename).write_text('{"type":"episode"}\n')
    result = h200_workload.evaluation_metrics(tmp_path, 20, 0)
    assert result["waves"] == [{"wave": 0, "episodes": 0, "seconds_per_episode": None}]


def test_command_strips_all_hub_tokens_and_accepts_only_explicit_degradation(tmp_path, monkeypatch):
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        monkeypatch.setenv(name, "secret")

    def run(argv, *, env, **kwargs):
        assert not {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"} & env.keys()
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(h200_workload.subprocess, "run", run)
    h200_workload.command(["python", "eval.py"], tmp_path / "eval.txt", allow_degraded=True)


def test_preparation_runs_cpu_checks_before_health(tmp_path, monkeypatch):
    commands = Mock(return_value="")
    monkeypatch.setattr(h200_workload, "command", commands)
    monkeypatch.setattr(h200_workload, "prepare_zero_adapter", Mock(return_value={"hub_id": "owner/private"}))
    options = {"steps": ["zero_adapter", "gate"], "seed": 42}
    h200_workload.prepare_workload(options, tmp_path)
    assert commands.call_count == 2
    assert commands.call_args_list[0].args[0][2] == h200_workload.SANDBOX_PROBE
    assert commands.call_args_list[1].args[0][2] == h200_workload.GATE_GENERATION
    assert (tmp_path / "prepared.json").is_file()


def test_gate_retries_flakes_selects_spares_and_interleaves(tmp_path, monkeypatch):
    families = [f"family-{i}" for i in range(17)]
    tasks = [{"task_id": f"{family}-{i:02}", "family": family} for family in families for i in range(26)]

    def build(plan, *, seed):
        assert plan == {family: {"count": 26} for family in families}
        return {"train": tasks}

    def validate(rows, *, jobs, backend):
        assert jobs == 16 and backend == "bubblewrap"
        if len(rows) == len(tasks):
            failed = [row for row in rows if row["task_id"].endswith(("00", "01", "02"))]
            return [row for row in rows if row not in failed], {
                "dropped_tasks": {row["task_id"]: ["flake"] for row in failed}
            }
        return [row for row in rows if row["task_id"].endswith("00")], {"dropped_tasks": {}}

    def interleave(rows):
        assert len(rows) == 408
        assert all(sum(row["family"] == family for row in rows) == 24 for family in families)
        return [
            row
            for index in range(24)
            for row in rows
            if row["task_id"] == f"{row['family']}-{0 if index == 0 else index + 2:02}"
        ]

    written = Mock()
    monkeypatch.setitem(
        sys.modules,
        "competition.patchproof.generate",
        SimpleNamespace(
            build_and_split=build,
            validate_all=validate,
            interleave_by_family=interleave,
        ),
    )
    monkeypatch.setitem(sys.modules, "competition.patchproof.generator", SimpleNamespace(ALL_CLASSES=families))
    monkeypatch.setitem(
        sys.modules,
        "competition.patchproof.tasks",
        SimpleNamespace(dataset_row=lambda row: row, write_dataset=written),
    )
    monkeypatch.setattr(sys, "argv", ["generate", str(tmp_path / "gate.jsonl"), "42"])
    exec(h200_workload.GATE_GENERATION, {})
    assert len(written.call_args.args[0]) == 408
    assert [row["family"] for row in written.call_args.args[0][:17]] == families


def test_sweep_preserves_degraded_64_and_continues(tmp_path, monkeypatch):
    monkeypatch.setattr(h200_workload, "wait_for_health", Mock(return_value={"status": "complete"}))
    monkeypatch.setattr(h200_workload, "generation_counter", Mock(return_value=10))
    monkeypatch.setattr(
        h200_workload,
        "eval_command",
        lambda options, base_url, folder, concurrency: ["python", "eval.py", str(folder), str(concurrency)],
    )

    def run(argv, **kwargs):
        if "--calibration" in argv:
            Path(argv[argv.index("--calibration") + 1]).write_text("{}")
            return SimpleNamespace(returncode=0)
        folder = Path(argv[2])
        folder.mkdir(parents=True)
        status = "complete" if argv[3] == "32" else "degraded"
        (folder / "summary-seed42.json").write_text(
            json.dumps(
                {
                    "exploitfix@1": None,
                    "pq_ready@1": None,
                    "judged_subset": {"status": status},
                }
            )
        )
        (folder / "trajectories.jsonl").write_text('{"type":"episode","stats":null}\n')
        return SimpleNamespace(returncode=0 if argv[3] == "32" else 3)

    commands = Mock(side_effect=run)
    monkeypatch.setattr(h200_workload.subprocess, "run", commands)
    result = h200_workload.run_workload(
        {"steps": ["eval_sweep", "probe_calibrate"], "model": "base"}, "http://server/v1", tmp_path
    )
    assert result["eval_sweep"]["status"] == "partial"
    assert result["eval_sweep"]["runs"]["64"]["judged_subset"]["status"] == "degraded"
    assert len(commands.call_args_list) == 3
    assert result["probe_calibrate"]["status"] == "complete"


def test_sweep_runs_one_concurrency_32_pass_per_eval_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(h200_workload, "wait_for_health", Mock(return_value={"status": "complete"}))
    monkeypatch.setattr(h200_workload, "generation_counter", Mock(return_value=10))
    monkeypatch.setattr(
        h200_workload,
        "eval_command",
        lambda options, base_url, folder, concurrency: [
            "python",
            "eval.py",
            str(folder),
            str(concurrency),
            str(options["seed"]),
        ],
    )

    def run(argv, **kwargs):
        folder = Path(argv[2])
        folder.mkdir(parents=True)
        (folder / "summary-seed42.json").write_text(
            json.dumps({"exploitfix@1": None, "pq_ready@1": None, "judged_subset": {"status": "complete"}})
        )
        (folder / "trajectories.jsonl").write_text('{"type":"episode","stats":null}\n')
        return SimpleNamespace(returncode=0)

    commands = Mock(side_effect=run)
    monkeypatch.setattr(h200_workload.subprocess, "run", commands)
    result = h200_workload.run_workload(
        {"steps": ["eval_sweep"], "model": "base", "seed": 1, "eval_seeds": [7, 8]}, "http://server/v1", tmp_path
    )
    assert result["eval_sweep"]["status"] == "complete"
    assert sorted(result["eval_sweep"]["runs"]) == ["7", "8"]
    assert [call.args[0][2:] for call in commands.call_args_list] == [
        [str(tmp_path / "eval_sweep" / "seed-7"), "32", "7"],
        [str(tmp_path / "eval_sweep" / "seed-8"), "32", "8"],
    ]


CONCURRENT_PARSER = "parser.add_argument('--concurrency', type=int)"
OPTIONS = {"model": "owner/base", "seed": 7, "eval_args": ["--time_budget", "5"], "steps": []}


def test_eval_command_scores_a_served_adapter_on_the_whole_advisory_split():
    argv = h200_workload.eval_command(
        OPTIONS,
        "http://server/v1",
        Path("out"),
        32,
        parser_source=CONCURRENT_PARSER,
        served_name="ckpt-500",
        advisory=h200_workload.ADVISORY_DATASET,
    )
    assert argv[argv.index("--model") + 1] == "owner/base"
    assert argv[argv.index("--served_name") + 1] == "ckpt-500"
    assert argv[argv.index("--dataset") + 1] == "competition/patchproof/data/advisory.jsonl"
    assert argv[argv.index("--num_examples") + 1] == "55"
    assert argv[argv.index("--num_samples") + 1] == "1"
    assert argv[argv.index("--concurrency") + 1] == "32"
    assert argv[argv.index("--seed") + 1] == "7"
    assert "--full" in argv
    assert "--time_budget" not in argv


def test_eval_command_draws_sweep_samples_per_advisory_task():
    argv = h200_workload.eval_command(
        {**OPTIONS, "sweep_samples": 8},
        "http://server/v1",
        Path("out"),
        32,
        parser_source=CONCURRENT_PARSER,
        advisory=h200_workload.ADVISORY_DATASET,
    )
    assert argv[argv.index("--num_samples") + 1] == "8"
    assert not any("sealed" in token for token in argv)


def test_eval_command_for_the_base_has_no_served_name_and_legacy_parser_gets_workers():
    argv = h200_workload.eval_command(
        OPTIONS, "http://server/v1", Path("out"), 32, parser_source="", advisory="advisory.jsonl"
    )
    assert "--served_name" not in argv
    assert argv[argv.index("--wave_size") + 1] == "55"
    assert argv[-2:] == ["--max_workers", "32"]


def test_replay_command_takes_a_model_name():
    assert "owner/base" in h200_workload.replay_command(OPTIONS, "http://s/v1", 50, Path("p"))
    argv = h200_workload.replay_command(OPTIONS, "http://s/v1", 50, Path("p"), "ckpt-400")
    assert argv[argv.index("--model") + 1] == "ckpt-400"


def fake_sweep(monkeypatch, scores, *, replay_status=None, passes=None):
    monkeypatch.setattr(h200_workload, "wait_for_health", Mock(return_value={"status": "complete"}))
    monkeypatch.setattr(h200_workload, "generation_counter", Mock(return_value=10))
    commands = []
    served = {}

    def run(argv, output, *, allow_short=False, allow_degraded=False):
        commands.append(argv)
        if "--total" in argv:
            Path(argv[argv.index("--output") + 1]).write_text("{}\n")
            stopped = replay_status == "stopped"
            model = argv[argv.index("--model") + 1]
            kept = (passes or {}).get(model, 30)
            summary = {
                "rows": 0 if stopped else kept + 6,
                "sources": {
                    "gsm8k": {"candidates": 40, "kept": kept, "over_quota": 1, "quota": 25},
                    "glaive_no_call": {"candidates": 10, "kept": 6, "called_on_no_call": 4},
                },
                "short": ["glaive_no_call"],
            }
            served[model] = summary
            return json.dumps(summary)
        return ""

    def metrics(folder, elapsed, tokens, dataset=None):
        name = folder.parent.name
        return {
            "exploitfix@1": scores[name],
            "pq_ready@1": 0.5,
            "completion_tokens": {"mean": 1000.0 + len(name)},
            "wall_seconds": 12.5,
        }

    real_eval_command = h200_workload.eval_command
    monkeypatch.setattr(
        h200_workload,
        "eval_command",
        lambda *args, **kwargs: real_eval_command(*args, parser_source=CONCURRENT_PARSER, **kwargs),
    )
    monkeypatch.setattr(h200_workload, "command", run)
    monkeypatch.setattr(h200_workload, "evaluation_metrics", metrics)
    return commands


def test_adapter_sweep_scores_base_then_each_adapter_and_writes_summary_and_table(tmp_path, monkeypatch):
    scores = {"base": 0.30, "ckpt-400": 0.35, "ckpt-600": 0.25}
    commands = fake_sweep(monkeypatch, scores)
    options = {"steps": ["serve", "adapter_sweep", "teardown"], "model": "owner/base", "seed": 7}
    options["adapters"] = ["ckpt-400", "ckpt-600"]
    result = h200_workload.run_workload(options, "http://server:8000/v1", tmp_path)
    sweep = result["adapter_sweep"]
    assert sweep["status"] == "complete"
    assert list(sweep["models"]) == ["base", "ckpt-400", "ckpt-600"]
    assert [argv[argv.index("--served_name") + 1] if "--served_name" in argv else None for argv in commands] == [
        None,
        "ckpt-400",
        "ckpt-600",
    ]
    assert all(argv[argv.index("--dataset") + 1].endswith("patchproof/data/advisory.jsonl") for argv in commands)
    assert not any("sealed" in token for argv in commands for token in argv)
    entry = sweep["models"]["ckpt-400"]
    assert (entry["exploitfix@1"], entry["pq_ready@1"], entry["wall_seconds"]) == (0.35, 0.5, 12.5)
    assert entry["mean_completion_tokens"] == 1008.0
    assert (
        json.loads((tmp_path / "workload.json").read_text())["adapter_sweep"]["models"]["base"]["status"] == "complete"
    )
    table = (tmp_path / "adapter_sweep" / "comparison.md").read_text()
    assert "| ckpt-400 | 0.3500 | +0.0500 | 0.5000 | 1008.0 | 12.5 |" in table
    assert "| ckpt-600 | 0.2500 | -0.0500 |" in table
    assert "| base | 0.3000 | +0.0000 |" in table


def test_replay_runs_per_model_inside_the_sweep_and_the_standalone_step_defers(tmp_path, monkeypatch):
    commands = fake_sweep(monkeypatch, {"base": 0.3, "ckpt-400": 0.3}, passes={"owner/base": 30, "ckpt-400": 20})
    options = {"steps": ["serve", "adapter_sweep", "replay", "teardown"], "model": "owner/base", "seed": 7}
    options["adapters"] = ["ckpt-400"]
    result = h200_workload.run_workload(options, "http://server:8000/v1", tmp_path)
    replays = [argv for argv in commands if "--total" in argv]
    assert [argv[argv.index("--model") + 1] for argv in replays] == ["owner/base", "ckpt-400"]
    assert [argv[argv.index("--total") + 1] for argv in replays] == [str(h200_workload.REGRESSION_TOTAL)] * 2
    assert result["replay"]["covered_by"] == "adapter_sweep"
    base, tuned = (result["adapter_sweep"]["models"][name]["regression"] for name in ("base", "ckpt-400"))
    assert base["sources"]["gsm8k"] == {"candidates": 40, "passed": 31, "pass_rate": 31 / 40}
    assert (base["candidates"], base["passed"]) == (50, 37)
    assert tuned["passed"] == 27
    assert result["adapter_sweep"]["status"] == "complete"
    table = (tmp_path / "adapter_sweep" / "comparison.md").read_text()
    assert "| regression pass | delta vs base | glaive_no_call | gsm8k |" in table
    assert "| base | 0.3000 | +0.0000 | 0.5000 | 1004.0 | 12.5 | 0.7400 | +0.0000 | 0.6000 | 0.7750 |" in table
    assert "| ckpt-400 | 0.3000 | +0.0000 | 0.5000 | 1008.0 | 12.5 | 0.5400 | -0.2000 | 0.6000 | 0.5250 |" in table


def test_regression_scores_count_kept_and_over_quota_as_passes():
    summary = {"sources": {"a": {"candidates": 10, "kept": 6, "over_quota": 2, "truncated": 2}, "b": {}}}
    scores = h200_workload.regression_scores(summary)
    assert scores["sources"]["a"] == {"candidates": 10, "passed": 8, "pass_rate": 0.8}
    assert scores["sources"]["b"]["pass_rate"] is None
    assert (scores["candidates"], scores["passed"], scores["pass_rate"]) == (10, 8, 0.8)


def test_slice_asks_for_about_150_prompts_at_replays_default_oversample():
    # build_replay.py (patchproof-env) sends DEFAULT_OVERSAMPLE = 1.5 prompts per kept row.
    assert 140 <= h200_workload.REGRESSION_TOTAL * 1.5 <= 160


def test_no_replay_step_means_no_regression_columns(tmp_path, monkeypatch):
    commands = fake_sweep(monkeypatch, {"base": 0.3})
    options = {"steps": ["serve", "adapter_sweep", "teardown"], "model": "owner/base", "seed": 7}
    result = h200_workload.run_workload(options, "http://server:8000/v1", tmp_path)
    assert not [argv for argv in commands if "--total" in argv]
    assert "regression" not in result["adapter_sweep"]["models"]["base"]
    assert "regression" not in (tmp_path / "adapter_sweep" / "comparison.md").read_text()


def test_stopped_regression_slice_makes_the_sweep_partial(tmp_path, monkeypatch):
    fake_sweep(monkeypatch, {"base": 0.3}, replay_status="stopped")
    options = {"steps": ["serve", "adapter_sweep", "replay", "teardown"], "model": "owner/base", "seed": 7}
    result = h200_workload.run_workload(options, "http://server:8000/v1", tmp_path)
    assert result["adapter_sweep"]["status"] == "partial"
    assert result["adapter_sweep"]["models"]["base"]["replay"]["status"] == "stopped"


def test_short_regression_quota_is_a_finding_not_an_incomplete_sweep(tmp_path, monkeypatch):
    fake_sweep(monkeypatch, {"base": 0.3})
    options = {"steps": ["serve", "adapter_sweep", "replay", "teardown"], "model": "owner/base", "seed": 7}
    assert (
        h200_workload.run_workload(options, "http://server:8000/v1", tmp_path)["adapter_sweep"]["status"] == "complete"
    )


def test_failed_model_is_recorded_and_stops_the_sweep(tmp_path, monkeypatch):
    fake_sweep(monkeypatch, {"base": 0.3})
    monkeypatch.setattr(h200_workload, "command", Mock(side_effect=RuntimeError("exited 3")))
    options = {"steps": ["serve", "adapter_sweep", "teardown"], "model": "owner/base", "seed": 7, "adapters": ["a"]}
    with pytest.raises(RuntimeError):
        h200_workload.run_workload(options, "http://server:8000/v1", tmp_path)
    saved = json.loads((tmp_path / "workload.json").read_text())["adapter_sweep"]
    assert saved["status"] == "failed" and list(saved["models"]) == ["base"]
    assert saved["models"]["base"]["status"] == "failed"


def test_comparison_table_tolerates_missing_scores():
    table = h200_workload.comparison_table({"base": {"exploitfix@1": None}, "a": {"exploitfix@1": 0.4}})
    assert "| a | 0.4000 | n/a | n/a | n/a | n/a |" in table


def test_sweep_dataset_is_never_the_sealed_set():
    assert "sealed" not in h200_workload.ADVISORY_DATASET
    assert h200_workload.ADVISORY_DATASET.endswith("/data/advisory.jsonl")


def test_preparation_refuses_a_sweep_without_the_advisory_split_before_gpu(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(h200_workload, "command", Mock())
    with pytest.raises(FileNotFoundError, match="Sweep dataset is missing"):
        h200_workload.prepare_workload({"steps": ["adapter_sweep"], "model": "m"}, tmp_path / "out")
    dataset = tmp_path / h200_workload.ADVISORY_DATASET
    dataset.parent.mkdir(parents=True)
    dataset.write_text("{}\n")
    assert h200_workload.prepare_workload({"steps": ["adapter_sweep"], "model": "m"}, tmp_path / "out") == {
        "sandbox": "complete"
    }


def test_sweep_datasets_offer_only_the_declared_sets():
    assert set(h200_workload.SWEEP_DATASETS) == {
        "advisory",
        "train-pq",
        "diag-sqli",
        "confirm-sqli",
        "harvest-protected",
    }
    assert h200_workload.sweep_dataset("diag-sqli") == ("competition/patchproof/data/diag-sqli.jsonl", 48)
    assert h200_workload.sweep_dataset("confirm-sqli") == ("competition/patchproof/data/confirm-sqli.jsonl", 48)
    assert h200_workload.sweep_dataset("harvest-protected") == (
        "competition/patchproof/data/harvest-protected.jsonl",
        130,
    )
    assert h200_workload.sweep_dataset("train-pq") == ("competition/patchproof/data/train-pq.jsonl", 30)
    assert h200_workload.sweep_dataset("advisory") == (h200_workload.ADVISORY_DATASET, 55)
    for name in ("sealed", "headroom", "../data/sealed", "competition/patchproof/data/sealed.jsonl", ""):
        with pytest.raises(ValueError, match="Sweep dataset must be one of"):
            h200_workload.sweep_dataset(name)
    assert not any(
        token in path for path, _ in h200_workload.SWEEP_DATASETS.values() for token in ("sealed", "headroom")
    )


def test_sweep_refuses_sealed_before_any_command_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = Mock()
    monkeypatch.setattr(h200_workload, "command", run)
    options = {"steps": ["adapter_sweep"], "model": "m", "sweep_dataset": "sealed"}
    with pytest.raises(ValueError, match="Sweep dataset must be one of"):
        h200_workload.prepare_workload(options, tmp_path / "out")
    with pytest.raises(ValueError, match="Sweep dataset must be one of"):
        h200_workload.run_adapter_sweep(options, "http://s/v1", tmp_path, {}, Mock())
    run.assert_not_called()


def test_num_examples_follows_the_row_count_of_the_dataset(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n{"a": 3}\n', encoding="utf-8")
    assert h200_workload.dataset_rows(str(path), 99) == 3
    assert h200_workload.dataset_rows(str(tmp_path / "missing.jsonl"), 99) == 99
    argv = h200_workload.eval_command(
        OPTIONS, "http://s/v1", Path("o"), 32, parser_source=CONCURRENT_PARSER, advisory=str(path), examples=3
    )
    assert argv[argv.index("--num_examples") + 1] == "3"
    legacy = h200_workload.eval_command(
        OPTIONS, "http://s/v1", Path("o"), 32, parser_source="", advisory=str(path), examples=3
    )
    assert legacy[legacy.index("--wave_size") + 1] == "3"


def test_train_pq_sweep_scores_that_file_with_its_row_count_and_names_it_in_the_table(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dataset = tmp_path / h200_workload.TRAIN_PQ_DATASET
    dataset.parent.mkdir(parents=True)
    dataset.write_text('{"task_id": "t"}\n' * 30, encoding="utf-8")
    commands = fake_sweep(monkeypatch, {"base": 0.0, "ckpt-500": 0.0})
    options = {
        "steps": ["serve", "adapter_sweep", "teardown"],
        "model": "owner/base",
        "seed": 7,
        "adapters": ["ckpt-500"],
        "sweep_dataset": "train-pq",
    }
    result = h200_workload.run_workload(options, "http://server:8000/v1", tmp_path / "out")
    assert all(argv[argv.index("--dataset") + 1] == h200_workload.TRAIN_PQ_DATASET for argv in commands)
    assert all(argv[argv.index("--num_examples") + 1] == "30" for argv in commands)
    assert (result["adapter_sweep"]["dataset_name"], result["adapter_sweep"]["tasks"]) == ("train-pq", 30)
    table = (tmp_path / "out" / "adapter_sweep" / "comparison.md").read_text()
    assert table.startswith("Sweep dataset: train-pq (30 tasks, competition/patchproof/data/train-pq.jsonl)")


def test_preparation_checks_the_chosen_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(h200_workload, "command", Mock())
    options = {"steps": ["adapter_sweep"], "model": "m", "sweep_dataset": "train-pq"}
    advisory = tmp_path / h200_workload.ADVISORY_DATASET
    advisory.parent.mkdir(parents=True)
    advisory.write_text("{}\n")
    with pytest.raises(FileNotFoundError, match="train-pq.jsonl"):
        h200_workload.prepare_workload(options, tmp_path / "out")


def test_bench_scores_every_model_and_writes_the_comparison_table(tmp_path, monkeypatch):
    monkeypatch.setattr(h200_workload, "wait_for_health", Mock(return_value={"status": "complete"}))
    monkeypatch.setattr(
        h200_workload, "BenchResponseRecorder", Mock(side_effect=AssertionError("Unexpected response recorder"))
    )
    values = {"base": 0.5, "ckpt-400": 0.625}
    commands = []

    def run(argv, output, *, allow_short=False, allow_degraded=False):
        commands.append(argv)
        target = Path(argv[argv.index("--output_path") + 1]) / "served-model"
        target.mkdir(parents=True)
        task = argv[argv.index("--tasks") + 1]
        score = values[target.parent.parent.name]
        row = {"alias": task, "acc,none": score, "acc_stderr,none": 0.02, "note": "n/a"}
        (target / "results_2026-12-09T00-00-00.json").write_text(json.dumps({"results": {task: row}}))
        return ""

    monkeypatch.setattr(h200_workload, "command", run)
    options = {"steps": ["serve", "bench", "teardown"], "model": "owner/base", "seed": 7, "adapters": ["ckpt-400"]}
    result = h200_workload.run_workload(options, "http://server:8000/v1", tmp_path)
    bench = result["bench"]
    assert bench["status"] == "complete"
    assert [argv[argv.index("--tasks") + 1] for argv in commands] == ["ifeval", "gsm8k_cot_llama", "mmlu_pro"] * 2
    assert [
        dict(item.split("=", 1) for item in argv[argv.index("--model_args") + 1].split(","))["model"]
        for argv in commands
    ] == ["owner/base"] * 3 + ["ckpt-400"] * 3
    assert bench["models"]["ckpt-400"]["benchmarks"]["gsm8k"]["scores"] == {"acc,none": 0.625}
    assert bench["models"]["ckpt-400"]["benchmarks"]["gsm8k"]["stderr"] == {"acc_stderr,none": 0.02}
    saved = json.loads((tmp_path / "workload.json").read_text())["bench"]
    assert saved["models"]["base"]["status"] == "complete"
    table = (tmp_path / "bench" / "comparison.md").read_text()
    assert "| benchmark | metric | base | ckpt-400 | ckpt-400 - base |" in table
    for name in ("ifeval", "gsm8k", "mmlu_pro"):
        assert f"| {name} | acc,none | 0.5000 | 0.6250 | +0.1250 |" in table


def test_bench_run_that_leaves_no_results_fails_the_step(tmp_path, monkeypatch):
    monkeypatch.setattr(h200_workload, "wait_for_health", Mock(return_value={"status": "complete"}))
    monkeypatch.setattr(h200_workload, "command", Mock(return_value=""))
    options = {"steps": ["serve", "bench", "teardown"], "model": "owner/base", "seed": 7}
    with pytest.raises(FileNotFoundError):
        h200_workload.run_workload(options, "http://server:8000/v1", tmp_path)
    saved = json.loads((tmp_path / "workload.json").read_text())["bench"]
    assert saved["status"] == "failed" and saved["models"]["base"]["status"] == "failed"
    assert not (tmp_path / "bench" / "comparison.md").exists()


def test_bench_command_defaults_remain_byte_identical():
    assert h200_workload.bench_command(
        {"seed": 20270401}, "http://server:8000/v1/", Path("out"), "owner/base", h200_workload.BENCHMARKS[0]
    ) == [
        sys.executable,
        "-m",
        "lm_eval",
        "run",
        "--model",
        "local-chat-completions",
        "--model_args",
        "model=owner/base,base_url=http://server:8000/v1/chat/completions,num_concurrent=32,max_retries=3,"
        "tokenizer_backend=None,tokenized_requests=False,timeout=900,seed=20270401",
        "--tasks",
        "ifeval",
        "--apply_chat_template",
        "--limit",
        "200",
        "--seed",
        "20270401",
        "--gen_kwargs",
        "max_gen_toks=8192",
        "temperature=0",
        "--output_path",
        str(Path("out") / "ifeval"),
        "--log_samples",
    ]


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_bench_diagnostic_command_preserves_request_controls(temperature):
    options = {
        "seed": 20270102,
        "bench_max_gen_toks": 16384,
        "bench_temperature": temperature,
        "bench_top_p": 1.0,
        "bench_thinking_token_budget": 8192,
    }
    argv = h200_workload.bench_command(
        options, "http://server/v1", Path("out"), "owner/base", h200_workload.BENCHMARKS[0]
    )
    assert argv[argv.index("--gen_kwargs") + 1 : argv.index("--output_path")] == [
        "max_gen_toks=16384",
        f"temperature={temperature}",
        "top_p=1.0",
        "thinking_token_budget=8192",
    ]
    assert "seed=20270102" in argv[argv.index("--model_args") + 1]


def test_bench_metadata_records_wire_diagnostic_controls(tmp_path):
    response = bench_response("First prompt", "OK", "stop")
    response["request"].update(temperature=1.0, top_p=1.0, thinking_token_budget=8192)
    write_bench_metadata_inputs(tmp_path, [bench_sample(0, "First prompt", "OK")], [response])
    h200_workload.bench_generation_metadata(
        tmp_path, {"temperature": 1.0, "top_p": 1.0, "thinking_token_budget": 8192}
    )
    row = json.loads((tmp_path / "generation-metadata.json").read_text())[0]
    assert (row["temperature"], row["top_p"], row["thinking_token_budget"]) == (1.0, 1.0, 8192)


@pytest.mark.parametrize("field", ["temperature", "top_p", "thinking_token_budget", "seed", "max_tokens"])
@pytest.mark.parametrize("defect", ["missing", "changed"])
def test_bench_metadata_refuses_missing_or_changed_diagnostic_control(tmp_path, field, defect):
    expected = {"temperature": 1.0, "top_p": 1.0, "thinking_token_budget": 8192, "seed": 20270401, "max_tokens": 16384}
    response = bench_response("First prompt", "OK", "stop")
    response["request"].update(expected)
    if defect == "missing":
        response["request"].pop(field)
    else:
        response["request"][field] = 0
    write_bench_metadata_inputs(tmp_path, [bench_sample(0, "First prompt", "OK")], [response])
    with pytest.raises(ValueError, match="diagnostic generation settings"):
        h200_workload.bench_generation_metadata(tmp_path, expected)
    assert not (tmp_path / "generation-metadata.json").exists()


def test_bench_metadata_default_output_omits_opt_in_generation_fields(tmp_path):
    response = bench_response("First prompt", "OK", "stop")
    response["request"]["temperature"] = 0
    write_bench_metadata_inputs(tmp_path, [bench_sample(0, "First prompt", "OK")], [response])
    h200_workload.bench_generation_metadata(tmp_path)
    row = json.loads((tmp_path / "generation-metadata.json").read_text())[0]
    assert not {"temperature", "top_p", "thinking_token_budget"} & row.keys()


def test_bench_selection_and_generation_tokens_preserve_requested_order():
    options = {"seed": 20270401, "bench_tasks": ["mmlu_pro", "ifeval"], "bench_max_gen_toks": 16384}
    benchmarks = h200_workload.selected_benchmarks(options)
    assert [benchmark[0] for benchmark in benchmarks] == ["mmlu_pro", "ifeval"]
    assert h200_workload.selected_benchmarks({}) == h200_workload.BENCHMARKS
    argv = h200_workload.bench_command(options, "http://server/v1", Path("out"), "base", benchmarks[1])
    assert argv[argv.index("--gen_kwargs") + 1 : argv.index("--gen_kwargs") + 3] == [
        "max_gen_toks=16384",
        "temperature=0",
    ]
    assert argv[argv.index("--limit") + 1] == "200"
    assert argv[argv.index("--seed") + 1] == "20270401"


@pytest.fixture
def bench_endpoint(monkeypatch):
    state = SimpleNamespace(requests=[], responses={}, status=200)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state.requests.append((self.path, body, self.headers.get("Authorization")))
            prompt = json.loads(body)["messages"][-1]["content"]
            response = state.responses[prompt]
            self.send_response(state.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    state.base_url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setattr(h200_workload.urllib.request, "urlopen", urlopen)
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_bench_recorder_forwards_exact_http_bytes_and_records_raw_metadata(tmp_path, bench_endpoint, temperature):
    payload = {
        "model": "owner/base",
        "messages": [{"role": "user", "content": "First prompt"}],
        "max_tokens": 16384,
        "seed": 20270401,
        "temperature": temperature,
        "top_p": 1.0,
        "thinking_token_budget": 8192,
        "stop": [],
    }
    raw_request = json.dumps(payload, indent=2).encode()
    raw_response = b'{ "id": "cmpl-test", "choices": [{"index":0,"message":{"content":null},"finish_reason":"length"}], "usage":{"completion_tokens":16384} }'
    bench_endpoint.responses["First prompt"] = raw_response
    with h200_workload.BenchResponseRecorder(bench_endpoint.base_url, tmp_path) as recorder:
        request = Request(
            recorder.base_url + "/chat/completions",
            data=raw_request,
            headers={"Content-Type": "application/json", "Authorization": "Bearer test-token-not-for-artifacts"},
        )
        with urlopen(request, timeout=5) as response:
            assert response.status == 200
            assert response.read() == raw_response
    assert bench_endpoint.requests == [("/v1/chat/completions", raw_request, "Bearer test-token-not-for-artifacts")]
    artifact = tmp_path / "raw-responses.jsonl"
    assert [json.loads(line) for line in artifact.read_text().splitlines()] == [
        {"request": payload, "response": json.loads(raw_response)}
    ]
    assert "test-token-not-for-artifacts" not in artifact.read_text()


def test_bench_recorder_forwards_upstream_http_failure_without_success_metadata(tmp_path, bench_endpoint):
    bench_endpoint.status = 503
    bench_endpoint.responses["First prompt"] = b'{"error":"busy"}'
    payload = {"messages": [{"role": "user", "content": "First prompt"}]}
    with h200_workload.BenchResponseRecorder(bench_endpoint.base_url, tmp_path) as recorder:
        request = Request(recorder.base_url + "/chat/completions", data=json.dumps(payload).encode())
        with pytest.raises(urllib.error.HTTPError) as failure:
            urlopen(request, timeout=5)
        assert failure.value.code == 503
        assert failure.value.read() == b'{"error":"busy"}'
    assert (tmp_path / "raw-responses.jsonl").read_text() == ""


def test_bench_recorder_allows_a_transient_connection_retry(tmp_path, bench_endpoint, monkeypatch):
    bench_endpoint.responses["First prompt"] = b'{"choices":[]}'
    calls = 0

    def upstream(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("connection reset")
        return urlopen(*args, **kwargs)

    monkeypatch.setattr(h200_workload.urllib.request, "urlopen", upstream)
    payload = {"messages": [{"role": "user", "content": "First prompt"}]}
    with h200_workload.BenchResponseRecorder(bench_endpoint.base_url, tmp_path) as recorder:
        request = Request(recorder.base_url + "/chat/completions", data=json.dumps(payload).encode())
        with pytest.raises(urllib.error.HTTPError) as failure:
            urlopen(request, timeout=5)
        assert failure.value.code == 502
        with urlopen(request, timeout=5) as response:
            assert response.read() == b'{"choices":[]}'
    assert len((tmp_path / "raw-responses.jsonl").read_text().splitlines()) == 1


def test_bench_recorder_waits_for_timed_out_request_before_validating_retry(tmp_path, bench_endpoint, monkeypatch):
    record = bench_response("First prompt", "OK", "stop")
    bench_endpoint.responses["First prompt"] = json.dumps(record["response"]).encode()
    pending = threading.Event()
    release = threading.Event()
    ready = threading.Event()
    leave = threading.Event()
    closing = threading.Event()
    closed = threading.Event()
    handlers_done = threading.Event()
    recorder = h200_workload.BenchResponseRecorder(bench_endpoint.base_url, tmp_path)
    errors = []
    calls = 0
    finished = 0

    def upstream(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            pending.set()
            assert release.wait(5)
        return urlopen(*args, **kwargs)

    def manage():
        try:
            with recorder:
                ready.set()
                assert leave.wait(5)
        except BaseException as error:
            errors.append(error)
        finally:
            closed.set()

    monkeypatch.setattr(h200_workload.urllib.request, "urlopen", upstream)
    owner = threading.Thread(target=manage)
    owner.start()
    try:
        assert ready.wait(5)
        server_close = recorder.server.server_close
        process_request = recorder.server.process_request_thread

        def close():
            closing.set()
            server_close()

        def process(*args):
            nonlocal finished
            try:
                process_request(*args)
            finally:
                with recorder.lock:
                    finished += 1
                    if finished == 2:
                        handlers_done.set()

        monkeypatch.setattr(recorder.server, "server_close", close)
        monkeypatch.setattr(recorder.server, "process_request_thread", process)
        request = Request(recorder.base_url + "/chat/completions", data=json.dumps(record["request"]).encode())
        with pytest.raises(TimeoutError):
            urlopen(request, timeout=0.1)
        assert pending.wait(5)
        with urlopen(request, timeout=5) as response:
            assert response.read() == bench_endpoint.responses["First prompt"]
        target = tmp_path / "served-model"
        target.mkdir()
        (target / "samples_ifeval_test.jsonl").write_text(json.dumps(bench_sample(0, "First prompt", "OK")) + "\n")
        leave.set()
        assert closing.wait(5)
        assert not closed.wait(0.1)
        release.set()
        assert closed.wait(5)
        assert not errors
        assert len((tmp_path / "raw-responses.jsonl").read_text().splitlines()) == 2
        with pytest.raises(ValueError, match="duplicate prompt identities"):
            h200_workload.bench_generation_metadata(tmp_path)
    finally:
        leave.set()
        release.set()
        owner.join(5)
        assert handlers_done.wait(5)


def bench_sample(doc_id, prompt, answer):
    return {
        "doc_id": doc_id,
        "doc_hash": f"doc-{doc_id}",
        "prompt_hash": f"prompt-{doc_id}",
        "arguments": {
            "gen_args_0": {
                "arg_0": [json.dumps([{"role": "user", "content": prompt}])],
                "arg_1": {"max_gen_toks": 16384, "temperature": 0},
            }
        },
        "resps": [[answer]],
    }


def bench_response(prompt, content, finish_reason):
    return {
        "request": {
            "model": "owner/base",
            "messages": [{"content": prompt, "role": "user"}],
            "max_tokens": 16384,
            "seed": 20270401,
        },
        "response": {
            "choices": [{"index": 0, "message": {"content": content}, "finish_reason": finish_reason}],
            "usage": {"completion_tokens": 16384 if finish_reason == "length" else 20},
        },
    }


def write_bench_metadata_inputs(folder, samples, responses):
    target = folder / "served-model"
    target.mkdir(parents=True)
    (target / "samples_ifeval_test.jsonl").write_text("".join(json.dumps(sample) + "\n" for sample in samples))
    (folder / "raw-responses.jsonl").write_text("".join(json.dumps(response) + "\n" for response in responses))


def test_bench_metadata_aligns_out_of_order_responses_and_preserves_sample_identity(tmp_path):
    samples = [
        bench_sample(0, "First prompt", ""),
        bench_sample(1, "Second prompt", "  \n"),
        bench_sample(2, "Third prompt", "OK"),
    ]
    responses = [
        bench_response("Third prompt", "OK", "stop"),
        bench_response("First prompt", None, "length"),
        bench_response("Second prompt", "  \n", "stop"),
    ]
    write_bench_metadata_inputs(tmp_path, samples, responses)
    summary = h200_workload.bench_generation_metadata(tmp_path)
    assert summary == {
        "prompts": 3,
        "empty_answers": 2,
        "length_cutoffs": 1,
        "raw_responses": "raw-responses.jsonl",
        "samples": "generation-metadata.json",
    }
    rows = json.loads((tmp_path / summary["samples"]).read_text())
    assert [row["doc_id"] for row in rows] == [0, 1, 2]
    assert [row["doc_hash"] for row in rows] == ["doc-0", "doc-1", "doc-2"]
    assert [row["prompt_hash"] for row in rows] == ["prompt-0", "prompt-1", "prompt-2"]
    assert [row["response_line"] for row in rows] == [2, 3, 1]
    assert [row["finish_reason"] for row in rows] == ["length", "stop", "stop"]
    assert [row["length_cutoff"] for row in rows] == [True, False, False]
    assert [row["empty_answer"] for row in rows] == [True, True, False]
    assert all(row["sample_file"] == "served-model/samples_ifeval_test.jsonl" for row in rows)
    assert all(row["model"] == "owner/base" and row["max_tokens"] == 16384 and row["seed"] == 20270401 for row in rows)


@pytest.mark.parametrize(
    "defect",
    [
        "missing",
        "unmatched",
        "duplicate_response",
        "duplicate_sample",
        "wrong_answer",
        "missing_reason",
        "extra_choice",
    ],
)
def test_bench_metadata_refuses_missing_unmatched_or_ambiguous_evidence(tmp_path, defect):
    samples = [bench_sample(0, "First prompt", "OK")]
    responses = [bench_response("First prompt", "OK", "stop")]
    if defect == "missing":
        responses.clear()
    elif defect == "unmatched":
        responses[0]["request"]["messages"][0]["content"] = "Different prompt"
    elif defect == "duplicate_response":
        responses *= 2
    elif defect == "duplicate_sample":
        samples *= 2
    elif defect == "wrong_answer":
        samples[0]["resps"] = [["Different answer"]]
    elif defect == "missing_reason":
        responses[0]["response"]["choices"][0]["finish_reason"] = None
    elif defect == "extra_choice":
        responses[0]["response"]["choices"] *= 2
    write_bench_metadata_inputs(tmp_path, samples, responses)
    with pytest.raises(ValueError):
        h200_workload.bench_generation_metadata(tmp_path)
    assert not (tmp_path / "generation-metadata.json").exists()


@pytest.mark.parametrize("temperature", [None, 0.0, 1.0])
def test_ifeval_only_recording_runs_selected_commands_and_persists_metadata(tmp_path, monkeypatch, temperature):
    monkeypatch.setattr(h200_workload, "wait_for_health", Mock(return_value={"status": "complete"}))
    requests = []

    def run(argv, output):
        requests.append(argv)
        target = Path(argv[argv.index("--output_path") + 1]) / "served-model"
        target.mkdir(parents=True)
        (target / "results_test.json").write_text(
            json.dumps({"results": {"ifeval": {"prompt_level_strict_acc,none": 0.5}}})
        )
        write_sample = bench_sample(0, "First prompt", "")
        (target / "samples_ifeval_test.jsonl").write_text(json.dumps(write_sample) + "\n")
        response = bench_response("First prompt", None, "length")
        settings = dict(
            item.split("=", 1) for item in argv[argv.index("--gen_kwargs") + 1 : argv.index("--output_path")]
        )
        for name in ("temperature", "top_p", "thinking_token_budget"):
            if name in settings:
                response["request"][name] = json.loads(settings[name])
        (target.parent / "raw-responses.jsonl").write_text(json.dumps(response) + "\n")

    recorder = MagicMock()
    recorder.__enter__.return_value.base_url = "http://127.0.0.1:12345/v1"
    record = Mock(return_value=recorder)
    monkeypatch.setattr(h200_workload, "BenchResponseRecorder", record)
    monkeypatch.setattr(h200_workload, "command", run)
    options = {
        "steps": ["bench"],
        "model": "owner/base",
        "seed": 20270401,
        "bench_tasks": ["ifeval"],
        "bench_max_gen_toks": 16384,
        "bench_record_metadata": True,
    }
    if temperature is not None:
        options.update(bench_temperature=temperature, bench_top_p=1.0, bench_thinking_token_budget=8192)
    bench = h200_workload.run_workload(options, "http://server/v1", tmp_path)["bench"]
    assert list(bench["benchmarks"]) == ["ifeval"]
    assert bench["max_gen_toks"] == 16384
    assert len(requests) == 1
    assert "base_url=http://127.0.0.1:12345/v1/chat/completions" in requests[0][requests[0].index("--model_args") + 1]
    assert bench["models"]["base"]["benchmarks"]["ifeval"]["generation_metadata"]["length_cutoffs"] == 1
    record.assert_called_once_with("http://server/v1", tmp_path / "bench" / "base" / "ifeval")
    table = (tmp_path / "bench" / "comparison.md").read_text()
    assert "max 16384 generated tokens" in table
    if temperature is not None:
        assert bench["generation_kwargs"] == {"temperature": temperature, "top_p": 1.0, "thinking_token_budget": 8192}
        assert f"temperature {temperature}, top_p 1.0, thinking_token_budget 8192" in table
    else:
        assert "generation_kwargs" not in bench
        assert "temperature 0" in table
    assert "gsm8k" not in table and "mmlu_pro" not in table


def test_strength_plan_runs_arm_a_first_and_b_c_only_for_base_and_sft600():
    cells = h200_workload.strength_plan()
    assert len(cells) == 52
    assert [cell[0] for cell in cells[:11]] == ["A"] * 11
    assert {cell[2] for cell in cells if cell[0] in ("B", "C")} == {"base", "sft600"}
    assert sorted({cell[1] for cell in cells if cell[0] == "D"}) == [20270401, 20270402, 20270403]
    assert sum(cell[0] == "D" for cell in cells) == 33
    counts = {model: sum(cell[2] == model for cell in cells) for model in h200_workload.STRENGTH_SCORED}
    assert counts["base"] == counts["sft600"] == 8 and counts["s085"] == counts["ck300"] == 4


def test_bench_command_forwards_declared_halo_default_controls_and_timeout():
    generation = h200_workload.STRENGTH_ARMS["D"][0]
    options = h200_workload.strength_cell_options({"seed": 1}, 20270402, generation, 16384)
    argv = h200_workload.bench_command(options, "http://x/v1", Path("/o"), "s085", h200_workload.STRENGTH_IFEVAL)
    text = " ".join(argv)
    assert (
        "max_gen_toks=16384 temperature=0.7 top_p=0.95 top_k=-1 min_p=0.0 repetition_penalty=1.0 --output_path" in text
    )
    assert "timeout=1800,seed=20270402" in text and "--seed 20270402" in text and "--limit 200" in text


def fake_cell_command(tmp_path, request_extra):
    def command(argv, output, **_):
        folder = output.parent / "ifeval"
        request = {"messages": [{"role": "user", "content": "x"}], "temperature": 0, **request_extra}
        with (folder / "raw-responses.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"request": request, "response": {}}) + "\n")
        return ""

    return command


@pytest.mark.parametrize("extra", [{"top_p": 1.0}, {"thinking_token_budget": 8192}, {"top_k": -1}])
def test_strength_cell_refuses_an_undeclared_wire_setting(tmp_path, monkeypatch, extra):
    monkeypatch.setattr(h200_workload, "command", fake_cell_command(tmp_path, extra))
    with pytest.raises(ValueError, match="does not declare"):
        h200_workload.strength_ifeval_cell(
            {"seed": 1},
            "http://x/v1",
            tmp_path,
            "base",
            h200_workload.STRENGTH_IFEVAL,
            20270401,
            {"temperature": 0},
            16384,
        )


def test_strength_cell_checks_declared_values_and_returns_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(h200_workload, "command", fake_cell_command(tmp_path, {}))
    monkeypatch.setattr(h200_workload, "bench_scores", Mock(return_value={"scores": {"a": 1.0}}))
    metadata = Mock(return_value={"prompts": 1})
    monkeypatch.setattr(h200_workload, "bench_generation_metadata", metadata)
    result = h200_workload.strength_ifeval_cell(
        {"seed": 1},
        "http://x/v1",
        tmp_path,
        "base",
        h200_workload.STRENGTH_IFEVAL,
        20270401,
        {"temperature": 0},
        16384,
    )
    assert result == {"scores": {"a": 1.0}, "generation_metadata": {"prompts": 1}}
    metadata.assert_called_once_with(tmp_path / "ifeval", {"temperature": 0, "seed": 20270401, "max_tokens": 16384})


def strength_fixture(tmp_path, monkeypatch, prefixes, copy=b"same"):
    root = tmp_path / "adapters"
    for name in ("sft600", "s100", "s001"):
        (root / name).mkdir(parents=True)
        (root / name / "adapter_model.safetensors").write_bytes(copy if name == "s100" else b"same")
        (root / name / "adapter_config.json").write_text("{}")
        (root / name / "training_provenance.json").write_text("{}")
    # A real checkpoint folder also holds files the strength copies leave out, and may hold a subfolder.
    (root / "sft600" / "README.md").write_text("card")
    (root / "sft600" / "scheduler.pt").write_bytes(b"state")
    (root / "sft600" / "nested").mkdir()
    output = tmp_path / "out"

    def write_rehearsal(folder, name):
        rows = [
            {
                "request": {"messages": [{"role": "user", "content": str(index)}]},
                "response": {"choices": [{"token_ids": prefixes(name, index) + [9] * 70}]},
            }
            for index in range(20)
        ]
        (folder / "ifeval").mkdir(parents=True)
        (folder / "ifeval" / "raw-responses.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    write_rehearsal(output / "merged-phase" / "strength_merged" / "merged", "merged")

    def rehearsal(options, base_url, folder, served):
        write_rehearsal(folder, served)
        return {"served": served}

    monkeypatch.setattr(h200_workload, "strength_rehearsal_cell", rehearsal)
    dev = Mock(side_effect=lambda options, url, folder, served: {"exploitfix@1": 0.5, "served": served})
    monkeypatch.setattr(h200_workload, "strength_dev_cell", dev)

    def ifeval(options, url, folder, served, benchmark, seed, generation, tokens):
        if folder.name == "ck300" and seed == 20270402:
            raise RuntimeError("lm_eval exited 1")
        return {"served": served}

    monkeypatch.setattr(h200_workload, "strength_ifeval_cell", ifeval)
    saves = []
    detail = {}
    options = {"model": "unsloth/gpt-oss-20b-BF16", "adapter_root": str(root)}
    h200_workload.run_strength(options, "http://x/v1", output / "strength", detail, lambda: saves.append(1))
    return detail, dev


def test_strength_runs_every_cell_after_a_passing_rehearsal_and_records_failures(tmp_path, monkeypatch):
    detail, dev = strength_fixture(tmp_path, monkeypatch, lambda name, index: [index, 1, 2])
    assert detail["rehearsal"]["passed"] is True
    assert [pair["identical_prefixes"] for pair in detail["rehearsal"]["pairs"]] == [20, 20]
    assert detail["rehearsal"]["identical_copy"]["identical"] is True
    assert sorted(detail["adapters"]) == ["s001", "s100", "sft600"]
    assert sorted(detail["adapters"]["sft600"]) == [
        "README.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "scheduler.pt",
        "training_provenance.json",
    ]
    assert len(detail["cells"]) == 11 + 52
    assert detail["cells"]["dev/base"]["served"] is None and detail["cells"]["dev/s085"]["served"] == "s085"
    assert detail["cells"]["ifeval/A-20270401/base"]["served"] == "unsloth/gpt-oss-20b-BF16"
    failed = detail["cells"]["ifeval/D-20270402/ck300"]
    assert failed["status"] == "failed" and "lm_eval exited 1" in failed["error"]
    assert detail["cells"]["ifeval/D-20270403/ck300"]["status"] == "complete"
    assert detail["status"] == "partial"


@pytest.mark.parametrize(
    "prefixes, copy",
    [
        (lambda name, index: [index, 1, 2] if name != "sft600" or index < 17 else [index, 0], b"same"),
        (lambda name, index: [index, 1, 2] if name != "s001" or index < 17 else [index, 0], b"same"),
        (lambda name, index: [index, 1, 2], b"changed"),
    ],
)
def test_strength_failed_rehearsal_scores_no_cell(tmp_path, monkeypatch, prefixes, copy):
    detail, dev = strength_fixture(tmp_path, monkeypatch, prefixes, copy)
    assert detail["rehearsal"]["passed"] is False
    assert detail["status"] == "stopped" and "cells" not in detail
    dev.assert_not_called()


def test_strength_prefixes_need_token_ids_and_twenty_prompts(tmp_path):
    folder = tmp_path / "ifeval"
    folder.mkdir()
    row = {"request": {"messages": [{"role": "user", "content": "x"}]}, "response": {"choices": [{}]}}
    (folder / "raw-responses.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="token_ids"):
        h200_workload.strength_prefixes(folder)
    row["response"]["choices"][0]["token_ids"] = [1]
    (folder / "raw-responses.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="one response per prompt"):
        h200_workload.strength_prefixes(folder)
