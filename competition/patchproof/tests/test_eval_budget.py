"""Judged-subset mode, the hard time budget, the endpoint rule and the offline path of the eval wrapper."""

import json
import os
import socket
from pathlib import Path

import huggingface_hub
import pytest
from huggingface_hub import constants

from competition.patchproof import eval_patchproof as ev
from competition.patchproof.serving import build_serve_plan, resolve_endpoint

pytestmark = pytest.mark.cpu

FAMILIES = ["insecure_deserialization", "path_traversal", "ssrf", "crypto_ecb", "pq_dsa_ecdsa"]


def _rows(per_family: int = 9) -> list[dict]:
    return [
        {
            "task_id": f"patchproof-{family}-{index:03d}",
            "family": family,
            "metric": "pq" if family.startswith("pq_") else "exploitfix",
            "prompt": "p",
            "task": json.dumps(
                {
                    "task_id": f"patchproof-{family}-{index:03d}",
                    "family": family,
                    "vulnerability_class": family,
                    "metric": "pq" if family.startswith("pq_") else "exploitfix",
                    "split": "sealed",
                    "vulnerable_source": "def service(value):\n    return value\n",
                    "interface_spec": {"service": "service(value) -> value"},
                    "visible_tests": ["assert service(1) == 1"],
                    "allowed_imports": [],
                }
            ),
        }
        for family in FAMILIES
        for index in range(per_family)
    ]


# --- judged defaults and stratification --------------------------------------------------------------------------


def test_judged_mode_is_the_default_and_picks_fresh_items_from_the_seed():
    args = ev.parse_args(["--model", "m", "--base_url", "http://h:1/v1"])
    assert args.judged and args.num_samples == 1
    assert args.subset_per_family == 35 and args.time_budget == ev.JUDGED_TIME_BUDGET_S
    assert args.seed == ev.JUDGED_DEFAULT_SEED != ev._DEFAULT_SEED
    assert ev.effective_fresh_seed(args) == args.seed


def test_full_mode_keeps_the_old_defaults():
    args = ev.parse_args(["--model", "m", "--base_url", "http://h:1/v1", "--full"])
    assert not args.judged and args.num_samples == 3 and args.num_examples == 152
    assert args.time_budget is None and args.seed == ev._DEFAULT_SEED
    assert ev.effective_fresh_seed(args) is None


def test_fresh_items_refuse_the_published_seed():
    with pytest.raises(SystemExit):
        ev.parse_args(["--model", "m", "--base_url", "http://h:1/v1", "--seed", str(ev._DEFAULT_SEED)])
    # --no_fresh scores the published set, so the published seed is fine there.
    ev.parse_args(["--model", "m", "--base_url", "http://h:1/v1", "--seed", str(ev._DEFAULT_SEED), "--no_fresh"])


@pytest.mark.parametrize("flag", ["--subset_per_family", "--wave_size"])
def test_nonpositive_sizes_are_refused(flag):
    with pytest.raises(SystemExit):
        ev.parse_args(["--model", "m", "--base_url", "http://h:1/v1", flag, "0"])


def test_select_stratified_is_family_balanced_and_deterministic():
    rows = _rows()
    picked = ev.select_stratified(rows, 6, seed=11)
    assert len(picked) == 30
    assert {family: sum(r["family"] == family for r in picked) for family in FAMILIES} == dict.fromkeys(FAMILIES, 6)
    assert picked == ev.select_stratified(list(reversed(rows)), 6, seed=11)
    assert [r["task_id"] for r in picked] != [r["task_id"] for r in ev.select_stratified(rows, 6, seed=12)]
    # Round-robin order: every prefix of one family-width is one item of each family.
    assert {r["family"] for r in picked[:5]} == set(FAMILIES)
    assert len(ev.select_stratified(rows, 6, seed=11, limit=7)) == 7


def test_select_stratified_takes_all_of_a_short_family():
    rows = [r for r in _rows(9) if r["family"] != "pq_dsa_ecdsa"] + _rows(3)[-3:]
    picked = ev.select_stratified(rows, 6, seed=1)
    assert sum(r["family"] == "pq_dsa_ecdsa" for r in picked) == 3
    assert len(picked) == 4 * 6 + 3


# --- the time budget ---------------------------------------------------------------------------------------------


class _Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _waves(count: int) -> list[list[dict]]:
    return [[{"task_id": f"t{index}"}] for index in range(count)]


def _runner(clock: _Clock, durations: list[float], statuses: list[str] | None = None):
    calls = []

    def run_wave(index, wave, timeout_s):
        calls.append((index, timeout_s))
        clock.now += min(durations[index], timeout_s) if timeout_s is not None else durations[index]
        return (statuses or ["ok"] * len(durations))[index]

    run_wave.calls = calls
    return run_wave


def test_all_waves_run_when_they_fit():
    clock = _Clock()
    run = _runner(clock, [100, 100, 100])
    records = ev.run_budgeted_waves(_waves(3), run, budget_s=1000, started=0.0, clock=clock)
    assert [r["status"] for r in records] == ["ok", "ok", "ok"]


def test_no_wave_starts_when_the_budget_nears_its_end():
    clock = _Clock()
    run = _runner(clock, [100, 100, 100])
    records = ev.run_budgeted_waves(_waves(3), run, budget_s=250, started=0.0, clock=clock, margin_s=15)
    assert [r["status"] for r in records] == ["ok", "ok", "skipped"]
    assert records[2]["reason"] == "time budget"
    assert [index for index, _ in run.calls] == [0, 1]


def test_a_running_wave_is_cancelled_at_the_budget_and_later_waves_are_skipped():
    clock = _Clock()
    run = _runner(clock, [500, 100], statuses=["timeout", "ok"])
    records = ev.run_budgeted_waves(_waves(2), run, budget_s=240, started=0.0, clock=clock, margin_s=15)
    assert run.calls == [(0, 225.0)]  # the time left less the margin
    assert [r["status"] for r in records] == ["timeout", "skipped"]
    assert clock.now <= 240 - 15 + 1e-9


def test_a_wave_is_not_started_with_less_than_the_floor_left():
    clock = _Clock()
    run = _runner(clock, [10])
    records = ev.run_budgeted_waves(_waves(1), run, budget_s=50, started=0.0, clock=clock, margin_s=15)
    assert records[0]["status"] == "skipped" and run.calls == []


def test_without_a_budget_every_wave_runs_with_no_timeout():
    clock = _Clock()
    run = _runner(clock, [1e6, 1e6])
    records = ev.run_budgeted_waves(_waves(2), run, budget_s=None, started=0.0, clock=clock)
    assert [r["status"] for r in records] == ["ok", "ok"]
    assert [timeout for _, timeout in run.calls] == [None, None]


# --- the whole run, with the eval_env process replaced ------------------------------------------------------------


def _fake_wave(statuses: list[str], solved: float = 1.0):
    """Stands in for one eval_env process: writes the trajectories file the real one would write."""
    seen = []

    def run(command, timeout_s, checkout, env):
        status = statuses[len(seen)]
        seen.append(command)
        if status == "ok":
            rows = ev.load_rows(command[command.index("--dataset") + 1])
            out = Path(command[command.index("--save_trajectories") + 1])
            out.parent.mkdir(parents=True, exist_ok=True)
            lines = [json.dumps({"type": "meta", "seed": 1})]
            for row in rows:
                info = {"metric": row["metric"], "exploitfix": solved, "pq_ready": solved}
                lines.append(
                    json.dumps({"type": "episode", "id": row["task_id"], "group": row["metric"], "info": info})
                )
            out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return status

    run.seen = seen
    return run


@pytest.fixture
def judged_run(tmp_path, monkeypatch):
    dataset = tmp_path / "sealed.jsonl"
    ev.write_rows(_rows(), dataset)
    monkeypatch.setattr(ev, "wait_until_healthy", lambda url, timeout: None)
    monkeypatch.setattr(ev, "check_served_model", lambda url, model: None)  # K5 #52: the endpoint is fake here
    # The contract's model files read as cached, so main never fetches from the Hub (the ladder has its own tests).
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo_id, filename, revision=None: filename)
    monkeypatch.delenv("PATCHPROOF_BASE_URL", raising=False)
    monkeypatch.delenv("VLLM_SERVER_URL", raising=False)

    def argv(*extra):
        return [
            "--model",
            "m",
            "--base_url",
            "http://h:1/v1",
            "--no_fresh",
            "--subset_per_family",
            "6",
            "--dataset",
            str(dataset),
            "--sandbox_backend",
            "modal",
            "--output_dir",
            str(tmp_path / "out"),
            "--seed",
            "5",
            *extra,
        ]

    return argv, tmp_path / "out"


def test_full_judged_run_writes_the_subset_headline(judged_run, monkeypatch, capsys):
    argv, out = judged_run
    fake = _fake_wave(["ok"], solved=1.0)
    monkeypatch.setattr(ev, "_run_wave", fake)
    assert ev.main(argv()) == 0
    summary = json.loads((out / "summary-seed5-base-published.json").read_text(encoding="utf-8"))
    subset = summary["judged_subset"]
    assert (subset["items_planned"], subset["items_scored"], subset["items_skipped"]) == (30, 30, 0)
    assert subset["status"] == "complete" and subset["subset_per_family"] == 6 and subset["seed"] == 5
    assert summary["exploitfix@1"] == 1.0 and summary["pq_ready@1"] == 1.0
    assert summary["exploitfix_episodes"] == 24 and summary["pq_episodes"] == 6
    assert summary["headline"].startswith("JUDGED SUBSET (6 per family = 30 items, seed 5)")
    assert "JUDGED SUBSET" in capsys.readouterr().out
    # One wave of 30 episodes at once, one sample each; the endpoint reaches the process verbatim.
    [command] = fake.seen
    assert command[command.index("--max_workers") + 1] == "30"
    assert command[command.index("--base_url") + 1] == "http://h:1/v1"
    assert command[command.index("--num_samples") + 1] == "1"


def test_a_cancelled_wave_gives_a_partial_summary_and_exits_nonzero(judged_run, monkeypatch, capsys):
    argv, out = judged_run
    monkeypatch.setattr(ev, "_run_wave", _fake_wave(["ok", "timeout"]))
    assert ev.main(argv("--wave_size", "15")) == 4
    summary = json.loads((out / "summary-seed5-base-published.json").read_text(encoding="utf-8"))
    subset = summary["judged_subset"]
    assert (subset["items_planned"], subset["items_scored"], subset["items_skipped"]) == (30, 15, 15)
    assert subset["status"] == "partial"
    assert {entry["reason"] for entry in subset["skipped"]} == {"cancelled at the time budget"}
    assert [wave["status"] for wave in subset["waves"]] == ["ok", "timeout"]
    assert "[partial]" in summary["headline"] and "15/30 items scored, 15 skipped" in summary["headline"]
    # Both metrics still come from the merged trajectories of the finished wave only.
    assert summary["exploitfix_episodes"] + summary["pq_episodes"] == 15
    assert "invalid for acceptance" in capsys.readouterr().err


def test_a_run_that_scores_nothing_still_writes_a_summary_and_exits_nonzero(judged_run, monkeypatch):
    argv, out = judged_run
    monkeypatch.setattr(ev, "_run_wave", _fake_wave(["timeout"]))
    assert ev.main(argv()) == ev.EXIT_NOTHING_SCORED
    summary = json.loads((out / "summary-seed5-base-published.json").read_text(encoding="utf-8"))
    assert summary["judged_subset"]["status"] == "empty"
    assert summary["judged_subset"]["items_scored"] == 0 and summary["judged_subset"]["items_skipped"] == 30


def test_a_failed_wave_is_not_scored_and_not_a_crash(judged_run, monkeypatch):
    argv, out = judged_run
    monkeypatch.setattr(ev, "_run_wave", _fake_wave(["ok", "failed"]))
    assert ev.main(argv("--wave_size", "15")) == 4
    summary = json.loads((out / "summary-seed5-base-published.json").read_text(encoding="utf-8"))
    assert summary["judged_subset"]["status"] == "partial"
    assert {entry["reason"] for entry in summary["judged_subset"]["skipped"]} == {"eval_env failed"}


def test_unhealthy_endpoint_stops_the_run_loudly(judged_run, monkeypatch):
    argv, _ = judged_run

    def refuse(url, timeout):
        raise TimeoutError("no answer")

    monkeypatch.setattr(ev, "wait_until_healthy", refuse)
    with pytest.raises(SystemExit, match="not healthy"):
        ev.main(argv())


def test_aggregate_names_items_scored(tmp_path):
    run = tmp_path / "seed1"
    run.mkdir()
    (run / "trajectories.jsonl").write_text(
        json.dumps({"type": "episode", "id": "a", "group": "exploitfix", "info": {"exploitfix": 1.0}}) + "\n",
        encoding="utf-8",
    )
    # A directory with no summary is refused by default (K5 #58); --allow_partial pools it anyway.
    assert ev.aggregate_runs([run], allow_partial=True)["items_scored"] == 1


# --- the endpoint rule -------------------------------------------------------------------------------------------


def _plan_args(**overrides):
    values = {"base_url": None, "model": "m", "adapter": None}
    values.update(overrides)
    return type("Args", (), values)()


def test_endpoint_comes_from_the_flag_then_the_environment():
    env = {"PATCHPROOF_BASE_URL": "http://a:1/v1", "VLLM_SERVER_URL": "http://b:2/"}
    assert resolve_endpoint("http://flag:3/v1", env) == ("http://flag:3/v1", "--base_url")
    assert resolve_endpoint(None, env) == ("http://a:1/v1", "PATCHPROOF_BASE_URL")
    assert resolve_endpoint(None, {"VLLM_SERVER_URL": "http://b:2/"}) == ("http://b:2/v1", "VLLM_SERVER_URL")
    assert resolve_endpoint(None, {"PATCHPROOF_BASE_URL": "  "}) is None


def test_environment_endpoint_manages_no_server():
    url, served, env = build_serve_plan(_plan_args(), {"PATCHPROOF_BASE_URL": "http://a:1/v1"}, which=lambda _: None)
    assert (url, served, env) == ("http://a:1/v1", "m", {})


def test_no_endpoint_and_no_manageable_server_fails_loudly_without_localhost():
    with pytest.raises(SystemExit) as stopped:
        build_serve_plan(_plan_args(), {}, which=lambda _: None)
    message = str(stopped.value)
    assert "PATCHPROOF_BASE_URL" in message and "--base_url" in message and "never assumes localhost" in message
    assert "http://localhost" not in message


def test_no_endpoint_and_no_model_fails_loudly():
    with pytest.raises(SystemExit, match="--model is not given"):
        build_serve_plan(_plan_args(model=None), {}, which=lambda _: "/usr/bin/docker")


def test_a_manageable_server_is_started_only_without_an_endpoint():
    url, served, env = build_serve_plan(
        _plan_args(
            base_url=None,
            adapter=None,
            vllm_gpus="0",
            vllm_tp=1,
            vllm_gpu_mem=None,
            vllm_port=8000,
            vllm_extra_args=[],
        ),
        {},
        which=lambda _: "/usr/bin/docker",
    )
    assert url == "http://localhost:8000/v1" and env["VLLM_MODEL"] == "m"


# --- offline and tokenless ---------------------------------------------------------------------------------------

_TOKEN_VARS = (
    "OPENAI_API_KEY",
    "VLLM_API_KEY",
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "OPENROUTER_API_KEY",
    "NEBIUS_API_KEY",
    "ANTHROPIC_API_KEY",
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "WANDB_API_KEY",
    "WHITECIRCLE_API_KEY",
    "FIRECRAWL_API_KEY",
)


@pytest.fixture
def offline(monkeypatch):
    for name in _TOKEN_VARS:
        monkeypatch.delenv(name, raising=False)
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise AssertionError("network access attempted by the eval path")

    for target in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, target, refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    return attempts


def test_command_building_and_fresh_items_need_no_network_and_no_tokens(offline, tmp_path, local_published_dataset):
    args = ev.parse_args(
        ["--model", "m", "--base_url", "http://h:1/v1", "--seed", "20270102", "--output_dir", str(tmp_path)]
    )
    first = ev.build_fresh_subset(args.seed, tmp_path / "a", 1, jobs=2, spare=1, published=local_published_dataset)
    second = ev.build_fresh_subset(args.seed, tmp_path / "b", 1, jobs=2, spare=1, published=local_published_dataset)
    rows = ev.load_rows(first["dataset"])
    assert sorted(row["family"] for row in rows) == sorted(FAMILIES)

    # Deterministic in the seed: the same task ids, prompts, sources, fixes and public tests from a second
    # generation (PQ ciphertexts and signatures inside hidden tests stay random by design).
    def visible(dataset):
        out = []
        for row in ev.load_rows(dataset):
            task = json.loads(row["task"])
            out.append(
                (
                    row["task_id"],
                    row["prompt"],
                    task["vulnerable_source"],
                    task["reference_fix"],
                    task["visible_tests"],
                )
            )
        return out

    assert visible(first["dataset"]) == visible(second["dataset"])
    other = ev.build_fresh_subset(20270107, tmp_path / "c", 1, jobs=2, spare=1, published=local_published_dataset)
    assert visible(other["dataset"]) != visible(first["dataset"])

    command = ev.build_eval_command(args, first["dataset"], "http://h:1/v1", "m", "bubblewrap", "modal", tmp_path)
    assert command[command.index("--base_url") + 1] == "http://h:1/v1"
    assert "--api_key" not in command  # the client's keyless placeholder is used, never a real key
    assert not offline


def test_the_whole_judged_main_makes_no_network_call_of_its_own(
    offline, tmp_path, monkeypatch, local_published_dataset
):
    monkeypatch.setattr(ev, "wait_until_healthy", lambda url, timeout: None)
    monkeypatch.setattr(ev, "check_served_model", lambda url, model: None)  # K5 #52: the endpoint is fake here
    monkeypatch.setattr(ev, "_run_wave", _fake_wave(["ok"]))
    # This orchestration test supplies the model-cache hits; the tokenizer-cache ladder has its own tests.
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo_id, filename, revision=None: filename)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    # Real fresh generation (1 per family keeps it short), the stratified subset, the wave and the summary.
    code = ev.main(
        [
            "--model",
            "m",
            "--base_url",
            "http://h:1/v1",
            "--seed",
            "20270104",
            "--subset_per_family",
            "1",
            "--dataset",
            str(local_published_dataset),
            "--sandbox_backend",
            "modal",
            "--output_dir",
            str(tmp_path / "out"),
            "--fresh_jobs",
            "2",
        ]
    )
    assert code == 0 and not offline
    summary = json.loads(next((tmp_path / "out").glob("summary-seed20270104-*.json")).read_text(encoding="utf-8"))
    assert summary["judged_subset"]["items_scored"] == 5 and summary["judged_subset"]["fresh_seed"] == 20270104


def test_a_flaky_validation_is_retried_so_the_seed_selects_the_same_tasks(
    tmp_path, monkeypatch, local_published_dataset
):
    from competition.patchproof import generate

    calls = []

    def flaky_validate(tasks, jobs, backend):
        calls.append([task["task_id"] for task in tasks])
        if len(calls) == 1:  # the first task of the first family drops once, as a loaded run can
            dropped = tasks[0]["task_id"]
            kept = [task for task in tasks if task["task_id"] != dropped]
            return kept, {"validated": len(tasks), "kept": len(kept), "dropped": 1, "dropped_tasks": {dropped: ["x"]}}
        return list(tasks), {"validated": len(tasks), "kept": len(tasks), "dropped": 0, "dropped_tasks": {}}

    monkeypatch.setattr(generate, "validate_all", flaky_validate)
    result = ev.build_fresh_subset(20270110, tmp_path, 1, jobs=1, spare=1, published=local_published_dataset)
    assert result["retried"] == 1 and result["validation"]["dropped"] == 0
    assert len(calls) == 2 and len(calls[1]) == 1 and calls[1][0] == calls[0][0]
    # The retried task is back in the chosen set: index 000 of its family, not the spare.
    assert {row["task_id"].rsplit("-", 1)[1] for row in ev.load_rows(result["dataset"])} == {"000"}


@pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX")
def test_a_wave_still_running_is_killed_with_its_children():
    import subprocess
    import sys
    import time

    code = (
        "import subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); time.sleep(60)"
    )
    process = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    began = time.monotonic()
    ev._terminate(process, grace_s=5)
    assert process.poll() is not None and time.monotonic() - began < 10
