"""K5 eval correctness under the judges' rerun: findings #51-#56, #58, #59, D1.

Seam-level, like ``test_eval_budget.py``: ``eval_env`` is replaced by a writer of Halo's trajectory shape.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import huggingface_hub
import pytest

from competition.patchproof import eval_patchproof as ev
from competition.patchproof import serving

pytestmark = pytest.mark.cpu

FAMILIES = ["insecure_deserialization", "path_traversal", "ssrf", "crypto_ecb", "pq_dsa_ecdsa"]
CHECKOUT = Path(__file__).resolve().parents[3]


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


def _halo_wave(status: str, solved: float = 1.0, generation_error: str | None = None, error_every: int = 0):
    """One eval_env process: Halo's ``write_trajectories_jsonl`` shape, ``generation_error`` where it is lost."""

    def run(command, timeout_s, checkout, env):
        if status == "ok":
            rows = ev.load_rows(command[command.index("--dataset") + 1])
            out = Path(command[command.index("--save_trajectories") + 1])
            lines = [json.dumps({"type": "meta"})]
            for index, row in enumerate(rows):
                lost = generation_error and (not error_every or index % error_every == 0)
                info = {} if lost else {"metric": row["metric"], "exploitfix": solved, "pq_ready": solved}
                lines.append(
                    json.dumps(
                        {
                            "type": "episode",
                            "id": row["task_id"],
                            "group": row["metric"],
                            "reward": None if lost else solved,
                            "generation_error": generation_error if lost else None,
                            "info": info,
                        }
                    )
                )
            out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return status

    return run


@pytest.fixture
def run(tmp_path, monkeypatch):
    dataset = tmp_path / "sealed.jsonl"
    ev.write_rows(_rows(), dataset)
    monkeypatch.setattr(ev, "wait_until_healthy", lambda url, timeout: None)
    monkeypatch.setattr(ev, "check_served_model", lambda url, model: None)
    # The contract's model files read as cached, so main never fetches from the Hub (the ladder has its own tests).
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo_id, filename, revision=None: filename)
    for name in ("PATCHPROOF_BASE_URL", "VLLM_SERVER_URL"):
        monkeypatch.delenv(name, raising=False)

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

    def summary():
        return json.loads((tmp_path / "out" / "summary-seed5-base-published.json").read_text(encoding="utf-8"))

    return argv, summary


# --- #51: stale waves ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("second", ["timeout", "failed"])
def test_a_killed_or_failed_wave_never_reuses_the_last_runs_trajectories(run, monkeypatch, second):
    argv, summary = run
    monkeypatch.setattr(ev, "_run_wave", _halo_wave("ok", solved=1.0))
    assert ev.main(argv()) == 0
    monkeypatch.setattr(ev, "_run_wave", _halo_wave(second))
    code = ev.main(argv())
    result = summary()
    assert code == ev.EXIT_NOTHING_SCORED
    assert result["judged_subset"]["status"] == "empty" and result["judged_subset"]["items_scored"] == 0
    assert result["exploitfix@1"] is None


def test_a_skipped_wave_leaves_no_stale_file_behind(run, monkeypatch, tmp_path):
    argv, summary = run
    monkeypatch.setattr(ev, "_run_wave", _halo_wave("ok"))
    ev.main(argv("--wave_size", "15"))
    stale = tmp_path / "out" / "waves" / "wave-01" / "trajectories.jsonl"
    assert stale.is_file()
    monkeypatch.setattr(ev, "_run_wave", _halo_wave("timeout"))
    monkeypatch.setattr(
        ev,
        "run_budgeted_waves",
        lambda waves, run_wave, **kw: [
            {
                "wave": index,
                "items": [row["task_id"] for row in wave],
                "status": "skipped",
                "reason": "time budget",
                "seconds": 0.0,
            }
            for index, wave in enumerate(waves)
        ],
    )
    assert ev.main(argv("--wave_size", "15")) == ev.EXIT_NOTHING_SCORED
    assert not stale.exists()
    assert summary()["judged_subset"]["items_scored"] == 0


# --- #52: a broken endpoint is an error ---------------------------------------------------------------------------


def test_an_endpoint_that_fails_every_request_is_an_error_not_a_zero(run, monkeypatch, capsys):
    argv, summary = run
    monkeypatch.setattr(ev, "_run_wave", _halo_wave("ok", generation_error="NotFoundError: model does not exist"))
    code = ev.main(argv())
    result = summary()
    assert code == ev.EXIT_DEGRADED
    assert result["generation_errors"] == 30 and result["exploitfix@1"] == 0 and result["pq_ready@1"] == 0
    assert "counted as failures" in result["headline"]
    assert result["judged_subset"]["items_skipped"] == 0
    assert (result["episodes_planned"], result["episodes_scored"], result["episodes_errored"]) == (30, 0, 30)
    assert "broken run" in capsys.readouterr().err


def test_lost_episodes_count_as_failures_in_their_metric(tmp_path):
    path = tmp_path / "t.jsonl"
    lines = [
        {"type": "episode", "id": "a", "group": "exploitfix", "info": {"exploitfix": 1.0}},
        {"type": "episode", "id": "b", "group": "exploitfix", "info": {"exploitfix": 0.0}},
        {"type": "episode", "id": "c", "group": "exploitfix", "generation_error": "boom", "info": {}},
        {"type": "episode", "id": "d", "group": "pq", "generation_error": "boom", "info": {}},
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    metrics = ev.compute_metrics(path)
    assert metrics["exploitfix_at_1"] == pytest.approx(1 / 3) and metrics["exploitfix_episodes"] == 3
    assert metrics["pq_ready_at_1"] == 0 and metrics["pq_episodes"] == 1
    assert metrics["generation_errors"] == 2 and metrics["items_scored"] == 2
    assert ev.scored_item_counts(path) == {"a": 1, "b": 1}


def test_many_lost_episodes_make_the_run_degraded(run, monkeypatch):
    argv, summary = run
    monkeypatch.setattr(ev, "_run_wave", _halo_wave("ok", generation_error="Timeout", error_every=2))
    assert ev.main(argv()) == ev.EXIT_DEGRADED
    assert summary()["judged_subset"]["status"] == "degraded"


def test_one_generation_error_is_reported_as_failure_and_nonzero(run, monkeypatch):
    argv, summary = run
    monkeypatch.setattr(ev, "_run_wave", _halo_wave("ok", generation_error="Timeout", error_every=100))
    assert ev.main(argv()) == ev.EXIT_DEGRADED
    result = summary()
    assert result["generation_errors"] == 1
    assert result["generation_error_rate"] == pytest.approx(1 / 30, abs=0.00005)
    assert result["judged_subset"]["items_skipped"] == 0
    assert result["episodes_scored"] == 29


class _Opener:
    def __init__(self, payload=None, error=None):
        self.payload, self.error = payload, error

    def urlopen(self, request, timeout=None):
        if self.error:
            raise self.error
        outer = self

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return json.dumps(outer.payload).encode("utf-8")

        self.url = request.full_url
        self.authorization = request.get_header("Authorization")
        return Response()


def test_the_served_name_must_be_listed_by_the_endpoint():
    opener = _Opener({"data": [{"id": "base-model"}]})
    serving.check_served_model("http://h:8000/v1", "base-model", opener=opener)
    assert opener.url == "http://h:8000/v1/models"
    with pytest.raises(SystemExit, match="does not serve a model named 'patchproof'.*base-model"):
        serving.check_served_model("http://h:8000/v1", "patchproof", opener=opener)
    with pytest.raises(SystemExit, match="cannot list the models"):
        serving.check_served_model("http://h:8000", "m", opener=_Opener(error=OSError("refused")))


def test_the_model_list_is_asked_with_the_servers_own_key_or_the_keyless_placeholder(monkeypatch):
    """A server started with ``--api-key`` refuses ``/v1/models`` without it, so the run would stop before scoring."""
    opener = _Opener({"data": [{"id": "m"}]})
    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    assert serving.listed_models("http://h:8000/v1", opener=opener) == ["m"]
    assert opener.authorization == "Bearer EMPTY"
    monkeypatch.setenv("VLLM_API_KEY", "server-key")
    serving.listed_models("http://h:8000/v1", opener=opener)
    assert opener.authorization == "Bearer server-key"


def test_a_served_name_flag_replaces_the_forced_adapter_name():
    class Args:
        base_url, model, adapter, served_name = "http://h:1/v1", "base", "org/lora", "my-lora"

    assert serving.build_serve_plan(Args(), {})[1] == "my-lora"
    Args.served_name = None
    assert serving.build_serve_plan(Args(), {})[1] == "patchproof"


# --- #53 / #54: any checkout location, any cwd ---------------------------------------------------------------------


def test_the_script_imports_from_any_cwd_with_no_pythonpath(tmp_path):
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    done = subprocess.run(
        [sys.executable, str(CHECKOUT / "competition/patchproof/eval_patchproof.py"), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "usage" in done.stdout


def test_wave_paths_are_absolute_whatever_the_cwd(tmp_path, monkeypatch):
    seen = {}

    def probe(command, timeout_s, checkout, env):
        for flag in ("--dataset", "--save_trajectories", "--output_path"):
            seen[flag] = command[command.index(flag) + 1]
        return "failed"

    work = tmp_path / "elsewhere"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(ev, "_run_wave", probe)
    monkeypatch.setattr(ev, "wait_until_healthy", lambda url, timeout: None)
    monkeypatch.setattr(ev, "check_served_model", lambda url, model: None)
    # The contract's model files read as cached, so main never fetches from the Hub (the ladder has its own tests).
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo_id, filename, revision=None: filename)
    dataset = work / "sealed.jsonl"
    ev.write_rows(_rows(), dataset)
    ev.main(
        [
            "--model",
            "m",
            "--base_url",
            "http://h:1/v1",
            "--no_fresh",
            "--subset_per_family",
            "6",
            "--sandbox_backend",
            "modal",
            "--seed",
            "7",
            "--dataset",
            "sealed.jsonl",
            "--output_dir",
            "rel-out",
        ]
    )
    assert seen and all(os.path.isabs(value) for value in seen.values()), seen
    assert Path(seen["--save_trajectories"]).is_relative_to(work.resolve())


# --- #56: compose down ---------------------------------------------------------------------------------------------


def test_compose_down_gets_the_environment_up_was_given_and_never_raises(monkeypatch):
    calls = []

    def fake_run(command, env=None, check=False):
        calls.append((command[-3:], env, check))
        return subprocess.CompletedProcess(command, 1 if "down" in command else 0)

    monkeypatch.setattr(serving.subprocess, "run", fake_run)
    runner = serving.ComposeRunner("compose.yml")
    runner.up({"HALO_SCRATCH": "/scratch", "VLLM_MODEL": "m"})
    assert runner.down() == 1  # a failed ``down`` is reported, not raised over the run's own result
    (_, up_env, _), (_, down_env, down_check) = calls
    assert down_env["HALO_SCRATCH"] == "/scratch" == up_env["HALO_SCRATCH"]
    assert down_check is False


# --- #58: aggregate -------------------------------------------------------------------------------------------------


def _run_dir(root: Path, name: str, solved: float, episodes: int, status: str = "complete", seed=None) -> Path:
    directory = root / name
    directory.mkdir()
    lines = [
        json.dumps({"type": "episode", "id": f"t{i}", "group": "exploitfix", "info": {"exploitfix": solved}})
        for i in range(episodes)
    ]
    (directory / "trajectories.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (directory / f"summary-seed{name}-base-fresh.json").write_text(
        json.dumps(
            {
                "seed": seed if seed is not None else name,
                "env_type": "patchproof",
                "model": "m",
                "adapter": None,
                "num_examples": 30,
                "num_samples": 1,
                "subset_per_family": 6,
                "judged_subset": {"status": status},
            }
        ),
        encoding="utf-8",
    )
    return directory


def test_aggregate_refuses_partial_duplicate_and_unsummarized_runs(tmp_path):
    good = _run_dir(tmp_path, "1", 1.0, 24)
    partial = _run_dir(tmp_path, "2", 0.0, 2, status="partial")
    with pytest.raises(ValueError, match="not complete"):
        ev.aggregate_runs([good, partial])
    with pytest.raises(ValueError, match="listed twice"):
        ev.aggregate_runs([good, good])
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "trajectories.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no summary"):
        ev.aggregate_runs([good, bare])
    clone = _run_dir(tmp_path, "3", 1.0, 24, seed="1")
    with pytest.raises(ValueError, match="share seed"):
        ev.aggregate_runs([good, clone])


def test_aggregate_pools_complete_runs_and_reports_each_status(tmp_path):
    pooled = ev.aggregate_runs([_run_dir(tmp_path, "1", 1.0, 24), _run_dir(tmp_path, "2", 0.0, 24)])
    assert pooled["exploitfix_episodes"] == 48 and pooled["exploitfix_at_1"] == 0.5
    assert [run["status"] for run in pooled["runs"]] == ["complete", "complete"]
    allowed = ev.aggregate_runs([_run_dir(tmp_path, "4", 0.0, 2, status="partial")], allow_partial=True)
    assert allowed["runs"][0]["status"] == "partial"


# --- #59: headline --------------------------------------------------------------------------------------------------


def test_full_run_headline_is_labelled_full_and_empty_metrics_read_na(tmp_path):
    args = ev.parse_args(["--full", "--model", "m", "--base_url", "http://h:1/v1"])
    (tmp_path / "trajectories.jsonl").write_text(
        json.dumps({"type": "episode", "id": "a", "group": "exploitfix", "info": {"exploitfix": 1.0}}) + "\n",
        encoding="utf-8",
    )
    summary = json.loads(ev.write_summary(args, "m", tmp_path, {"items_planned": 152}).read_text(encoding="utf-8"))
    assert summary["headline"].startswith("FULL SET (152 items, seed ")
    assert "None per family" not in summary["headline"] and "JUDGED" not in summary["headline"]
    assert "PQ-Ready@1 n/a (0 episodes)" in summary["headline"] and summary["pq_ready@1"] is None


# --- D1: --extra cannot undo the wrapper's isolation -----------------------------------------------------------------


@pytest.mark.parametrize(
    "flag",
    ["--env_kwargs", "--sandbox_backend", "--grader_backend", "--env_type", "--allow_unsafe_for_tests", "--dataset"],
)
@pytest.mark.parametrize("form", ["{}", "{}=x"])
def test_extra_may_not_carry_a_flag_the_wrapper_sets(flag, form):
    with pytest.raises(SystemExit):
        ev.parse_args(["--model", "m", "--base_url", "http://h:1/v1", "--extra", form.format(flag), "{}"])


def test_extra_still_forwards_harmless_flags():
    args = ev.parse_args(["--model", "m", "--base_url", "http://h:1/v1", "--extra", "--max_workers", "8"])
    assert args.extra == ["--max_workers", "8"]


def test_hidden_material_under_an_extra_ro_bind_is_exposed(tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    out = tmp_path / "results"
    out.mkdir()
    assert ev.hidden_material_exposed("bubblewrap", checkout / "d.jsonl", out, checkout) == []
    exposed = ev.hidden_material_exposed(
        "bubblewrap", checkout / "d.jsonl", out, checkout, extra_ro_binds=[str(tmp_path)]
    )
    assert str((checkout / "d.jsonl").resolve().as_posix()) in exposed
