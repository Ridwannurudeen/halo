"""D7 item 2 and finding f8: the per-episode deadline, the partial episodes a killed wave keeps, and the rates that
say how episodes ended.

The stalled-episode test drives Halo's eval runner against the real PatchProof environment (unsafe-local grader and
sandbox, as ``test_environment.py``); the wave tests replace the ``eval_env`` process, as ``test_k5_eval.py`` does.
"""

import asyncio
import json
import sys
import time
import types
from pathlib import Path

import huggingface_hub
import pytest

from competition.patchproof import eval_patchproof as ev

pytestmark = pytest.mark.cpu

FAMILIES = ["insecure_deserialization", "path_traversal", "ssrf", "crypto_ecb", "pq_dsa_ecdsa"]


# --- the stalled episode, end to end through Halo's eval runner ----------------------------------------------------


def _call(name: str, arguments: dict):
    from tests.common.fake_chat_client import chat_reply

    call = types.SimpleNamespace(
        id=f"call-{name}", function=types.SimpleNamespace(name=name, arguments=json.dumps(arguments))
    )
    return chat_reply(answer="", finish_reason="tool_calls", completion_tokens=5, tool_calls=[call])


def test_a_stalled_episode_ends_on_time_graded_on_its_workspace_and_the_rest_score(monkeypatch):
    from competition.patchproof.environment import PatchProofEnvironment
    from competition.patchproof.generator import build_templates, to_task
    from halo.configs.grpo_environmental import EnvironmentConfig
    from halo.environments.rollout_config import RolloutConfig
    from halo.environments.rollouts import eval_runner
    from tests.common.fake_chat_client import chat_reply

    tasks = [
        to_task(template, index, "train") for index, template in enumerate(build_templates(["idor_authz"], 3, seed=3))
    ]
    names = [f"task-{index}" for index in range(len(tasks))]
    final = chat_reply(answer="Final answer: patched.", finish_reason="stop", completion_tokens=3)
    stall = asyncio.Event()
    scripts = {
        # Writes the fix, then its next request never returns: only the deadline ends it.
        names[0]: [_call("write_file", {"path": "service.py", "content": tasks[0]["reference_fix"]}), stall],
        **{
            name: [
                _call("write_file", {"path": "service.py", "content": task["reference_fix"]}),
                _call("submit_patch", {"path": "service.py"}),
                final,
            ]
            for name, task in zip(names[1:], tasks[1:], strict=True)
        },
    }

    async def chat(client, **request):
        prompt = next(m["content"] for m in request["messages"] if m["role"] == "user")
        item = scripts[next(name for name in names if name in prompt)].pop(0)
        if item is stall:
            await stall.wait()
        return item

    monkeypatch.setattr(eval_runner, "chat_completion", chat)
    env_config = EnvironmentConfig(
        environment_type="patchproof",
        environment_kwargs={
            "grader_backend": "unsafe-local",
            "sandbox_backend": "local",
            "allow_unsafe_for_tests": True,
        },
    ).to_env_config()
    env = PatchProofEnvironment(**env_config)  # what the registry builds for "patchproof"
    examples = [
        {
            "prompt": f"Fix service.py ({name}).",
            "context": {"task": json.dumps(task)},
            "id": name,
            "group": "exploitfix",
        }
        for name, task in zip(names, tasks, strict=True)
    ]
    deadline_s = 8.0
    began = time.monotonic()
    try:
        rows = asyncio.run(
            eval_runner.collect_results(
                env,
                examples,
                client=object(),
                rollout=RolloutConfig(model_name="m", temperature=0.0, max_tokens=64),
                collect_trajectories=True,
                episode_deadline_s=deadline_s,
            )
        )
    finally:
        env.close()
    elapsed = time.monotonic() - began
    assert deadline_s <= elapsed < deadline_s + 30, elapsed

    stalled, *answered = (row["samples"][0] for row in rows)
    assert eval_runner.GENERATION_ERROR_KEY not in stalled, "a deadline cut is graded, never dropped"
    assert stalled["stats"]["deadline_cut"] is True and stalled["trajectory"]["truncated"] is True
    info = stalled["trajectory"]["info"]
    # Never submitted: the environment graded the workspace service.py, which holds the fix it wrote.
    assert info["exploitfix"] == 1.0 and info["exploitfix_strict"] == 0.0 and not info.get("patch_submitted")
    assert len(answered) == 2
    for sample in answered:
        assert sample["stats"]["deadline_cut"] is False
        assert sample["trajectory"]["info"]["exploitfix_strict"] == 1.0


# --- the wave: its deadline, and the partial episodes of a killed wave --------------------------------------------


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


def _episode(row: dict, solved: float = 1.0, **fields) -> str:
    info = {"metric": row["metric"], "exploitfix": solved, "pq_ready": solved}
    return json.dumps({"type": "episode", "id": row["task_id"], "group": row["metric"], "info": info, **fields}) + "\n"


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


def _killed_wave(finished: int, status: str = "timeout"):
    """An eval_env process killed at the budget: ``finished`` episodes in its partial file, then a line the kill cut
    short."""
    seen = []

    def wave(command, timeout_s, checkout, env):
        seen.append((command, timeout_s))
        rows = ev.load_rows(command[command.index("--dataset") + 1])
        partial = Path(command[command.index("--save_trajectories") + 1]).parent / ev.PARTIAL_TRAJECTORIES
        lines = [_episode(row, stats={"deadline_cut": index == 0}) for index, row in enumerate(rows[:finished])]
        partial.write_text("".join(lines) + _episode(rows[finished])[:40], encoding="utf-8")
        return status

    wave.seen = seen
    return wave


def _finished_wave(status: str = "ok"):
    """An eval_env process that finished: every episode in its trajectory file (``timeout``: killed after that)."""
    seen = []

    def wave(command, timeout_s, checkout, env):
        seen.append((command, timeout_s))
        rows = ev.load_rows(command[command.index("--dataset") + 1])
        out = Path(command[command.index("--save_trajectories") + 1])
        out.write_text(json.dumps({"type": "meta"}) + "\n" + "".join(_episode(row) for row in rows), encoding="utf-8")
        return status

    wave.seen = seen
    return wave


def test_a_wave_killed_at_the_budget_keeps_the_episodes_it_finished(run, monkeypatch):
    argv, summary = run
    wave = _killed_wave(finished=20)
    monkeypatch.setattr(ev, "_run_wave", wave)
    assert ev.main(argv()) == 4
    result = summary()
    subset = result["judged_subset"]
    assert (subset["items_planned"], subset["items_scored"], subset["items_skipped"]) == (30, 20, 10)
    assert subset["status"] == "partial" and [w["status"] for w in subset["waves"]] == ["timeout"]
    assert {entry["reason"] for entry in subset["skipped"]} == {"cancelled at the time budget"}
    assert result["exploitfix_episodes"] + result["pq_episodes"] == 20, "the torn last line is dropped"
    assert result["deadline_cut_rate"] == pytest.approx(1 / 20)
    assert "20/30 items scored, 10 skipped" in result["headline"] and "deadline cuts 0.050" in result["headline"]


def test_a_wave_killed_after_it_wrote_its_trajectory_file_keeps_every_episode(run, monkeypatch):
    """eval_env removes the partial file right after the trajectory file is written: a kill landing in between finds
    the trajectory file alone."""
    argv, summary = run
    monkeypatch.setattr(ev, "_run_wave", _finished_wave("timeout"))
    assert ev.main(argv()) == 0
    subset = summary()["judged_subset"]
    assert (subset["items_scored"], subset["items_skipped"], subset["status"]) == (30, 0, "complete")
    assert [wave["status"] for wave in subset["waves"]] == ["timeout"]


def test_an_item_cut_short_of_its_samples_is_skipped_and_the_run_is_partial(run, monkeypatch, tmp_path):
    """With ``--num_samples 2`` a wave killed after one sample of every item has a verdict for all 30 items, yet half
    their episodes never ran: the run is ``partial``, each item is listed, and ``--aggregate`` refuses it."""
    argv, summary = run

    def wave(command, timeout_s, checkout, env):
        rows = ev.load_rows(command[command.index("--dataset") + 1])
        partial = Path(command[command.index("--save_trajectories") + 1]).parent / ev.PARTIAL_TRAJECTORIES
        partial.write_text("".join(_episode(row) for row in rows), encoding="utf-8")
        return "timeout"

    monkeypatch.setattr(ev, "_run_wave", wave)
    assert ev.main(argv("--num_samples", "2")) == 4
    subset = summary()["judged_subset"]
    assert (subset["items_planned"], subset["items_scored"], subset["items_skipped"]) == (30, 30, 30)
    assert subset["status"] == "partial"
    assert {entry["reason"] for entry in subset["skipped"]} == {"timeout (1 of 2 samples finished)"}
    with pytest.raises(ValueError, match="'partial', not complete"):
        ev.aggregate_runs([tmp_path / "out"])


def test_max_workers_given_through_extra_in_any_spelling_is_the_only_one_the_driver_gets(run, monkeypatch):
    argv, _ = run
    for extra in (["--max_workers=8"], ["--max_w", "8"]):
        wave = _finished_wave()
        monkeypatch.setattr(ev, "_run_wave", wave)
        assert ev.main(argv("--extra", *extra)) == 0
        [(command, _)] = wave.seen
        assert [token for token in command if token.startswith("--max_w")] == extra[:1]


def test_the_partial_file_eval_env_writes_is_the_one_the_wrapper_reads(monkeypatch, tmp_path):
    """The driver derives the partial path from ``--save_trajectories``; for a wave's ``trajectories.jsonl`` it must be
    ``PARTIAL_TRAJECTORIES`` beside it, or every killed wave would score nothing."""
    from halo.entrypoints import generic_env_eval

    eval_env = pytest.importorskip(
        "scripts.environments.inference.eval_env",
        reason="Halo's eval driver does not import on this host; this test runs in the Halo image",
        exc_type=ImportError,
    )

    handed = {}

    class Built(Exception):
        """Raised where the driver starts the episodes."""

    async def collect_results(*args, **kwargs):
        handed.update(kwargs)
        raise Built

    monkeypatch.setattr(
        generic_env_eval, "build_column_examples", lambda args: [{"prompt": "p", "context": {"answer": "1"}}]
    )
    monkeypatch.setattr(generic_env_eval, "build_openai_client", lambda **kwargs: None)
    monkeypatch.setattr(generic_env_eval, "collect_results", collect_results)
    wave_dir = tmp_path / "waves" / "wave-00"
    argv = ["--env_type", "native_math", "--dataset", "d", "--model", "m"]
    trajectories = wave_dir / "trajectories.jsonl"
    monkeypatch.setattr(sys, "argv", ["eval_env.py", *argv, "--save_trajectories", str(trajectories)])
    with pytest.raises(Built):
        eval_env.main()
    assert Path(handed["partial_path"]) == wave_dir / ev.PARTIAL_TRAJECTORIES


def test_a_failed_wave_contributes_nothing_even_with_a_partial_file(run, monkeypatch):
    argv, summary = run
    monkeypatch.setattr(ev, "_run_wave", _killed_wave(finished=20, status="failed"))
    assert ev.main(argv()) == ev.EXIT_NOTHING_SCORED
    assert summary()["judged_subset"]["items_scored"] == 0


def test_a_partial_file_an_earlier_run_left_is_never_read(run, monkeypatch, tmp_path):
    argv, summary = run
    monkeypatch.setattr(ev, "_run_wave", _killed_wave(finished=20))
    ev.main(argv())
    stale = tmp_path / "out" / "waves" / "wave-00" / ev.PARTIAL_TRAJECTORIES
    assert stale.is_file()
    monkeypatch.setattr(ev, "_run_wave", lambda command, timeout_s, checkout, env: "timeout")
    assert ev.main(argv()) == ev.EXIT_NOTHING_SCORED
    assert not stale.exists() and summary()["judged_subset"]["items_scored"] == 0


def test_each_wave_gets_the_time_left_less_start_up_and_the_grade_reserve(run, monkeypatch):
    argv, summary = run
    wave = _finished_wave()
    monkeypatch.setattr(ev, "_run_wave", wave)
    ev.main(argv())
    [(command, timeout_s)] = wave.seen
    deadline = float(command[command.index("--episode_deadline_s") + 1])
    assert deadline == pytest.approx(
        min(ev.EPISODE_STALL_GUARD_S, timeout_s - ev.EVAL_ENV_STARTUP_S - ev.GRADE_RESERVE_S), abs=0.1
    )
    assert ev.GRADE_RESERVE_S == ev.JUDGED_GRADE_BUDGET_S + 10.0
    assert summary()["judged_subset"]["waves"][0]["episode_deadline_s"] == deadline


def test_a_short_wave_gets_the_deadline_floor_and_an_unbudgeted_run_none(run, monkeypatch):
    argv, summary = run
    wave = _finished_wave()
    monkeypatch.setattr(ev, "_run_wave", wave)
    ev.main(argv("--time_budget", "70"))
    [(command, timeout_s)] = wave.seen
    assert timeout_s < ev.EVAL_ENV_STARTUP_S + ev.GRADE_RESERVE_S + ev.EPISODE_DEADLINE_FLOOR_S
    assert float(command[command.index("--episode_deadline_s") + 1]) == ev.EPISODE_DEADLINE_FLOOR_S
    full = _finished_wave()
    monkeypatch.setattr(ev, "_run_wave", full)
    ev.main(argv("--full", "--num_samples", "1"))
    assert full.seen
    assert all(timeout_s is None and "--episode_deadline_s" not in command for command, timeout_s in full.seen)


# --- f8: how the episodes ended -----------------------------------------------------------------------------------


def test_the_rates_tell_a_missing_answer_from_truncation_deadline_cuts_and_sandbox_faults(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    path.write_text(
        "".join(
            [
                # Answered; cut at the turn budget without an answer; cut by the deadline; ended by a sandbox fault.
                json.dumps(
                    {
                        "type": "episode",
                        "id": "a",
                        "group": "exploitfix",
                        "truncated": False,
                        "info": {"exploitfix": 1.0, "completed": True},
                    }
                )
                + "\n",
                json.dumps(
                    {
                        "type": "episode",
                        "id": "b",
                        "group": "exploitfix",
                        "truncated": True,
                        "info": {"exploitfix": 0.0, "completed": False},
                    }
                )
                + "\n",
                json.dumps(
                    {
                        "type": "episode",
                        "id": "c",
                        "group": "exploitfix",
                        "truncated": True,
                        "stats": {"deadline_cut": True},
                        "info": {"exploitfix": 1.0, "completed": False},
                    }
                )
                + "\n",
                json.dumps(
                    {
                        "type": "episode",
                        "id": "d",
                        "group": "pq",
                        "truncated": False,
                        "info": {"pq_ready": 0.0, "completed": False, "sandbox_fault": "sandbox died"},
                    }
                )
                + "\n",
            ]
        ),
        encoding="utf-8",
    )
    metrics = ev.compute_metrics(path)
    assert metrics["no_final_answer_rate"] == 0.75
    assert metrics["truncation_rate"] == 0.5
    assert metrics["deadline_cut_rate"] == 0.25
    assert metrics["sandbox_fault_rate"] == 0.25


def test_the_new_rates_are_pooled_and_read_n_a_when_nothing_ran(tmp_path):
    args = ev.parse_args(["--model", "m", "--base_url", "http://h:1/v1", "--full"])
    empty = json.loads(ev.write_summary(args, "m", tmp_path).read_text(encoding="utf-8"))
    for key in ("submit_rate", "no_final_answer_rate", "truncation_rate", "deadline_cut_rate", "sandbox_fault_rate"):
        assert empty[key] is None
    assert "no final answer n/a" in empty["headline"] and "sandbox faults n/a" in empty["headline"]
    runs = []
    for name, cut in (("one", True), ("two", False)):
        directory = tmp_path / name
        directory.mkdir()
        (directory / "trajectories.jsonl").write_text(
            json.dumps(
                {
                    "type": "episode",
                    "id": name,
                    "group": "exploitfix",
                    "stats": {"deadline_cut": cut},
                    "info": {"exploitfix": 1.0},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        runs.append(directory)
    pooled = ev.aggregate_runs(runs, allow_partial=True)
    assert pooled["deadline_cut_rate"] == 0.5 and pooled["no_final_answer_rate"] == 1.0
