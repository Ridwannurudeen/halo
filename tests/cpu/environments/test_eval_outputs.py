"""An eval writes its outputs once every episode has been paid for, so they must not lose the run: the
``--output_path`` dump creates a missing parent and accepts what the trajectory JSONL writer serializes, and a
trajectory flag that would write no file stops the run before its environment is built. ``--seed`` reaches the
episodes of both evals."""

import argparse
import json
import sys

import pytest

from halo.entrypoints import code_contests_eval, generic_env_eval
from halo.entrypoints.eval_contract import write_eval_outputs
from halo.environments.registry import build_environment
from halo.environments.rollout_config import RolloutConfig
from scripts.environments.inference import eval_code_contests, eval_env
from tests.common.code_contests import StubSandbox

_EVAL_RUNNERS = pytest.mark.parametrize(
    ("script", "driver", "argv"),
    [
        (eval_code_contests, code_contests_eval, ["--dataset", "d", "--model", "m"]),
        (eval_env, generic_env_eval, ["--env_type", "native_math", "--dataset", "d", "--model", "m"]),
    ],
    ids=["eval_code_contests", "eval_env"],
)


class _Built(Exception):
    """Raised where an eval builds its environment, past every flag check."""


def _write(output: str, results: list[dict]) -> None:
    args = argparse.Namespace(output_path=output, model="m", dataset="d", config=None, training_config=None)
    write_eval_outputs(
        args,
        results,
        env=None,
        traj_path=None,
        env_type="qa_search",
        split="test",
        rollout=RolloutConfig(model_name="m", temperature=0.0, max_tokens=16),
        num_samples=1,
    )


def test_the_output_dump_creates_its_parent_directory(tmp_path):
    output = tmp_path / "runs" / "eval" / "results.json"
    results = [{"group": None, "id": 1, "samples": [{"reward": 1.0, "success": True, "stats": {}}]}]

    _write(str(output), results)

    assert json.loads(output.read_text()) == results


def test_the_output_dump_accepts_what_the_trajectory_writer_accepts(tmp_path):
    """A value only ``str`` can serialize (an env-supplied set in the episode info) reaches both
    writers from the same record; the JSONL writer takes it, so the dump must not raise on it."""
    output = tmp_path / "results.json"
    info = {"seen": {"a"}}
    results = [{"group": None, "id": 1, "samples": [{"reward": 0.0, "success": False, "trajectory": {"info": info}}]}]

    _write(str(output), results)

    assert json.loads(output.read_text())[0]["samples"][0]["trajectory"]["info"]["seen"] == str(info["seen"])


def _run_until_built(script, driver, argv: list[str], monkeypatch) -> None:
    def build_environment(*args):
        raise _Built

    monkeypatch.setattr(driver, "build_environment", build_environment)
    monkeypatch.setattr(sys, "argv", ["eval.py", *argv])
    script.main()


@_EVAL_RUNNERS
@pytest.mark.parametrize(
    ("flags", "refusal"),
    [
        (["--save_trajectories", "", "--save_reasoning"], "--save_trajectories names no path"),
        (["--save_trajectories", ""], "--save_trajectories names no path"),
        (["--trajectory_dir", ""], "--trajectory_dir names no path"),
        (["--save_reasoning"], "--save_reasoning writes into the trajectory file"),
    ],
    ids=["empty-path-saving-reasoning", "empty-path", "empty-dir", "reasoning-without-a-file"],
)
def test_trajectory_flags_that_write_no_file_stop_the_run_before_its_environment(
    script, driver, argv, flags, refusal, monkeypatch
):
    """An empty path reads as unset, so the run would end with no trajectory file and no saved reasoning."""
    with pytest.raises(SystemExit, match=refusal):
        _run_until_built(script, driver, [*argv, *flags], monkeypatch)


@_EVAL_RUNNERS
@pytest.mark.parametrize(
    "flags",
    [[], ["--save_trajectories", "t.jsonl", "--save_reasoning"], ["--trajectory_dir", "runs", "--save_reasoning"]],
    ids=["no-trajectories", "path", "dir"],
)
def test_a_trajectory_path_or_none_passes_the_flag_checks(script, driver, argv, flags, monkeypatch):
    with pytest.raises(_Built):
        _run_until_built(script, driver, [*argv, *flags], monkeypatch)


@pytest.mark.parametrize(
    ("script", "driver", "argv", "example_builder", "env_extra"),
    [
        (
            eval_code_contests,
            code_contests_eval,
            ["--dataset", "d", "--model", "m"],
            "build_examples",
            {"sandbox": StubSandbox()},
        ),
        (
            eval_env,
            generic_env_eval,
            ["--env_type", "native_math", "--dataset", "d", "--model", "m"],
            "build_column_examples",
            {},
        ),
    ],
    ids=["eval_code_contests", "eval_env"],
)
@pytest.mark.parametrize(("flags", "seed"), [([], None), (["--seed", "5"], 5)], ids=["unseeded", "seeded"])
def test_the_seed_flag_reaches_the_episodes(
    script, driver, argv, example_builder, env_extra, flags, seed, monkeypatch
):
    handed = {}

    async def collect_results(*args, **kwargs):
        handed.update(kwargs)
        raise _Built

    def build_with_extra(env_type, config):
        return build_environment(env_type, {**config, **env_extra})

    monkeypatch.setattr(driver, "build_environment", build_with_extra)
    monkeypatch.setattr(driver, example_builder, lambda *args: [{"prompt": "p", "context": {"answer": "1"}}])
    monkeypatch.setattr(driver, "build_openai_client", lambda **kwargs: None)
    monkeypatch.setattr(driver, "collect_results", collect_results)
    monkeypatch.setattr(sys, "argv", ["eval.py", *argv, *flags])
    with pytest.raises(_Built):
        script.main()
    assert handed["seed"] == seed


def test_eval_env_hands_the_runner_its_deadline_and_a_partial_file_it_removes_after_the_trajectories(
    monkeypatch, tmp_path
):
    """``--episode_deadline_s`` reaches every episode, and the partial file is ``<trajectory stem>.partial.jsonl``
    beside the trajectory file, where a wrapper that kills the run reads it back; it is gone once the trajectory file
    is written."""
    handed = {}
    trajectories = tmp_path / "trajectories.jsonl"

    async def collect_results(*args, **kwargs):
        handed.update(kwargs)
        with open(kwargs["partial_path"], "w") as partial:
            partial.write("{}\n")
        return [{"group": None, "id": 1, "samples": [{"reward": 1.0, "success": True, "stats": {}}]}]

    monkeypatch.setattr(
        generic_env_eval, "build_column_examples", lambda args: [{"prompt": "p", "context": {"answer": "1"}}]
    )
    monkeypatch.setattr(generic_env_eval, "build_openai_client", lambda **kwargs: None)
    monkeypatch.setattr(generic_env_eval, "collect_results", collect_results)
    argv = ["--env_type", "native_math", "--dataset", "d", "--model", "m", "--episode_deadline_s", "12.5"]
    monkeypatch.setattr(sys, "argv", ["eval_env.py", *argv, "--save_trajectories", str(trajectories)])
    eval_env.main()
    assert handed["episode_deadline_s"] == 12.5
    assert handed["partial_path"] == str(tmp_path / "trajectories.partial.jsonl")
    assert trajectories.is_file() and not (tmp_path / "trajectories.partial.jsonl").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
