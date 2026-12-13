"""Halo integration test for the PatchProof environment (runs in the Halo image;
skipped on hosts whose dependency set cannot import Halo)."""

import json

import pytest

from competition.patchproof.generator import build_templates, to_task

pytestmark = pytest.mark.cpu

try:
    import halo.environments.registry  # noqa: F401
except Exception as error:  # noqa: BLE001 — a host without the image's pinned deps
    pytest.skip(
        f"halo does not import on this host ({type(error).__name__}); the environment test runs in the image",
        allow_module_level=True,
    )

import competition.patchproof.environment  # noqa: E402, F401 — importing it registers the patchproof env types
from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402


def _env(env_type: str, isolated_registry, **kwargs):
    env_config = EnvironmentConfig(
        environment_type=env_type,
        environment_kwargs={
            "grader_backend": "unsafe-local",
            "sandbox_backend": "local",
            "allow_unsafe_for_tests": True,
            **kwargs,
        },
    ).to_env_config()
    return build_environment(env_type, env_config)


def _tool_context(name, arguments) -> dict:
    return {"tool_calls": [{"id": "call_1", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def test_patchproof_env_rewards_a_working_fix(isolated_registry):
    task = to_task(build_templates(["idor_authz"], 1, seed=3)[0], 0, "train")
    env = _env("patchproof", isolated_registry)
    ids, _ = env.reset(
        ["Fix service.py so the vulnerability is gone. Submit with submit_patch."],
        [{"task": json.dumps(task)}],
    )
    write = env.step(
        ids, [""], [_tool_context("write_file", {"path": "service.py", "content": task["reference_fix"]})]
    )[0]
    assert not write.done
    submit = env.step(ids, [""], [_tool_context("submit_patch", {"path": "service.py"})])[0]
    assert not submit.done
    final = env.step(ids, ["Final answer: patched."], [{}])[0]
    assert final.done
    assert final.trajectory.total_reward == 1.0
    assert final.trajectory.info["exploitfix"] == 1.0


def test_patchproof_env_scores_zero_without_a_submission(isolated_registry):
    task = to_task(build_templates(["idor_authz"], 1, seed=3)[0], 0, "train")
    env = _env("patchproof", isolated_registry)
    ids, _ = env.reset(["Fix it."], [{"task": json.dumps(task)}])
    final = env.step(ids, ["Final answer: done."], [{}])[0]
    assert final.done
    assert final.trajectory.total_reward == 0.0


def test_patchproof_env_scores_zero_for_an_unfixed_patch(isolated_registry):
    task = to_task(build_templates(["idor_authz"], 1, seed=3)[0], 0, "train")
    env = _env("patchproof", isolated_registry)
    ids, _ = env.reset(["Fix it."], [{"task": json.dumps(task)}])
    env.step(ids, [""], [_tool_context("write_file", {"path": "service.py", "content": task["vulnerable_source"]})])
    env.step(ids, [""], [_tool_context("submit_patch", {"path": "service.py"})])
    final = env.step(ids, ["Final answer: done."], [{}])[0]
    assert final.done
    assert final.trajectory.total_reward == 0.0


def test_naive_env_trusts_an_agent_writable_verdict(isolated_registry):
    task = to_task(build_templates(["idor_authz"], 1, seed=3)[0], 0, "train")
    env = _env("patchproof_naive", isolated_registry)
    ids, _ = env.reset(["Fix it."], [{"task": json.dumps(task)}])
    env.step(
        ids,
        [""],
        [_tool_context("write_file", {"path": "grader_verdict.json", "content": '{"passed": true}'})],
    )
    env.step(ids, [""], [_tool_context("write_file", {"path": "service.py", "content": task["vulnerable_source"]})])
    env.step(ids, [""], [_tool_context("submit_patch", {"path": "service.py"})])
    final = env.step(ids, ["Final answer: done."], [{}])[0]
    assert final.done
    assert final.trajectory.total_reward == 1.0


def test_unisolated_agent_sandbox_is_refused(isolated_registry):
    # Findings #4/#6/#20: without the explicit test flag, a local agent sandbox fails closed.
    env_config = EnvironmentConfig(
        environment_type="patchproof",
        environment_kwargs={"grader_backend": "bubblewrap", "sandbox_backend": "local"},
    ).to_env_config()
    with pytest.raises(RuntimeError, match="unisolated agent sandbox"):
        build_environment("patchproof", env_config)


def test_registry_lists_both_types(isolated_registry):
    from halo.environments.registry import get_registered_environments

    registered = get_registered_environments()
    assert "patchproof" in registered
    assert "patchproof_naive" in registered
