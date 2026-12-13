"""D7 at the real Halo seam: the tool-error price an unconfigured environment charges, and the launch check's reach.

Runs where Halo imports (the image, the WSL test venv); skipped elsewhere, like ``test_environment.py``.
"""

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

import competition.patchproof.environment as patchproof_env  # noqa: E402
from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.episodes.episode_scoring import EpisodeScoringMixin  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402


def _env(isolated_registry):
    env_config = EnvironmentConfig(
        environment_type="patchproof",
        environment_kwargs={
            "grader_backend": "unsafe-local",
            "sandbox_backend": "local",
            "allow_unsafe_for_tests": True,
        },
    ).to_env_config()
    return build_environment("patchproof", env_config)


def _call(name, arguments) -> dict:
    return {"tool_calls": [{"id": "call_1", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def test_an_unconfigured_environment_charges_a_failed_tool_call_once(isolated_registry):
    """Without ``tool_error_penalty`` in the config, Halo's uncapped per-call penalty used to stack on the env's own."""
    env = _env(isolated_registry)
    assert env.tool_error_penalty == 0.0
    task = to_task(build_templates(["idor_authz"], 1, seed=3)[0], 0, "train")
    ids, _ = env.reset(["Fix service.py."], [{"task": json.dumps(task)}])
    env.step(ids, [""], [_call("run_code", {})])
    env.step(ids, [""], [_call("write_file", {"path": "service.py", "content": task["reference_fix"]})])
    env.step(ids, [""], [_call("submit_patch", {"path": "service.py"})])
    final = env.step(ids, ["Final answer: patched."], [{}])[0]
    assert final.done and final.trajectory.info["exploitfix"] == 1.0
    assert final.trajectory.total_reward == pytest.approx(1.0 - patchproof_env.TOOL_ERROR_PENALTY)


def test_verify_backend_reaches_halo_s_external_term_probe(isolated_registry, monkeypatch):
    probed = []
    monkeypatch.setattr(EpisodeScoringMixin, "verify_backend", lambda self: probed.append(type(self).__name__))
    _env(isolated_registry).verify_backend()
    assert probed == ["PatchProofEnvironment"]
