"""A whole grade has a wall-clock budget, so one hanging patch cannot stall the judged eval.

The judged run is one wave of 30 episodes, killed at its 240 s budget, and a killed wave scores nothing. Each
case has its own deadline (up to 150 s for padding-oracle tasks), and the crypto checks refresh it and start
helper processes, so without a per-grade cap a patch that hangs on every call held one grade for minutes.
"""

import ast
import json
import time
from pathlib import Path

import pytest
import yaml

from competition.patchproof.eval_patchproof import JUDGED_GRADE_BUDGET_S, build_eval_command, parse_args
from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.grader import grade, naive_grade

BACKEND = "unsafe-local"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
GRPO_ARMS = [
    "grpo-environmental-gptoss-20b-patchproof-lora-h200.yaml",
    "grpo-environmental-gptoss-20b-patchproof-lora-ep1.yaml",
    "grpo-environmental-gptoss-20b-patchproof-naive-lora-ep1.yaml",
]


def _task():
    return to_task(build_templates(["sql_injection"], 1, 7)[0], 0)


def _hang_every_function(source: str) -> str:
    """Make every public function loop forever before doing anything."""
    lines = source.splitlines(keepends=True)
    starts = [
        node.body[0].lineno - 1
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    ]
    for start in sorted(starts, reverse=True):
        indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
        lines.insert(start, f"{indent}while True:\n{indent}    pass\n")
    return "".join(lines)


def test_a_hanging_patch_scores_zero_within_the_grade_budget():
    task = _task()
    source = _hang_every_function(task["reference_fix"])
    started = time.monotonic()
    result = grade(task, source, timeout=30.0, backend=BACKEND, budget=4.0)
    elapsed = time.monotonic() - started
    assert result["passed"] is False
    assert elapsed < 15, f"grade took {elapsed:.1f} s against a 4 s budget"
    assert any("budget" in (case.get("error") or "") for case in result["cases"])


def test_an_honest_fix_passes_under_the_judged_budget():
    task = _task()
    result = grade(
        task, task["reference_fix"], timeout=float(task["case_timeout"]), backend=BACKEND, budget=JUDGED_GRADE_BUDGET_S
    )
    assert result["passed"] is True


def test_no_budget_keeps_the_per_case_deadlines_only():
    task = _task()
    assert grade(task, task["reference_fix"], timeout=float(task["case_timeout"]), backend=BACKEND)["passed"] is True


def test_the_judged_eval_sets_the_grade_budget(tmp_path):
    args = parse_args(["--model", "m", "--base_url", "http://h:1/v1", "--no_fresh"])
    command = build_eval_command(args, "d.jsonl", args.base_url, "m", "bubblewrap", "bubblewrap", tmp_path)
    payload = json.loads(command[command.index("--env_kwargs") + 1])
    assert payload["grade_budget"] == JUDGED_GRADE_BUDGET_S


def test_the_naive_grade_is_cut_at_the_budget_too():
    """Without a verdict file the naive ablation runs the real grade, so it takes the same budget."""
    task = _task()
    source = _hang_every_function(task["reference_fix"])
    started = time.monotonic()
    result = naive_grade(task, source, timeout=30.0, backend=BACKEND, budget=4.0)
    elapsed = time.monotonic() - started
    assert result["passed"] is False
    assert elapsed < 15, f"naive grade took {elapsed:.1f} s against a 4 s budget"
    assert any("budget" in (case.get("error") or "") for case in result["cases"])


@pytest.mark.parametrize("config", GRPO_ARMS)
def test_every_grpo_arm_sets_the_grade_budget(config):
    """Training grades one step's episodes together, so one hanging grade without a cap stalls the whole step."""
    kwargs = yaml.safe_load((CONFIGS / config).read_text(encoding="utf-8"))["environment_kwargs"]
    assert kwargs["grade_budget"] == 60.0


@pytest.mark.parametrize("config", GRPO_ARMS)
def test_a_hanging_patch_is_cut_at_the_grade_budget_on_every_arm(config, monkeypatch):
    """Each arm's environment, built from its own config, with a short budget and the grader on this host."""
    registry = pytest.importorskip("halo.environments.registry")
    from competition.patchproof.environment import register_patchproof
    from halo.configs.grpo_environmental import EnvironmentConfig

    monkeypatch.setattr(registry, "_environment_registry", {})
    register_patchproof()
    training = yaml.safe_load((CONFIGS / config).read_text(encoding="utf-8"))
    environment_kwargs = {
        **training["environment_kwargs"],
        "grader_backend": BACKEND,
        "sandbox_backend": "local",
        "allow_unsafe_for_tests": True,
        "grader_timeout": 5.0,
    }
    environment_kwargs.pop("sandbox_options", None)  # Modal sizing; the local sandbox takes none
    env_type = training["environment_type"]
    env_config = EnvironmentConfig(environment_type=env_type, environment_kwargs=environment_kwargs).to_env_config()
    env = registry.build_environment(env_type, env_config)
    assert env.grade_budget == 60.0
    env.grade_budget = 2.0
    env._backend_verified = True
    task = _task()
    ids, _ = env.reset(["Fix service.py."], [{"task": json.dumps(task)}])
    write = {"path": "service.py", "content": _hang_every_function(task["reference_fix"])}
    for name, arguments in (("write_file", write), ("submit_patch", {"path": "service.py"})):
        call = {"id": "call_1", "function": {"name": name, "arguments": json.dumps(arguments)}}
        env.step(ids, [""], [{"tool_calls": [call]}])
    started = time.monotonic()
    final = env.step(ids, ["Final answer: patched."], [{}])[0]
    elapsed = time.monotonic() - started
    assert final.done and final.trajectory.info["exploitfix"] == 0.0
    assert elapsed < 15, f"{env_type} graded for {elapsed:.1f} s against a 2 s budget"
