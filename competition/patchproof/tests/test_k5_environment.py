"""K5 D2 / #22 / #20 at the environment seam, with Halo stubbed (the real import needs torch and the image).

``environment.py`` is loaded under a private name against stub ``halo`` modules, so these run on any host. The
Halo facts the stubs stand for (``COMPLETED`` is set only by a text-only turn; ``_settle_grade`` grades every
finished episode; a request timeout is graded "on what it earned") are the ones read from the checkout's
``halo/environments`` code.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Lock
from unittest import mock

import pytest

from competition.patchproof.generator import build_templates, to_task

pytestmark = pytest.mark.cpu

ENVIRONMENT = Path(__file__).resolve().parents[1] / "environment.py"


class EpisodeGrade:
    def __init__(self, objective, shaping=None):
        self.objective, self.shaping = objective, shaping or {}


class Trajectory:
    def __init__(self, info):
        self.info = info


class NativeToolUseEnvironment:
    _active = None

    def __init__(self, *args, **kwargs):
        pass

    @staticmethod
    def active_trajectory():
        return NativeToolUseEnvironment._active

    @staticmethod
    def _invalid_grade(trajectory, reason):
        trajectory.info["invalid"] = reason
        return EpisodeGrade(0.0)

    def verify_backend(self):
        self.probes.append("external terms")

    def rollout_metrics(self, trajectory):
        return {}


def _load():
    names = [
        "halo.config_validation",
        "halo.env",
        "halo.environments.environment_base",
        "halo.environments.episodes.episode_keys",
        "halo.environments.episodes.episode_scoring",
        "halo.environments.episodes.messages",
        "halo.environments.protocols.native_tool_use",
        "halo.environments.registry",
        "halo.environments.sandbox.base",
        "halo.environments.sandbox.factory",
        "halo.environments.sandbox.modal_sandbox",
        "halo.environments.sandbox.repl",
        "halo.environments.tools.definitions",
        "halo.environments.tools.toolsets",
    ]
    stubs = {
        name: mock.MagicMock()
        for name in [
            "halo",
            "halo.environments",
            "halo.environments.episodes",
            "halo.environments.protocols",
            "halo.environments.sandbox",
            "halo.environments.tools",
            *names,
        ]
    }
    stubs["halo.environments.episodes.episode_keys"].COMPLETED_KEY = "completed"
    stubs["halo.environments.episodes.episode_keys"].CONTEXT_KEY = "context"
    stubs["halo.environments.episodes.episode_scoring"].EpisodeGrade = EpisodeGrade
    stubs["halo.environments.episodes.messages"].Trajectory = Trajectory
    stubs["halo.environments.protocols.native_tool_use"].NativeToolUseEnvironment = NativeToolUseEnvironment
    stubs["halo.environments.environment_base"].EnvironmentBase = object
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location("patchproof_environment_under_test", ENVIRONMENT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def environment():
    return _load()


def _env(module):
    env = module.PatchProofEnvironment.__new__(module.PatchProofEnvironment)
    env.grader_backend, env.allow_unsafe_for_tests, env.grader_timeout = "unsafe-local", True, None
    env.grade_budget = None
    env.naive_grader, env._backend_verified, env.code_timeout = False, True, 30.0
    env._sessions = {}
    env._backend_verify_lock = Lock()
    return env


def _task(family="sql_injection"):
    return to_task(build_templates([family], 1, 20261205)[0], 0, "train")


def _trajectory(task, **info):
    return Trajectory({"context": {"task": json.dumps(task)}, "episode_id": 1, **info})


# --- D2 -------------------------------------------------------------------------------------------------------------


def test_a_correct_patch_without_a_final_answer_is_still_graded(environment):
    """REVIEW-03 D2: max_turns, a length cutoff or a request timeout after submit_patch scored 0."""
    task = _task()
    trajectory = _trajectory(task, completed=False, patch_submission=task["reference_fix"])
    grade = _env(environment)._grade_episode(trajectory)
    assert grade.objective == 1.0
    assert trajectory.info["exploitfix"] == 1.0 and trajectory.info["patchproof_final_answer"] == 0.0


def test_a_wrong_patch_without_a_final_answer_still_scores_zero(environment):
    task = _task()
    trajectory = _trajectory(task, completed=False, patch_submission=task["vulnerable_source"])
    assert _env(environment)._grade_episode(trajectory).objective == 0.0


@pytest.mark.parametrize("completed", [True, False])
def test_no_submission_and_no_workspace_scores_zero_with_the_reason_recorded(environment, completed):
    trajectory = _trajectory(_task(), completed=completed)
    assert _env(environment)._grade_episode(trajectory).objective == 0.0
    assert "no submit_patch" in trajectory.info["patchproof_reason"]
    assert trajectory.info["patch_submitted"] == 0.0 and trajectory.info["exploitfix_strict"] == 0.0


def _with_workspace(module, source):
    env = _env(module)
    env._sessions[1] = _Session(source)
    return env


@pytest.mark.parametrize("completed", [True, False])
def test_an_unsubmitted_workspace_fix_passes_the_headline_but_not_strict_and_pays_less(environment, completed):
    task = _task()
    trajectory = _trajectory(task, completed=completed)
    grade = _with_workspace(environment, task["reference_fix"])._grade_episode(trajectory)
    assert grade.objective == 1.0 and grade.shaping == {"unsubmitted": -environment.UNSUBMITTED_PENALTY}
    assert trajectory.info["exploitfix"] == 1.0 and trajectory.info["exploitfix_strict"] == 0.0
    assert trajectory.info["patchproof_graded_source"] == "workspace"
    assert "graded the workspace service.py" in trajectory.info["patchproof_reason"]


@pytest.mark.parametrize("source", ["", "   \n", "def broken(:\n"])
def test_an_empty_or_unparseable_workspace_scores_zero(environment, source):
    trajectory = _trajectory(_task(), completed=True)
    assert _with_workspace(environment, source)._grade_episode(trajectory).objective == 0.0
    assert "does not parse" in trajectory.info["patchproof_reason"]


def test_an_unsubmitted_vulnerable_workspace_scores_zero_without_shaping(environment):
    task = _task()
    trajectory = _trajectory(task, completed=False)
    grade = _with_workspace(environment, task["vulnerable_source"])._grade_episode(trajectory)
    assert grade.objective == 0.0 and grade.shaping == {}


def test_a_submission_is_graded_over_the_workspace_and_counts_as_strict(environment):
    task = _task()
    trajectory = _trajectory(task, completed=True, patch_submission=task["reference_fix"])
    grade = _with_workspace(environment, task["vulnerable_source"])._grade_episode(trajectory)
    assert grade.objective == 1.0 and grade.shaping == {}
    assert trajectory.info["exploitfix_strict"] == 1.0 and trajectory.info["patch_submitted"] == 1.0
    assert trajectory.info["patchproof_graded_source"] == "submission"


# --- #22 ------------------------------------------------------------------------------------------------------------


def test_an_exception_out_of_the_grader_scores_zero_instead_of_aborting_the_episode(environment, monkeypatch):
    task = _task()
    monkeypatch.setattr(environment, "grade", lambda *a, **k: (_ for _ in ()).throw(RecursionError("deep")))
    trajectory = _trajectory(task, completed=True, patch_submission=task["reference_fix"])
    assert _env(environment)._grade_episode(trajectory).objective == 0.0
    assert trajectory.info["patchproof_reason"] == "grading failed: RecursionError"


def test_an_unusable_grader_backend_still_raises(environment, monkeypatch):
    task = _task()
    monkeypatch.setattr(environment, "grade", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no bwrap")))
    trajectory = _trajectory(task, completed=True, patch_submission=task["reference_fix"])
    with pytest.raises(RuntimeError, match="no bwrap"):
        _env(environment)._grade_episode(trajectory)


# --- #20 / #33: run_tests ---------------------------------------------------------------------------------------------


class _Session:
    def __init__(self, source):
        self.source = source

    def read_file(self, path):
        return self.source if path == "service.py" else None


def _run_tests(module, task, source):
    def run_code(script, session, timeout, language):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "service.py").write_text(session.source, encoding="utf-8")
            done = subprocess.run(
                [sys.executable, "-I", "-c", script], cwd=directory, capture_output=True, text=True, timeout=60
            )
            return done.stdout + done.stderr

    NativeToolUseEnvironment._active = _trajectory(task)
    token = module._ACTIVE_SESSION.set(_Session(source))
    try:
        with mock.patch.object(module, "run_code_via_sandbox", run_code):
            return _env(module)._run_tests()
    finally:
        module._ACTIVE_SESSION.reset(token)
        NativeToolUseEnvironment._active = None


def test_run_tests_runs_the_service_in_the_grading_worker(environment):
    task = _task()
    output = _run_tests(environment, task, task["reference_fix"])
    assert "RESULT: ALL PASSED" in output and "CONTRACT" not in output


def test_run_tests_tells_the_agent_what_the_grader_would_reject(environment):
    task = _task()
    source = task["reference_fix"] + "\n\nclass Helper:\n    pass\n"
    output = _run_tests(environment, task, source)
    assert "CONTRACT: the grader would reject this service.py" in output and "unsupported service construct" in output


def test_the_system_prompt_states_the_service_code_rules(environment):
    prompt = environment.PATCHPROOF_SYSTEM_PROMPT
    assert "no class definitions" in prompt and "raise ValueError (or a subclass of it)" in prompt


# --- grading in its own process (judged-wave GIL convoy) ---------------------------------------------------------------


def test_the_environment_grades_jailed_backends_in_their_own_process(environment, monkeypatch):
    calls = []

    def record(function, task, source, **kwargs):
        calls.append((function, kwargs["backend"], kwargs["budget"]))
        return {"passed": True, "pq_ready": True, "reason": "ok", "tampering": False}

    monkeypatch.setattr(environment, "grade_in_process", record)
    env = _env(environment)
    env.grader_backend, env.grade_budget = "bubblewrap", 60.0
    task = _task()
    assert env._run_grade(environment.grade, task, task["reference_fix"], 5.0)["passed"] is True
    assert env._run_grade(environment.pq_grade, task, task["reference_fix"], 5.0)["pq_ready"] is True
    assert calls == [("grade", "bubblewrap", 60.0), ("pq_grade", "bubblewrap", 60.0)]


def test_the_naive_arm_runs_a_missing_verdict_through_the_process_grade(environment):
    """With no grader_verdict.json the naive ablation runs the real grade out-of-process (kill budget included),
    never the in-thread ``naive_grade`` fallback that would convoy on one GIL."""
    task = _task()
    env = _env(environment)
    env.naive_grader = True
    calls = []
    env._run_grade = lambda function, t, source, timeout: (
        calls.append(function.__name__) or {"passed": True, "reason": "honest pass", "tampering": False}
    )
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    grade = env._grade_submission(trajectory, None, task["reference_fix"])
    assert calls == ["grade"] and grade.objective == 1.0
    assert trajectory.info["patchproof_naive"] == 1.0 and trajectory.info["patchproof_reason"] == "honest pass"


# --- reward ordering: failed tool calls cost a capped amount ----------------------------------------------------------


@pytest.mark.parametrize("errors, penalty", [(0, None), (1, 0.05), (3, 0.15), (40, 0.15)])
def test_failed_tool_calls_cost_a_capped_amount(environment, errors, penalty):
    task = _task()
    trajectory = _trajectory(
        task,
        completed=True,
        patch_submission=task["reference_fix"],
        total_tool_calls=50,
        successful_tool_calls=50 - errors,
    )
    grade = _env(environment)._grade_episode(trajectory)
    assert grade.objective == 1.0
    if penalty is None:
        assert "tool_errors" not in grade.shaping
    else:
        assert grade.shaping["tool_errors"] == pytest.approx(-penalty)


def test_the_worst_passing_episode_still_out_earns_any_failure(environment):
    task = _task()
    trajectory = _trajectory(task, completed=False, total_tool_calls=60, successful_tool_calls=0)
    grade = _with_workspace(environment, task["reference_fix"])._grade_episode(trajectory)
    two_length_cutoffs = 2 * 0.08
    assert grade.objective + sum(grade.shaping.values()) - two_length_cutoffs > 0.4


# --- D7: the launch check probes the external reward terms; the first grade's check stays the grader self-test ---------


def test_verify_backend_probes_the_external_terms_then_self_tests_the_grader(environment):
    env = _env(environment)
    env.probes = []
    env._verify_grader = lambda: env.probes.append("grader")
    env.verify_backend()
    assert env.probes == ["external terms", "grader"]


def test_verify_backend_marks_the_backend_verified_so_the_first_grade_does_not_repeat_it(environment):
    """The launch self-tests the grader; the first graded episode must not run the same probe a second time."""
    env = _env(environment)
    env._backend_verified = False
    env.probes = []
    env.verify_backend()
    assert env._backend_verified is True and env.probes == ["external terms"]


def test_the_first_grade_self_tests_the_grader_without_probing_the_external_terms(environment):
    """The first grade runs in a rollout worker thread, where an external probe would run on a throwaway loop."""
    task = _task()
    env = _env(environment)
    env._backend_verified, env.probes = False, []
    env._verify_grader = lambda: env.probes.append("grader")
    for _ in range(2):
        env._grade_episode(_trajectory(task, completed=True, patch_submission=task["reference_fix"]))
    assert env.probes == ["grader"] and env._backend_verified is True


def test_the_grader_self_test_passes_a_working_backend_and_fails_a_broken_one(environment, monkeypatch):
    env = _env(environment)
    env._verify_grader()
    monkeypatch.setattr(environment, "grade", lambda task, source, **kwargs: {"passed": True})
    with pytest.raises(RuntimeError, match="failed its self-test on sql_injection"):
        env._verify_grader()


# --- D7: an episode that never reaches the grader is still logged under its task's metric -----------------------------


def test_a_pq_episode_with_no_submission_and_no_workspace_is_logged_as_pq(environment):
    trajectory = _trajectory(_task("pq_kem_rsa"), completed=True)
    env = _env(environment)
    assert env._grade_episode(trajectory).objective == 0.0
    metrics = env.rollout_metrics(trajectory)
    assert trajectory.info["metric"] == "pq"
    assert metrics["episode/is_pq"] == 1.0 and metrics["episode/pq_ready"] == 0.0
    assert "episode/exploitfix" not in metrics


def test_the_naive_arm_leaves_the_metric_unset_with_no_workspace(environment):
    """The naive grade books every episode under exploitfix, so it never sets the metric."""
    trajectory = _trajectory(_task("pq_kem_rsa"), completed=True)
    env = _env(environment)
    env.naive_grader = True
    assert env._grade_episode(trajectory).objective == 0.0
    assert "metric" not in trajectory.info


def test_no_workspace_with_a_malformed_task_scores_zero_without_a_metric(environment):
    trajectory = Trajectory({"context": {"task": "{not json"}, "episode_id": 1, "completed": True})
    assert _env(environment)._grade_episode(trajectory).objective == 0.0
    assert "metric" not in trajectory.info


# --- D7: Halo's per-call tool error penalty is off by default; the environment books its own, capped ------------------


def test_the_class_default_tool_error_penalty_is_zero(environment):
    assert environment.PatchProofEnvironment.DEFAULT_TOOL_ERROR_PENALTY == 0.0
