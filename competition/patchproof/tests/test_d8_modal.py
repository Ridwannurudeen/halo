"""D8: Modal errors fail closed, and public verdict evidence is exact and sanitized."""

import ast
import asyncio
import dataclasses
import json
import logging
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from competition.patchproof import modal_grader_client as client
from competition.patchproof.tests.test_k5_environment import _env, _load, _task, _trajectory, _with_workspace

pytestmark = pytest.mark.cpu


@pytest.fixture(scope="module")
def environment():
    return _load()


@pytest.mark.parametrize("failure", [RuntimeError("transport private detail"), TimeoutError("transport")])
def test_modal_client_exception_stops_instead_of_training_on_zero(environment, monkeypatch, failure):
    monkeypatch.setattr(client, "grade", Mock(side_effect=failure))
    task = _task()
    env = _modal_env(environment)
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    with pytest.raises(RuntimeError, match="invalidated this episode"):
        env._grade_episode(trajectory)
    assert trajectory.info["grader_fault"] == 1


def _modal_env(environment):
    env = _env(environment)
    env.grader_backend = "modal"
    env._grader_faults = deque(maxlen=200)
    env._grader_fault_lock = Lock()
    env._grader_failed = False
    return env


def test_modal_fault_threshold_is_five_percent_of_last_200(environment, monkeypatch):
    task = _task()
    env = _modal_env(environment)
    env._grader_faults.extend([False] * 190 + [True] * 9)
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict("modal error: offline")))
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    with pytest.raises(RuntimeError, match="invalidated this episode"):
        env._grade_episode(trajectory)
    assert trajectory.info["grader_fault"] == 1
    assert len(env._grader_faults) == 200
    with pytest.raises(RuntimeError, match="11/200"):
        env._grade_episode(_trajectory(task, patch_submission=task["reference_fix"]))


def test_model_failure_is_not_a_modal_fault(environment, monkeypatch):
    task = _task()
    env = _modal_env(environment)
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict(client.PUBLIC_FAIL)))
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    assert env._grade_episode(trajectory).objective == 0
    assert trajectory.info["grader_fault"] == 0
    assert list(env._grader_faults) == [False]


def test_modal_preflight_requires_provenance_and_checks_every_task(environment, monkeypatch, tmp_path):
    task = _task()
    dataset = tmp_path / "train.jsonl"
    dataset.write_text(json.dumps({"task": json.dumps(task)}) + "\n", encoding="utf-8")
    env = _modal_env(environment)
    env.grader_ref = "a" * 40
    env.grader_tasks_path = str(dataset)
    probe = Mock()
    monkeypatch.setattr(client, "verify_backend", probe)
    env._verify_grader()
    probe.assert_called_once_with(env.grader_ref, [task])
    env.grader_ref = None
    with pytest.raises(RuntimeError, match="grader_ref and grader_tasks_path"):
        env._verify_grader()


def test_modal_import_is_optional_for_other_backends(monkeypatch):
    with monkeypatch.context() as patched:
        patched.setitem(sys.modules, "competition.patchproof.modal_grader_client", None)
        _load()


@pytest.mark.parametrize("submitted", [True, False])
def test_exact_source_and_public_sorted_cases_are_recorded(environment, monkeypatch, submitted):
    task = _task()
    trajectory = _trajectory(task, **({"patch_submission": task["reference_fix"]} if submitted else {}))
    env = _with_workspace(environment, task["reference_fix"])
    result = {
        "passed": True,
        "reason": "ok",
        "cases": [
            {"kind": "functional", "index": 1, "status": "passed", "code": "hidden", "error": "private"},
            {"kind": "exploit", "index": 0, "status": "blocked", "code": "hidden"},
        ],
    }
    monkeypatch.setattr(env, "_run_grade", Mock(return_value=result))
    assert env._grade_episode(trajectory).objective == 1
    assert trajectory.info["graded_patch_source"] == task["reference_fix"]
    assert trajectory.info["patchproof_graded_source"] == ("submission" if submitted else "workspace")
    assert trajectory.info["patchproof_grade_stage"] == "cases_run"
    assert trajectory.info["patchproof_cases"] == [
        {"kind": "exploit", "index": 0, "status": "blocked"},
        {"kind": "functional", "index": 1, "status": "passed"},
    ]


def test_invalid_workspace_has_null_graded_source(environment):
    trajectory = _trajectory(_task())
    assert _with_workspace(environment, "def broken(:")._grade_episode(trajectory).objective == 0
    assert trajectory.info["graded_patch_source"] is None
    assert trajectory.info["patchproof_graded_source"] is None
    assert trajectory.info["patchproof_grade_stage"] == "workspace_missing_or_invalid"


@pytest.mark.parametrize(
    "flag,stage",
    [
        ("contract_violation", "contract_violation"),
        ("tampering", "protected_data_tampering"),
        ("unsafe_execution", "unsafe_execution"),
    ],
)
def test_rejection_stage_has_no_private_case_fields(environment, monkeypatch, flag, stage):
    task = _task()
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    env = _env(environment)
    env.allow_unsafe_for_tests = False
    monkeypatch.setattr(
        env, "_run_grade", Mock(return_value={"passed": False, "reason": "private", flag: True, "cases": []})
    )
    assert env._grade_episode(trajectory).objective == 0
    assert trajectory.info["patchproof_grade_stage"] == stage
    assert trajectory.info["patchproof_cases"] == []


def test_client_transport_failure_is_zero_and_cancels(monkeypatch):
    call = Mock()
    call.get.side_effect = TimeoutError("private")
    function = Mock()
    function.spawn.return_value = call
    modal = Mock()
    modal.Function.from_name.return_value = function

    modal.exception = SimpleNamespace(
        ConnectionError=ConnectionError,
        ServiceError=ConnectionError,
        TimeoutError=TimeoutError,
        FunctionTimeoutError=type("FunctionTimeoutError", (Exception,), {}),
    )
    monkeypatch.setattr(client, "modal", modal)
    result = client.grade({"task_id": "one"}, "patch", budget=60)
    assert not result["passed"] and not result["pq_ready"]
    assert result["reason"] == "modal error: TimeoutError"
    assert call.get.call_count == 2
    call.get.assert_called_with(timeout=190.0)
    assert call.cancel.call_count == 2


def test_client_selftest_transport_failure_raises(monkeypatch):
    task = {"task_id": "one", "split": "train"}
    function = Mock()
    function.spawn.return_value.get.return_value = {"ref": "a" * 40, "tasks": {"one": client.task_hash(task)}}
    monkeypatch.setattr(
        client, "modal", SimpleNamespace(Function=SimpleNamespace(from_name=Mock(return_value=function)))
    )
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict("modal error: offline")))
    with pytest.raises(RuntimeError, match="self-test"):
        client.verify_backend("a" * 40, [task])


def test_client_preserves_only_public_case_evidence():
    result = client.public_verdict(
        {
            "passed": True,
            "reason": "private",
            "tampering": False,
            "unsafe_execution": False,
            "contract_violation": False,
            "cases": [{"kind": "functional", "index": 0, "status": "passed", "code": "hidden", "error": "secret"}],
        }
    )
    assert result["cases"] == [{"kind": "functional", "index": 0, "status": "passed"}]
    assert result["contract_violation"] is False
    assert result["reason"] == client.PUBLIC_PASS


@pytest.mark.parametrize(
    "extra",
    [
        {"contract_violation": "false"},
        {"cases": None},
        {"cases": [{"kind": "exploit", "index": True, "status": "blocked"}]},
        {"cases": [{"kind": "exploit", "index": 0, "status": "invented"}]},
    ],
)
def test_client_rejects_malformed_optional_verdict_evidence(extra):
    with pytest.raises(ValueError):
        client.public_verdict({"passed": True, "reason": "ok", "tampering": False, "unsafe_execution": False, **extra})


def test_client_contract_rejection_cannot_pass():
    result = client.public_verdict(
        {
            "passed": True,
            "reason": "private",
            "tampering": False,
            "unsafe_execution": False,
            "contract_violation": True,
        }
    )
    assert not result["passed"] and not result["pq_ready"]


@pytest.mark.parametrize("mismatch", ["ref", "content", "missing"])
def test_vendor_preflight_rejects_stale_catalog(monkeypatch, mismatch):
    task = {"task_id": "one", "split": "train", "source": "original"}
    function = Mock()
    function.spawn.return_value.get.return_value = {
        "ref": "b" * 40 if mismatch == "ref" else "a" * 40,
        "tasks": {} if mismatch == "missing" else {"one": client.task_hash(task)},
    }
    monkeypatch.setattr(
        client, "modal", SimpleNamespace(Function=SimpleNamespace(from_name=Mock(return_value=function)))
    )
    probe = Mock()
    monkeypatch.setattr(client, "grade", probe)
    with pytest.raises(RuntimeError, match="ref/catalog"):
        client.verify_backend("a" * 40, [{**task, "source": "changed"}] if mismatch == "content" else [task])
    probe.assert_not_called()


def test_h200_masks_one_invalid_grader_episode_and_stops_on_an_outage():
    root = Path(__file__).resolve().parents[3]
    config = (
        root / "competition/patchproof/configs/grpo-environmental-gptoss-20b-patchproof-lora-h200.yaml"
    ).read_text()
    assert "grader_backend: modal" in config
    assert "episode_error_rate_limit: 0.1" in config
    assert "episode_error_round_limit: 1" in config
    module = ast.parse((root / "halo/trainers/grpo/environmental/rollout_metrics.py").read_text())
    owner = next(node for node in module.body if isinstance(node, ast.ClassDef))
    method = next(
        node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == "_track_episode_error_round"
    )
    namespace = {
        "RolloutResult": object,
        "is_global_main_process": lambda: True,
        "logger": logging.getLogger(__name__),
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), "rollout_metrics.py", "exec"), namespace)
    trainer = SimpleNamespace(
        async_config=SimpleNamespace(
            episode_error_rate_limit=0.1, episode_error_round_limit=1, request_timeout=1200, rollout_max_tokens=12288
        ),
        _episode_error_rounds=0,
    )
    fault = [SimpleNamespace(error="Modal grader fault")]
    namespace["_track_episode_error_round"](trainer, 1 / 64, fault)  # one masked episode: the run trains on
    with pytest.raises(RuntimeError, match="train round.*errored"):
        namespace["_track_episode_error_round"](trainer, 7 / 64, fault * 7)


def test_modal_episode_never_runs_remote_preflight(environment, monkeypatch):
    task = _task()
    env = _modal_env(environment)
    env._backend_verified = False
    monkeypatch.setattr(env, "_verify_grader", Mock(side_effect=AssertionError("episode preflight")))
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict(client.PUBLIC_FAIL)))
    with pytest.raises(RuntimeError, match="preflight"):
        env._grade_episode(_trajectory(task, patch_submission=task["reference_fix"]))
    env._verify_grader.assert_not_called()
    client.grade.assert_not_called()


def test_first_fault_does_not_latch_before_twenty_grades(environment, monkeypatch):
    env = _modal_env(environment)
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict("modal error: offline")))
    task = _task()
    with pytest.raises(RuntimeError, match="invalidated this episode") as caught:
        env._grade_episode(_trajectory(task, patch_submission=task["reference_fix"]))
    assert not env._grader_failed
    assert caught.value.rollout_metrics == {"episode/grader_fault": 1.0}


def test_twentieth_grade_latches_and_fault_metric_survives(environment, monkeypatch):
    env = _modal_env(environment)
    env._grader_faults.extend([False] * 18 + [True])
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict("modal error: offline")))
    task = _task()
    with pytest.raises(RuntimeError, match="2/20") as caught:
        env._grade_episode(_trajectory(task, patch_submission=task["reference_fix"]))
    assert env._grader_failed
    assert caught.value.rollout_metrics == {"episode/grader_fault": 1.0}


def test_explicit_candidate_timeout_verdict_is_trainable_zero(environment, monkeypatch):
    task = _task()
    env = _modal_env(environment)
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict(client.CANDIDATE_TIMEOUT)))
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    assert env._grade_episode(trajectory).objective == 0
    assert "grader_fault" not in trajectory.info
    assert env.rollout_metrics(trajectory)["episode/candidate_timeout"] == 1.0


@pytest.mark.parametrize("attestation", [None, "b" * 40, "a" * 40])
def test_actor_trusts_only_matching_launcher_attestation(environment, monkeypatch, attestation):
    env = environment.PatchProofEnvironment(
        grader_backend="modal",
        grader_ref="a" * 40,
        grader_preverified_ref=attestation,
        grader_tasks_path="/inputs/dataset.jsonl",
        sandbox=SimpleNamespace(isolated=True),
    )
    assert env._backend_verified is (attestation == "a" * 40)
    monkeypatch.setattr(env, "_verify_grader", Mock(side_effect=AssertionError("actor probe")))
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict(client.PUBLIC_FAIL)))
    task = _task()
    if attestation == "a" * 40:
        for _ in range(128):
            assert env._grade_episode(_trajectory(task, patch_submission=task["reference_fix"])).objective == 0
    else:
        with pytest.raises(RuntimeError, match="launcher preflight"):
            env._grade_episode(_trajectory(task, patch_submission=task["reference_fix"]))
    env._verify_grader.assert_not_called()


def test_actor_error_result_preserves_grader_fault_metric(environment, monkeypatch, caplog):
    task = _task()
    env = _modal_env(environment)
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict("modal error: offline")))
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError) as caught:
        env._grade_episode(_trajectory(task, patch_submission=task["reference_fix"]))
    assert "episode/grader_fault=1" in caplog.text
    root = Path(__file__).resolve().parents[3]
    tree = ast.parse((root / "halo/environments/rollouts/ray_actors.py").read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "EnvironmentActor")
    method = next(node for node in owner.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "run_episode")
    namespace = {"Any": object, "RolloutConfig": object, "RolloutResult": object}
    # Reuse the real RolloutResult contract without importing Ray or a GPU runtime.
    loop = ast.parse((root / "halo/environments/rollouts/episode_loop.py").read_text())
    result_type = next(node for node in loop.body if isinstance(node, ast.ClassDef) and node.name == "RolloutResult")
    namespace.update(
        dataclass=dataclasses.dataclass,
        field=dataclasses.field,
        Trajectory=SimpleNamespace,
        EPISODE_ERROR_KEY="episode_error",
        time=time,
        _SyncExpiries=lambda: SimpleNamespace(count=0),
        logger=logging.getLogger(__name__),
        describe_exception=lambda error: str(error),
    )
    exec(compile(ast.Module(body=[result_type, method], type_ignores=[]), "actor-contract", "exec"), namespace)
    actor = SimpleNamespace(actor_id=0, _play_episode=AsyncMock(side_effect=caught.value))
    result = asyncio.run(namespace["run_episode"](actor, "prompt", None, "http://unused", None))
    assert result.error and not result.counts_toward_baseline
    assert result.metrics == {"episode/grader_fault": 1.0}


@pytest.mark.parametrize("faults,total,latched", [(19, 19, False), (1, 20, False), (2, 20, True)])
def test_fault_latch_minimum_and_boundary(environment, faults, total, latched):
    env = _modal_env(environment)
    env._grader_faults.extend([True] * (faults - 1) + [False] * (total - faults))
    with pytest.raises(RuntimeError):
        env._record_verdict(_trajectory(_task()), client.failure_verdict("modal error: offline"))
    assert env._grader_failed is latched


def test_unknown_task_family_is_refused():
    from competition.patchproof.split import split_for_family  # noqa: PLC0415

    with pytest.raises(ValueError, match="unknown task family"):
        split_for_family("sql_injectoin")


@pytest.mark.parametrize("reason", [client.CANDIDATE_TOO_LARGE, client.CANDIDATE_TIMEOUT])
def test_policy_rejections_do_not_dilute_or_evict_health_faults(environment, monkeypatch, reason):
    env = _modal_env(environment)
    env._grader_faults.extend([True] + [False] * 18)
    before = list(env._grader_faults)
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict(reason)))
    task = _task()
    for _ in range(200):
        trajectory = _trajectory(task, patch_submission=task["reference_fix"])
        assert env._grade_episode(trajectory).objective == 0
        assert env.rollout_metrics(trajectory)["episode/candidate_timeout"] == float(
            reason == client.CANDIDATE_TIMEOUT
        )
        assert env.rollout_metrics(trajectory)["episode/policy_oversize"] == float(
            reason == client.CANDIDATE_TOO_LARGE
        )
    assert list(env._grader_faults) == before
    monkeypatch.setattr(client, "grade", Mock(return_value=client.failure_verdict("modal error: offline")))
    with pytest.raises(RuntimeError, match="2/20"):
        env._grade_episode(_trajectory(task, patch_submission=task["reference_fix"]))
    assert env._grader_failed


def test_real_oversize_client_never_contacts_modal(environment, monkeypatch):
    lookup = Mock(side_effect=AssertionError("oversize must not contact Modal"))
    monkeypatch.setattr(client, "modal", SimpleNamespace(Function=SimpleNamespace(from_name=lookup)))
    env = _modal_env(environment)
    trajectory = _trajectory(_task(), patch_submission="x" * (256 * 1024 + 1))
    assert env._grade_episode(trajectory).objective == 0
    assert env.rollout_metrics(trajectory)["episode/policy_oversize"] == 1.0
    assert not env._grader_faults
    assert "episode/grader_fault" not in env.rollout_metrics(trajectory)
    lookup.assert_not_called()


def test_function_timeout_real_client_invalidates_episode(environment, monkeypatch):
    class FunctionTimeoutError(Exception):
        pass

    call = Mock()
    call.get.side_effect = FunctionTimeoutError("private")
    function = Mock()
    function.spawn.return_value = call
    monkeypatch.setattr(
        client,
        "modal",
        SimpleNamespace(
            Function=SimpleNamespace(from_name=Mock(return_value=function)),
            exception=SimpleNamespace(
                ConnectionError=ConnectionError,
                ServiceError=ConnectionError,
                TimeoutError=TimeoutError,
                FunctionTimeoutError=FunctionTimeoutError,
            ),
        ),
    )
    env = _modal_env(environment)
    task = _task()
    with pytest.raises(RuntimeError, match="invalidated this episode") as caught:
        env._grade_episode(_trajectory(task, patch_submission=task["reference_fix"]))
    assert caught.value.rollout_metrics["episode/grader_fault"] == 1.0
    assert list(env._grader_faults) == [True]
    assert function.spawn.call_count == 1
    call.cancel.assert_not_called()


def test_fatal_round_records_and_logs_grader_fault_before_raise(caplog):
    root = Path(__file__).resolve().parents[3]
    tree = ast.parse((root / "halo/trainers/grpo/environmental/rollout_metrics.py").read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    methods = [
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name in ("_log_rollout_metrics", "_track_episode_error_round")
    ]
    world = {
        "async/total_rollouts": 1,
        "async/total_rollout_latency": 0,
        "async/total_generation_tokens": 0,
        "episode/truncation_rate": 0,
        "episode/error_rate": 1.0,
        "episode/grader_fault": 1.0,
    }
    namespace = {
        "RolloutResult": object,
        "WorldMetrics": lambda: SimpleNamespace(flush=lambda: world),
        "logger": logging.getLogger(__name__),
        "is_global_main_process": lambda: True,
    }
    exec(compile(ast.Module(body=methods, type_ignores=[]), "rollout-metrics", "exec"), namespace)
    trainer = SimpleNamespace(
        async_config=SimpleNamespace(
            episode_error_rate_limit=0.0, episode_error_round_limit=1, request_timeout=1200, rollout_max_tokens=12288
        ),
        _episode_error_rounds=0,
        _total_rollouts=0,
        _total_rollout_latency=0,
        _total_generation_tokens=0,
        _metrics={"train": defaultdict(list)},
        _sound_truncation_alarm=Mock(),
        _record_episode=Mock(),
    )
    trainer._track_episode_error_round = lambda *args, **kwargs: namespace["_track_episode_error_round"](
        trainer, *args, **kwargs
    )
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="episode/grader_fault=1"):
        namespace["_log_rollout_metrics"](trainer, [SimpleNamespace(error="grader down")], "train", [[]])
    assert trainer._metrics["train"]["episode/grader_fault"] == [1.0]
    assert "episode/grader_fault=1" in caplog.text


def test_rank_zero_probe_runs_despite_launcher_attestation(environment, monkeypatch):
    env = _modal_env(environment)
    env.probes = []
    probe = Mock()
    monkeypatch.setattr(env, "_verify_grader", probe)
    env.verify_backend()
    probe.assert_called_once()
    assert env._backend_verified


@pytest.mark.parametrize("phase", ["startup", "call"])
@pytest.mark.parametrize("message", ["candidate timeout: private", "grade time budget exhausted"])
def test_secondary_deadline_survives_pq_guard(monkeypatch, phase, message):
    from competition.patchproof import grader  # noqa: PLC0415
    from competition.patchproof.generator import _pq_guard  # noqa: PLC0415

    primary = SimpleNamespace(
        broken=None, timeout_proven=False, infra_fault=None, setup_retries=0, close=Mock(), reset_budget=Mock()
    )
    secondary = SimpleNamespace(
        broken=None,
        timeout_proven=False,
        setup_retries=0,
        close=Mock(),
        reset_budget=Mock(),
        _send=Mock(),
        _reply=Mock(side_effect=grader.CandidateError(message)),
    )
    candidate_type = grader._Candidate
    secondary.call = lambda *args: candidate_type.call(secondary, *args)
    factory = Mock(side_effect=[primary, grader.CandidateError(message) if phase == "startup" else secondary])
    monkeypatch.setattr(grader, "_Candidate", factory)
    task = _task()
    task["warmup_calls"] = []
    code = _pq_guard('second = spawn_candidate("", "", ["echo"])\nsecond.call("echo", "safe")')
    outcome = grader.run_case(task, task["reference_fix"], code, kind="pq_hidden", backend="unsafe-local")
    assert outcome["status"] == "error"
    assert outcome["error"] == message


@pytest.mark.parametrize("reason", [client.CANDIDATE_TOO_LARGE, client.CANDIDATE_TIMEOUT])
def test_concurrent_latch_policy_rejection_has_no_fault_metric(environment, monkeypatch, caplog, reason):
    env = _modal_env(environment)
    env._grader_faults.extend([True, True] + [False] * 18)
    before = list(env._grader_faults)

    def latch_during_grade(*args, **kwargs):
        env._grader_failed = True
        return client.failure_verdict(reason)

    monkeypatch.setattr(client, "grade", latch_during_grade)
    task = _task()
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="fault rate") as caught:
        env._grade_episode(trajectory)
    assert caught.value.rollout_metrics == {}
    assert "grader_fault" not in trajectory.info
    assert "episode/grader_fault" not in env.rollout_metrics(trajectory)
    assert "episode/grader_fault=0" not in caplog.text
    assert list(env._grader_faults) == before


def test_unproven_timeout_invalidates_episode(environment, monkeypatch):
    env = _modal_env(environment)
    monkeypatch.setattr(
        client, "grade", Mock(return_value=client.failure_verdict("modal error: unproven candidate timeout"))
    )
    task = _task()
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    with pytest.raises(RuntimeError, match="invalidated this episode") as caught:
        env._grade_episode(trajectory)
    assert caught.value.rollout_metrics == {"episode/grader_fault": 1.0}
    assert trajectory.info["grader_fault"] == 1
    assert env.rollout_metrics(trajectory)["episode/candidate_timeout"] == 0.0


@pytest.mark.parametrize("busy", [True, False])
def test_local_kernel_timeout_proof_controls_episode_fault(environment, busy):
    from competition.patchproof.tests.test_grader import _task as simple_task  # noqa: PLC0415

    task = simple_task()
    task["allowed_imports"] = ["time"]
    source = "import time\ndef access_level(user):\n" + (
        "    while True:\n        pass\n" if busy else "    time.sleep(10)\n"
    )
    env = _env(environment)
    env.grader_backend = "bubblewrap"
    env.allow_unsafe_for_tests = False
    env.grader_timeout = 0.75
    env.grade_budget = 1.5
    trajectory = _trajectory(task, patch_submission=source)
    if busy:
        assert env._grade_episode(trajectory).objective == 0.0
        assert "grader_fault" not in trajectory.info
        assert env.rollout_metrics(trajectory)["episode/candidate_timeout"] == 1.0
    else:
        assert env._grade_episode(trajectory).objective == 0.0
        assert trajectory.info["grader_fault"] == 0
        assert trajectory.info["patchproof_grade_stage"] == "contract_violation"
        assert env.rollout_metrics(trajectory)["episode/candidate_timeout"] == 0.0


def test_local_grade_process_failure_invalidates_episode(environment, monkeypatch):
    from competition.patchproof.grader import GradeProcessError  # noqa: PLC0415

    env = _env(environment)
    env.grader_backend = "bubblewrap"
    monkeypatch.setattr(environment, "grade_in_process", Mock(side_effect=GradeProcessError("private")))
    task = _task()
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    with pytest.raises(RuntimeError, match="Local grader fault") as caught:
        env._grade_episode(trajectory)
    assert caught.value.rollout_metrics == {"episode/grader_fault": 1.0}
    assert "private" not in str(caught.value)


@pytest.mark.parametrize(
    "infra_error", ["candidate timeout: private", "candidate exited or exceeded output limit (1): bwrap: private"]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_local_infrastructure_fault_wins_over_proven_hang(environment, monkeypatch, infra_error, reverse):
    env = _env(environment)
    env.grader_backend = "bubblewrap"
    cases = [
        {"kind": "functional", "index": 0, "status": "error", "error": "candidate timeout:", "timeout_proven": True},
        {
            "kind": "functional",
            "index": 1,
            "status": "error",
            "error": infra_error,
            **({"infra_fault": "bubblewrap failed"} if "bwrap:" in infra_error else {}),
        },
    ]
    monkeypatch.setattr(
        env,
        "_run_grade",
        Mock(return_value={"passed": False, "reason": "failed", "cases": cases[::-1] if reverse else cases}),
    )
    task = _task()
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    with pytest.raises(RuntimeError, match="Local grader fault") as caught:
        env._grade_episode(trajectory)
    assert caught.value.rollout_metrics == {"episode/grader_fault": 1.0}
    assert trajectory.info["candidate_timeout"] == 0
    assert "private" not in str(caught.value)


def test_local_candidate_rejection_cannot_forge_bubblewrap_fault(environment, monkeypatch):
    env = _env(environment)
    env.grader_backend = "bubblewrap"
    case = {
        "kind": "functional",
        "index": 0,
        "status": "error",
        "error": ("warm-up call rejected or failed: candidate rejected the call with ValueError: bwrap: private"),
    }
    monkeypatch.setattr(env, "_run_grade", Mock(return_value={"passed": False, "reason": "failed", "cases": [case]}))
    task = _task()
    trajectory = _trajectory(task, patch_submission=task["reference_fix"])
    assert env._grade_episode(trajectory).objective == 0.0
    assert trajectory.info["grader_fault"] == 0


def test_local_oversize_policy_is_excluded_from_health_rate(environment):
    env = _env(environment)
    env.grader_backend = "bubblewrap"
    trajectory = _trajectory(_task(), patch_submission="x" * (256 * 1024 + 1))
    assert env._grade_episode(trajectory).objective == 0
    assert trajectory.info["policy_oversize"] == 1
    assert "grader_fault" not in trajectory.info
    assert "episode/grader_fault" not in env.rollout_metrics(trajectory)


def test_local_fault_preserves_tampering_and_public_case_evidence(environment, monkeypatch):
    env = _env(environment)
    env.grader_backend = "bubblewrap"
    case = {"kind": "functional", "index": 0, "status": "error", "error": "candidate timeout:"}
    monkeypatch.setattr(
        env, "_run_grade", Mock(return_value={"passed": False, "tampering": True, "reason": "failed", "cases": [case]})
    )
    trajectory = _trajectory(_task(), patch_submission=_task()["reference_fix"])
    with pytest.raises(RuntimeError, match="Local grader fault"):
        env._grade_episode(trajectory)
    assert trajectory.info["tampering"] == 1
    assert trajectory.info["patchproof_grade_stage"] == "protected_data_tampering"
    assert trajectory.info["patchproof_cases"] == [{"kind": "functional", "index": 0, "status": "error"}]
