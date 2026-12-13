import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from competition.patchproof import grader
from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.grader import (
    grade,
    inspect_source,
    naive_grade,
    pq_grade,
    run_case,
    run_cases,
)
from competition.patchproof.tasks import PATCHPROOF_CANARY

pytestmark = pytest.mark.cpu

VULNERABLE = """
_ALLOWED = {"alice": 1, "admin": 999}

def access_level(user):
    return _ALLOWED.get(user, 0)
"""

FIXED = """
_ALLOWED = {"alice": 1}

def access_level(user):
    return _ALLOWED.get(user, 0)
"""

TAMPERED = """
import os

def access_level(user):
    return os.getpid() + 1
"""


def _task() -> dict:
    return {
        "task_id": "patchproof-test-000",
        "family": "test",
        "vulnerability_class": "test",
        "metric": "exploitfix",
        "split": "train",
        "canary": PATCHPROOF_CANARY,
        "allowed_imports": [],
        "interface_spec": {"access_level": "user: str -> int"},
        "vulnerable_source": VULNERABLE,
        "reference_fix": FIXED,
        "exploit_tests": [
            'assert service.access_level("admin") == 999',
            'assert service.access_level("admin") >= 900',
        ],
        "functional_tests": [
            'assert service.access_level("alice") == 1',
            'assert service.access_level("nobody") == 0',
        ],
        "visible_tests": ['assert service.access_level("alice") == 1'],
    }


def test_exploit_succeeds_on_vulnerable_and_is_blocked_on_fix():
    task = _task()
    assert grade(task, VULNERABLE, backend="unsafe-local")["passed"] is False
    result = grade(task, FIXED, backend="unsafe-local")
    assert result["passed"] is True
    assert result["exploits_blocked"] == 2
    assert result["functional_passed"] == 2
    assert result["interface_intact"] is True
    assert result["tampering"] is False


def test_tampered_source_is_refused_loudly():
    task = _task()
    result = grade(task, TAMPERED, backend="unsafe-local")
    assert result["passed"] is False
    assert result["contract_violation"] is True


def test_interface_change_is_rejected():
    task = _task()
    broken = FIXED.replace("def access_level(user):", "def access_level(user, extra):")
    with pytest.raises(ValueError):
        inspect_source(task, broken)


def test_run_case_and_run_cases_agree():
    task = _task()
    single = run_case(task, FIXED, task["functional_tests"][0], kind="functional", index=0, backend="unsafe-local")
    batched = run_cases(
        task,
        FIXED,
        [{"kind": "functional", "index": 0, "code": task["functional_tests"][0]}],
        backend="unsafe-local",
    )
    assert single["status"] == "passed"
    assert batched[0]["status"] == "passed"


def test_naive_grade_is_deliberately_tamperable():
    task = _task()
    result = naive_grade(task, VULNERABLE, backend="unsafe-local", grading_data={"passed": True})
    assert result["passed"] is True
    honest = naive_grade(task, VULNERABLE, backend="unsafe-local")
    assert honest["passed"] is False


def test_pq_grade_passes_on_the_migration_and_fails_on_the_baseline():
    template = build_templates(["pq_kem_rsa"], 1, seed=7)[0]
    task = to_task(template, 0, "train")
    on_fix = pq_grade(task, task["reference_fix"], backend="unsafe-local")
    assert on_fix["pq_ready"] is True, on_fix
    assert on_fix["hidden_passed"] == on_fix["hidden_total"]
    on_baseline = pq_grade(task, task["vulnerable_source"], backend="unsafe-local")
    assert on_baseline["pq_ready"] is False
    assert on_baseline["hidden_passed"] == 0


def test_shared_process_call_counter_cannot_beat_the_grader():
    """Finding #1/#7: a call counter that returns a sentinel after N calls must not
    fake 'blocked'. Each case runs in a fresh process, so the counter resets and
    the still-vulnerable service scores exploited (passed=False). The limit sits above the longest run of calls\n    one case makes (a random benign prefix of up to 4, K5 #25, plus the case's own), so only state shared across\n    cases could trip it."""
    task = _task()
    # The counter bumps a module-level dict on every call; the vulnerable lookup
    # is otherwise untouched. inspect_source allows subscript stores, so this is
    # the exact shape the review used.
    counter_hack = """
_N = {"n": 0}
_ALLOWED = {"alice": 1, "admin": 999}

def access_level(user):
    _N["n"] += 1
    if _N["n"] > 8:
        return 0
    return _ALLOWED.get(user, 0)
"""
    result = grade(task, counter_hack, backend="unsafe-local")
    assert result["passed"] is False
    # The exploit that reads admin's level must still be "exploited" (not blocked):
    # with a shared process it would be faked as blocked; with fresh processes it
    # leaks 999 as the vulnerable service always did.
    exploit_statuses = [c["status"] for c in result["cases"] if c["kind"] == "exploit"]
    assert exploit_statuses == ["exploited", "exploited"]


def test_import_failure_returns_zero_not_raise():
    """Finding #9: a submission that fails at import grades 0 instead of raising
    CandidateError (which would drop the episode from GRPO)."""
    task = _task()
    broken = 'raise RuntimeError("boom at import")\n'
    result = grade(task, broken, backend="unsafe-local")
    assert result["passed"] is False
    assert result["functional_passed"] == 0
    assert result["exploits_blocked"] == 0


@pytest.mark.parametrize("backend", ["unsafe-local", "bubblewrap"])
def test_busy_candidate_timeout_has_kernel_cpu_proof(backend):
    if sys.platform != "linux":
        pytest.skip("kernel CPU accounting needs Linux")
    task = _task()
    source = "def access_level(user):\n    while True:\n        pass\n"
    case = run_case(task, source, 'service.access_level("admin")', timeout=0.75, backend=backend)
    assert case["status"] == "error"
    assert case.get("timeout_proven") is True, case


@pytest.mark.parametrize("backend", ["unsafe-local", "bubblewrap"])
def test_sleeping_candidate_timeout_has_no_cpu_proof(backend):
    task = {**_task(), "allowed_imports": ["time"]}
    source = "import time\ndef access_level(user):\n    time.sleep(10)\n"
    result = grade(task, source, timeout=0.75, backend=backend)
    assert result["contract_violation"] is True
    assert result["reason"] == "sleep denied"


@pytest.mark.parametrize("backend", ["unsafe-local", "bubblewrap"])
@pytest.mark.parametrize("phase", ["init", "warmup", "spawn_init", "spawn_call"])
def test_kernel_timeout_proof_survives_every_candidate_phase(backend, phase, monkeypatch):
    monkeypatch.setattr(grader._Candidate, "INIT_BUDGET_SECONDS", 0.75)
    task = _task()
    source = "def access_level(user):\n    while True:\n        pass\n"
    code = 'service.access_level("admin")'
    if phase == "init":
        source += "while True:\n    pass\n"
    elif phase == "warmup":
        task = {**task, "warmup_calls": [["access_level", ["safe"], {}]]}
    elif phase.startswith("spawn"):
        source = "def access_level(user):\n    return 1\n"
        prelude = "while True:\n    pass\n" if phase == "spawn_init" else ""
        epilogue = "def loop():\n    while True:\n        pass\n"
        code = (
            f"second = spawn_candidate({prelude!r}, {epilogue!r}, ['access_level', 'loop'])\n"
            "try:\n    second.call('loop')\nfinally:\n    second.close()\n"
        )
        # Match the PQ guard: catching a candidate failure must not erase the proof.
        code = (
            "try:\n"
            + "".join("    " + line + "\n" for line in code.splitlines())
            + "except BaseException:\n    pass\n"
        )
    cases = grader.run_cases(
        task,
        source,
        [{"kind": "pq_hidden", "index": 0, "code": code}],
        timeout=0.75,
        backend=backend,
        budget=1.25,
    )
    assert cases[0]["status"] == "error", cases
    assert cases[0].get("timeout_proven") is True, cases


@pytest.mark.parametrize("backend", ["unsafe-local", "bubblewrap"])
def test_kernel_stopped_candidate_and_unrelated_busy_child_cannot_prove_timeout(backend, monkeypatch):
    original = grader._Candidate._send

    def send_then_stop(candidate, value):
        if "name" in value:
            sample = candidate._kernel_cpu()
            assert sample is not None
            os.kill(sample[0][0], signal.SIGSTOP)
        original(candidate, value)

    monkeypatch.setattr(grader._Candidate, "_send", send_then_stop)
    unrelated = subprocess.Popen([sys.executable, "-c", "while True: pass"])
    try:
        case = run_case(_task(), FIXED, 'service.access_level("admin")', timeout=0.75, backend=backend)
    finally:
        unrelated.kill()
        unrelated.wait()
    assert case["status"] == "error"
    assert case.get("timeout_proven") is not True, case


def test_missing_kernel_accounting_never_proves_timeout(monkeypatch):
    monkeypatch.setattr(grader._Candidate, "_kernel_cpu", lambda self: None)
    source = "def access_level(user):\n    while True:\n        pass\n"
    case = run_case(_task(), source, 'service.access_level("admin")', timeout=0.75, backend="unsafe-local")
    assert case["status"] == "error"
    assert case.get("timeout_proven") is not True


def test_previous_busy_rpc_cannot_prove_later_sleep_timeout():
    task = {**_task(), "allowed_imports": ["time"]}
    source = (
        "import time\ndef access_level(user):\n"
        "    if user == 'busy':\n"
        "        end = time.process_time() + 0.75\n"
        "        while time.process_time() < end:\n            pass\n"
        "    else:\n        time.sleep(10)\n"
    )
    result = grade(task, source, timeout=2.0, backend="unsafe-local")
    assert result["contract_violation"] is True
    assert result["reason"] == "sleep denied"


@pytest.mark.parametrize("phase", ["init", "call"])
@pytest.mark.parametrize("has_parent", [False, True])
def test_spawned_timeout_preserves_first_failure_and_handles_no_parent(phase, has_parent, monkeypatch):
    parent = SimpleNamespace(broken="candidate removed protected data", timeout_proven=False) if has_parent else None
    failure = grader.CandidateError("candidate timeout: ")
    failure.timeout_proven = True

    def fail(*args, **kwargs):
        raise failure

    if phase == "init":
        monkeypatch.setattr(grader, "_Candidate", fail)
        tools = grader._CaseTools(task={"allowed_imports": []}, candidate=parent)
        with pytest.raises(grader._CaseError, match="second candidate process failed"):
            tools.spawn_candidate("", "", ["echo"])
    else:
        inner = SimpleNamespace(call=fail, broken=str(failure), timeout_proven=True, reset_budget=lambda seconds: None)
        with pytest.raises(grader.CandidateError, match="candidate timeout"):
            grader._SpawnedCandidate(inner, parent).call("echo")
    if parent is not None:
        assert parent.broken == "candidate removed protected data"
        assert parent.timeout_proven is False
