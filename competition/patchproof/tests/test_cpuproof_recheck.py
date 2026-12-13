import io
import json
import queue
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from competition.patchproof import grader

pytestmark = pytest.mark.cpu

SOURCE = "def echo(value):\n    return value\n"
TASK = {"allowed_imports": [], "vulnerable_source": SOURCE}
IDENTITY = (123, "started")


@pytest.fixture(autouse=True)
def native_cpu_proof(monkeypatch):
    monkeypatch.setattr(grader, "_cpu_proof_allowed", lambda: True)


def _candidate(cpu=0.9, elapsed=1.0):
    candidate = object.__new__(grader._Candidate)
    candidate.deadline = 1.0
    candidate.replies = SimpleNamespace(get=lambda **kwargs: _empty())
    candidate._cpu_started = 0.0
    candidate._cpu_baseline = (IDENTITY, 0.0)
    candidate._candidate_cpu_baseline = (IDENTITY, 0.0)
    candidate._candidate_cpu_cached = 0.0
    candidate._closed = False
    candidate._imports_done = True
    candidate._budget_cpu_origin = 0.0
    candidate._budget_origin_seconds = elapsed
    candidate._kernel_cpu = lambda: (IDENTITY, cpu)
    candidate._stderr_tail = lambda: ""
    return candidate


def _empty():
    raise queue.Empty


@pytest.mark.parametrize("sample", [None, ((456, "different"), 1.5)])
def test_poc_b_missing_fresh_reset_baseline_cannot_spend_prior_cpu(monkeypatch, sample):
    candidate = _candidate(cpu=1.94, elapsed=1.5)
    candidate._kernel_cpu = lambda: sample
    monkeypatch.setattr(grader.time, "monotonic", lambda: 0.0)
    candidate.reset_budget(1.5)
    candidate._kernel_cpu = lambda: (IDENTITY, 1.94)
    candidate._cpu_baseline = (IDENTITY, 1.5)
    candidate._cpu_started = 1.05
    monkeypatch.setattr(grader.time, "monotonic", lambda: 1.5)
    with pytest.raises(grader.CandidateError) as failure:
        candidate._reply()
    assert not failure.value.timeout_proven
    assert candidate._budget_cpu_origin is None


def test_refreshed_window_with_fresh_kernel_origin_still_proves_busy_hang(monkeypatch):
    candidate = _candidate(cpu=1.5)
    monkeypatch.setattr(grader.time, "monotonic", lambda: 0.0)
    candidate.reset_budget(1.0)
    candidate._cpu_baseline = (IDENTITY, 1.5)
    candidate._kernel_cpu = lambda: (IDENTITY, 2.4)
    monkeypatch.setattr(grader.time, "monotonic", lambda: 1.0)
    with pytest.raises(grader.CandidateError) as failure:
        candidate._reply()
    assert failure.value.timeout_proven


@pytest.mark.parametrize("phase", [0, 1, 2])
@pytest.mark.parametrize("proven", [False, True])
def test_poc_a_grade_expiry_in_startup_kills_without_reclassification(monkeypatch, phase, proven):
    events = []
    process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(), stderr=io.BytesIO())
    process.kill = lambda: events.append("kill")
    process.wait = lambda **kwargs: events.append(("wait", kwargs, "kill" in events))
    process.poll = lambda: None
    thread = SimpleNamespace(start=lambda: None, join=lambda **kwargs: events.append(("join", kwargs)))
    monkeypatch.setattr(grader.subprocess, "Popen", lambda *args, **kwargs: process)
    monkeypatch.setattr(grader.threading, "Thread", lambda *args, **kwargs: thread)
    monkeypatch.setattr(grader._Candidate, "_kernel_cpu", lambda self: None)
    replies = iter([{"worker_started": True}, {"request_ready": True}, {"imports_done": True}])
    failure = grader.CandidateError("grade time budget exhausted")
    failure.timeout_proven = proven
    calls = []

    def reply(candidate):
        calls.append(1)
        if len(calls) == phase + 1:
            raise failure
        return next(replies)

    monkeypatch.setattr(grader._Candidate, "_reply", reply)
    with pytest.raises(grader.CandidateError) as caught:
        grader._Candidate(TASK, SOURCE, ["echo"], 1, "unsafe-local")
    assert caught.value is failure
    assert failure.infra_fault is None
    assert not failure.setup_fault
    assert failure.timeout_proven is proven
    assert not any(event[0] == "wait" and not event[2] for event in events if isinstance(event, tuple))
    assert "kill" in events


def test_poc_c_deadline_crossing_during_accounting_uses_one_decision(monkeypatch):
    candidate = _candidate()
    reads = []

    def clock():
        reads.append(1)
        return 1.0 if len(reads) <= 3 else 2.0

    monkeypatch.setattr(grader.time, "monotonic", clock)
    token = grader._GRADE_DEADLINE.set(1.5)
    try:
        with pytest.raises(grader.CandidateError) as failure:
            candidate._reply()
        assert str(failure.value).startswith("candidate timeout:")
        assert failure.value.timeout_proven
    finally:
        grader._GRADE_DEADLINE.reset(token)


@pytest.mark.parametrize("cpu,elapsed,proven", [(0.0, 0.4, False), (0.35, 0.4, True), (0.0, 0.02, True)])
def test_poc_d_grade_cpu_does_not_hide_starvation_of_final_rpc(monkeypatch, cpu, elapsed, proven):
    class Ledger(list):
        budget = 2.1

    candidate = _candidate(cpu=cpu)
    candidate._cpu_started = 2.1 - elapsed
    ledger = Ledger([SimpleNamespace(_candidate_cpu=lambda: 1.7), candidate])
    monkeypatch.setattr(grader.time, "monotonic", lambda: 2.1)
    deadline = grader._GRADE_DEADLINE.set(2.1)
    accounting = grader._GRADE_CPU.set(ledger)
    try:
        with pytest.raises(grader.CandidateError) as failure:
            candidate._reply()
        assert str(failure.value) == "grade time budget exhausted"
        assert failure.value.timeout_proven is proven
    finally:
        grader._GRADE_DEADLINE.reset(deadline)
        grader._GRADE_CPU.reset(accounting)


def test_poc_d_run_cases_cannot_reprove_an_unproven_mid_rpc_timeout(monkeypatch):
    def timed_out(*args):
        grader._GRADE_CPU.get().append(SimpleNamespace(_candidate_cpu=lambda: 1.7))
        return {
            "kind": "functional",
            "index": 0,
            "status": "error",
            "error": "grade time budget exhausted",
        }

    monkeypatch.setattr(grader, "_run_case_fresh", timed_out)
    cases = [{"kind": "functional", "index": 0, "code": "service.echo(1)"}]
    result = grader.run_cases(TASK, SOURCE, cases, budget=2.1)
    assert result[0].get("timeout_proven") is not True


@pytest.mark.parametrize("fault", ["bubblewrap failed", "worker startup failed", None])
def test_poc_e_spawn_startup_preserves_fault_with_already_broken_parent(monkeypatch, fault):
    parent = SimpleNamespace(
        broken="candidate removed protected data",
        timeout_proven=True,
        infra_fault=None,
        setup_retries=0,
    )
    failure = grader.CandidateError("grade time budget exhausted" if fault is None else "candidate exited")
    failure.infra_fault = fault

    def failed(*args, **kwargs):
        raise failure

    monkeypatch.setattr(grader, "_Candidate", failed)
    with pytest.raises(grader._CaseError):
        grader._CaseTools(TASK, parent, SOURCE).spawn_candidate("", "", ["echo"])
    assert parent.infra_fault == fault
    if fault is None:
        assert not parent.timeout_proven
        assert parent.broken.startswith("grade time budget exhausted")
        assert "protected data" in parent.broken


def test_poc_e_spawned_call_unproven_timeout_overrides_prior_proof():
    parent = SimpleNamespace(broken="candidate removed protected data", timeout_proven=True, infra_fault=None)
    failure = grader.CandidateError("candidate timeout: no CPU")

    def failed(*args):
        raise failure

    inner = SimpleNamespace(
        reset_budget=lambda seconds: None,
        call=failed,
        broken=str(failure),
        timeout_proven=False,
    )
    with pytest.raises(grader.CandidateError):
        grader._SpawnedCandidate(inner, parent).call("echo", 1)
    assert not parent.timeout_proven
    assert parent.broken.startswith("candidate timeout:")
    assert "protected data" in parent.broken


def test_concurrent_grade_processes_receive_distinct_cpu_slots(monkeypatch):
    slots = queue.Queue()
    slots.put(3)
    slots.put(7)
    monkeypatch.setattr(grader, "_GRADE_SLOTS", slots)
    barrier = threading.Barrier(2)
    requests = []

    def run(*args, **kwargs):
        request = json.loads(kwargs["input"])
        requests.append(request)
        barrier.wait(timeout=5)
        return SimpleNamespace(returncode=0, stdout='{"result": true}', stderr="")

    monkeypatch.setattr(grader.subprocess, "run", run)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(grader.grade_in_process, "grade", TASK, SOURCE) for _ in range(2)]
        assert all(future.result(timeout=10) for future in futures)
    assert all("cpu" in request for request in requests)
    assert len({request["cpu"] for request in requests}) == 2


def test_grade_process_cpu_slot_released_after_launch_failure(monkeypatch):
    slots = queue.Queue()
    slots.put(7)
    monkeypatch.setattr(grader, "_GRADE_SLOTS", slots)
    calls = []

    def run(*args, **kwargs):
        calls.append(json.loads(kwargs["input"]))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(args[0], 1)
        return SimpleNamespace(returncode=0, stdout='{"result": true}', stderr="")

    monkeypatch.setattr(grader.subprocess, "run", run)
    with pytest.raises(grader.GradeProcessError):
        grader.grade_in_process("grade", TASK, SOURCE, budget=1)
    assert slots.get_nowait() == 7
    slots.put(7)
    assert grader.grade_in_process("grade", TASK, SOURCE)
    assert slots.get_nowait() == 7
    assert all(request["cpu"] == 7 for request in calls)


@pytest.mark.parametrize("cpu", [0, 7])
def test_grade_request_cpu_reaches_run_cases_ledger(monkeypatch, cpu):
    request = {
        "function": "grade",
        "task": TASK,
        "source": SOURCE,
        "timeout": 1,
        "backend": "unsafe-local",
        "budget": None,
        "cpu": cpu,
    }
    monkeypatch.setattr(grader.sys, "stdin", io.StringIO(json.dumps(request)))
    output = io.StringIO()
    monkeypatch.setattr(grader.sys, "stdout", output)

    def grade(task, source, **kwargs):
        return grader.run_cases(task, source, [{"kind": "functional", "index": 0, "code": ""}], **kwargs)

    def case(*args):
        return {"cpu": grader._GRADE_CPU.get().cpu}

    monkeypatch.setitem(grader._GRADE_FUNCTIONS, "grade", grade)
    monkeypatch.setattr(grader, "_run_case_fresh", case)
    token = grader._GRADE_CPU_SLOT.set(None)
    try:
        grader._grade_process_main()
        assert json.loads(output.getvalue())["result"] == [{"cpu": cpu}]
    finally:
        grader._GRADE_CPU_SLOT.reset(token)


def test_direct_run_cases_retains_random_cpu_fallback(monkeypatch):
    monkeypatch.setattr(grader.os, "sched_getaffinity", lambda pid: {3, 7}, raising=False)
    monkeypatch.setattr(grader.random.SystemRandom, "choice", lambda self, cpus: cpus[-1])
    monkeypatch.setattr(grader, "_run_case_fresh", lambda *args: {"cpu": grader._GRADE_CPU.get().cpu})
    token = grader._GRADE_CPU_SLOT.set(None)
    try:
        result = grader.run_cases(TASK, SOURCE, [{"kind": "functional", "index": 0, "code": ""}])
        assert result == [{"cpu": 7}]
    finally:
        grader._GRADE_CPU_SLOT.reset(token)


@pytest.mark.parametrize("startup", [False, True])
def test_later_proven_secondary_timeout_cannot_upgrade_prior_unproven_fault(monkeypatch, startup):
    parent = SimpleNamespace(
        broken="candidate timeout: starved", timeout_proven=False, infra_fault=None, setup_retries=0
    )
    failure = grader.CandidateError("grade time budget exhausted")
    failure.timeout_proven = True

    def failed(*args, **kwargs):
        raise failure

    if startup:
        monkeypatch.setattr(grader, "_Candidate", failed)
        with pytest.raises(grader._CaseError):
            grader._CaseTools(TASK, parent, SOURCE).spawn_candidate("", "", ["echo"])
    else:
        inner = SimpleNamespace(reset_budget=lambda seconds: None, call=failed)
        with pytest.raises(grader.CandidateError):
            grader._SpawnedCandidate(inner, parent).call("echo", 1)
    assert parent.broken == "candidate timeout: starved"
    assert not parent.timeout_proven


@pytest.mark.parametrize(
    "broken,proven,infra_fault",
    [
        ("candidate timeout: busy", True, None),
        ("candidate timeout: starved", False, None),
        ("candidate exited", False, "worker startup failed"),
    ],
)
def test_repeated_spawned_call_preserves_sticky_failure_evidence(broken, proven, infra_fault):
    inner = _candidate()
    inner.broken = broken
    inner.timeout_proven = proven
    inner.infra_fault = infra_fault
    inner.setup_retries = 2
    parent = SimpleNamespace(broken=None, timeout_proven=False, infra_fault=None)
    spawned = grader._SpawnedCandidate(inner, parent)
    for _ in range(2):
        with pytest.raises(grader.CandidateError) as failure:
            spawned.call("echo", 1)
        assert str(failure.value) == broken
        assert failure.value.timeout_proven is proven
        assert failure.value.infra_fault == infra_fault
        assert failure.value.setup_retries == 2
        assert parent.timeout_proven is proven
        assert parent.infra_fault == infra_fault
