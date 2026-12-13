import io
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from competition.patchproof import grader

pytestmark = pytest.mark.cpu

SOURCE = "def echo(value):\n    return value\n"
TASK = {"allowed_imports": [], "vulnerable_source": SOURCE}


def test_candidate_bwrap_exception_is_not_infrastructure():
    result = grader.run_case(
        TASK, 'raise ValueError("bwrap: forged")\n' + SOURCE, "service.echo(1)", backend="unsafe-local"
    )
    assert result["status"] == "error"
    assert "infra_fault" not in result
    assert "bwrap:" not in result["error"]


def test_sleep_is_statically_denied():
    with pytest.raises(ValueError, match="sleep"):
        grader.inspect_source({**TASK, "allowed_imports": ["time"]}, "import time\n" + SOURCE + "time.sleep(1)\n")


def test_short_grade_budget_cannot_prove_full_case_budget():
    source = "def echo(value):\n    while True: pass\n"
    cases = grader.run_cases(
        TASK,
        source,
        [{"kind": "functional", "index": 0, "code": "service.echo(1)"}],
        timeout=10,
        backend="unsafe-local",
        budget=0.4,
    )
    assert cases[0]["status"] == "error"
    # Whole-grade CPU can prove its own budget; the case promise cannot prove it.
    assert cases[0].get("timeout_proven") is not True or cases[0]["error"] == "grade time budget exhausted"


def test_worker_handshake_precedes_input():
    process = subprocess.Popen(
        [sys.executable, "-I", str(Path(grader.__file__).with_name("worker.py"))],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert process.stdout.readline() == b'{"worker_started": true}\n'
    finally:
        process.kill()
        process.wait()


def test_runtime_sleep_wrapper_is_denied_even_without_static_inspection():
    candidate = grader._Candidate(
        {"allowed_imports": ["time"]},
        "import time\ndef echo(value):\n    time.sleep(1)\n",
        ["echo"],
        1,
        "unsafe-local",
    )
    try:
        with pytest.raises(grader.CandidateError, match="PermissionError"):
            candidate.call("echo", [1], {})
    finally:
        candidate.close()


@pytest.mark.parametrize("phase", ["earlier_rpc", "warmup", "grader"])
def test_prior_starvation_cannot_prove_short_remaining_case_window(phase, monkeypatch):
    source = "import time\ndef echo(value):\n    end = time.process_time() + value\n    while time.process_time() < end: pass\n    return value\n"
    task = {**TASK, "allowed_imports": ["time"]}
    original = grader._Candidate._send
    timers = []

    def stop_first_rpc(candidate, value):
        if "name" in value and not timers:
            pid = candidate._kernel_cpu()[0][0]
            os.kill(pid, signal.SIGSTOP)
            timer = threading.Timer(0.8, lambda: os.kill(pid, signal.SIGCONT))
            timers.append(timer)
            timer.start()
        return original(candidate, value)

    if phase == "warmup":
        monkeypatch.setattr(grader._Candidate, "_send", stop_first_rpc)
        task["warmup_calls"] = [["echo", [0], {}]]
        result = grader.run_case(task, source, "service.echo(.8)", timeout=1.2, backend="unsafe-local")
        assert result["status"] == "error"
        assert result.get("timeout_proven") is not True
    else:
        candidate = grader._Candidate(task, source, ["echo"], 2, "unsafe-local")
        try:
            candidate.reset_budget(1.2)
            if phase == "earlier_rpc":
                monkeypatch.setattr(grader._Candidate, "_send", stop_first_rpc)
                assert candidate.call("echo", [0], {}) == 0
            else:
                time.sleep(0.8)
            with pytest.raises(grader.CandidateError) as failure:
                candidate.call("echo", [0.8], {})
            assert not failure.value.timeout_proven
        finally:
            candidate.close()
    for timer in timers:
        timer.join()


def test_whole_grade_cpu_proves_many_short_calls(monkeypatch):
    measured = []
    original_close = grader._Candidate.close

    def measured_close(candidate):
        measured.append(candidate._candidate_cpu())
        return original_close(candidate)

    monkeypatch.setattr(grader._Candidate, "close", measured_close)
    source = "import time\ndef echo(value):\n    end = time.process_time() + .1\n    while time.process_time() < end: pass\n    return value\n"
    task = {**TASK, "allowed_imports": ["time"]}
    # Six short RPCs consume a single whole-grade budget, with no 250ms RPC.
    result = grader.run_cases(
        task,
        source,
        [{"kind": "functional", "index": 0, "code": "for i in range(20): service.echo(i)"}],
        timeout=10,
        backend="unsafe-local",
        budget=1.5,
    )
    assert result[0]["error"] == "grade time budget exhausted"
    assert measured and measured[0] > 0
    # A concurrent suite can starve this process; proof must follow actual CPU, not wall time.
    if measured[0] >= 1.25:
        assert result[0].get("timeout_proven") is True
    elif measured[0] < 1.15:
        assert result[0].get("timeout_proven") is not True


def test_trusted_modal_setting_disables_all_cpu_proof():
    source = "def echo(value):\n    while True: pass\n"
    token = grader._ALLOW_CPU_PROOF.set(False)
    try:
        result = grader.run_cases(
            TASK,
            source,
            [{"kind": "functional", "index": 0, "code": "service.echo(1)"}],
            timeout=0.5,
            backend="unsafe-local",
            budget=0.7,
        )
        assert result[0].get("timeout_proven") is not True
    finally:
        grader._ALLOW_CPU_PROOF.reset(token)


def test_large_source_never_written_before_failed_handshake(monkeypatch):
    monkeypatch.setattr(
        grader,
        "bubblewrap_command",
        lambda *a, **k: [sys.executable, "-c", "import sys; sys.stderr.write('bwrap: mount failed'); sys.exit(1)"],
    )
    source = SOURCE + "#" + "x" * 100000
    with pytest.raises(grader.CandidateError) as failure:
        grader._Candidate(TASK, source, ["echo"], 1, "bubblewrap")
    assert failure.value.infra_fault == "bubblewrap failed"
    assert "bwrap: mount failed" in str(failure.value)


def test_worker_cpu_is_single_core_and_spawn_inherits_same_grade_cpu():
    candidate = grader._Candidate(TASK, SOURCE, ["echo"], 1, "unsafe-local")
    try:
        sample = candidate._kernel_cpu()
        assert sample is not None
        assert len(os.sched_getaffinity(sample[0][0])) == 1
    finally:
        candidate.close()


def test_kernel_accounting_includes_live_and_reaped_children():
    code = (
        "import os,time; p=os.fork(); "
        "exec('end=time.process_time()+.5\\nwhile time.process_time()<end: pass') if p==0 "
        "else (time.sleep(.1),print('live',flush=True),os.waitpid(p,0),print('reaped',flush=True),time.sleep(5))"
    )
    command = [sys.executable, "-c", code]
    process = subprocess.Popen(command, stdout=subprocess.PIPE)
    candidate = object.__new__(grader._Candidate)
    candidate.process = process
    candidate._worker_command = command
    try:
        assert process.stdout.readline().strip() == b"live"
        before = candidate._kernel_cpu()
        assert process.stdout.readline().strip() == b"reaped"
        after = candidate._kernel_cpu()
        assert before is not None and after is not None
        assert after[0] == before[0]
        assert after[1] > 0.4
    finally:
        process.kill()
        process.wait()


def test_grade_budget_expired_between_cases_uses_cumulative_cpu(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(grader.time, "monotonic", lambda: clock[0])

    def completed(*args):
        grader._GRADE_CPU.get().append(SimpleNamespace(_candidate_cpu=lambda: 0.9))
        clock[0] = 102.0
        return {"kind": "functional", "index": 0, "status": "passed"}

    monkeypatch.setattr(grader, "_run_case_fresh", completed)
    cases = [{"kind": "functional", "index": i, "code": "service.echo(1)"} for i in range(2)]
    result = grader.run_cases(TASK, SOURCE, cases, backend="unsafe-local", budget=1)
    assert result[0]["status"] == "passed"
    assert result[1]["error"] == "grade time budget exhausted"
    assert result[1]["timeout_proven"] is True


def test_grade_budget_tiny_final_rpc_uses_whole_budget_cpu(monkeypatch):
    class Ledger(list):
        budget = 10

    ledger = Ledger([SimpleNamespace(_candidate_cpu=lambda: 9)])
    candidate = SimpleNamespace(
        deadline=20,
        replies=queue.Queue(),
        _cpu_started=9.99,
        _cpu_baseline=((1, "start"), 0),
        _kernel_cpu=lambda: ((1, "start"), 0),
        _imports_done=True,
        _candidate_cpu=lambda: 0,
        _budget_cpu_origin=0,
        _budget_origin_seconds=20,
        _stderr_tail=lambda: "",
    )
    monkeypatch.setattr(grader.time, "monotonic", lambda: 10.01)
    grade_token = grader._GRADE_DEADLINE.set(10)
    cpu_token = grader._GRADE_CPU.set(ledger)
    try:
        with pytest.raises(grader.CandidateError) as failure:
            grader._Candidate._reply(candidate)
        assert failure.value.timeout_proven
    finally:
        grader._GRADE_DEADLINE.reset(grade_token)
        grader._GRADE_CPU.reset(cpu_token)


def test_all_spawned_workers_share_grade_core_with_sqlite_threads(monkeypatch):
    affinities = []
    original = grader._Candidate.__init__

    def recorded(candidate, *args, **kwargs):
        original(candidate, *args, **kwargs)
        affinities.append(os.sched_getaffinity(candidate._kernel_cpu()[0][0]))

    monkeypatch.setattr(grader._Candidate, "__init__", recorded)
    source = (
        "import sqlite3\ndef echo(value):\n    db = sqlite3.connect(':memory:')\n"
        "    db.execute('PRAGMA threads=4')\n    db.execute('CREATE TABLE t(x)')\n"
        "    db.executemany('INSERT INTO t VALUES(?)', [(i,) for i in range(10000)])\n"
        "    return len(db.execute('SELECT x FROM t ORDER BY x DESC').fetchall())\n"
    )
    task = {**TASK, "allowed_imports": ["sqlite3"]}
    code = "assert service.echo(1)==10000\nsecond=spawn_candidate('', '', ['echo'])\ntry:\n    assert second.call('echo',1)==10000\nfinally:\n    second.close()"
    result = grader.run_case(task, source, code, backend="unsafe-local")
    assert result["status"] == "passed", result
    assert len(affinities) == 2
    assert affinities[0] == affinities[1] and len(affinities[0]) == 1


def test_runtime_gvisor_and_modal_always_disable_cpu_proof(monkeypatch):
    monkeypatch.setattr(grader.os, "uname", lambda: SimpleNamespace(release="gVisor"))
    assert not grader._cpu_proof_allowed()
    monkeypatch.setattr(grader.os, "uname", lambda: SimpleNamespace(release="Linux"))
    monkeypatch.setenv("MODAL_TASK_ID", "trusted-runtime")
    assert not grader._cpu_proof_allowed()


def test_stdout_eof_reaps_before_reading_stderr():
    waited = []
    process = SimpleNamespace(
        stderr=io.BytesIO(b"bwrap: mount failed"),
        wait=lambda timeout: waited.append(timeout),
        poll=lambda: 1 if waited else None,
    )
    candidate = object.__new__(grader._Candidate)
    candidate.process = process
    candidate.deadline = time.monotonic() + 1
    candidate.replies = queue.Queue()
    candidate.replies.put(b"")
    with pytest.raises(grader.CandidateError, match="bwrap: mount failed"):
        candidate._reply()
    assert waited == [1.0]


def test_reap_counter_changing_during_subtree_snapshot_fails_closed(monkeypatch):
    candidate = grader._Candidate(TASK, SOURCE, ["echo"], 1, "unsafe-local")
    target = Path("/proc") / str(candidate.process.pid) / "stat"
    original = Path.read_text
    calls = []

    def changed(path, *args, **kwargs):
        result = original(path, *args, **kwargs)
        if path == target:
            calls.append(1)
            if len(calls) == 2:
                prefix, rest = result.rsplit(")", 1)
                fields = rest.split()
                fields[13] = str(int(fields[13]) + 10)
                return prefix + ") " + " ".join(fields)
        return result

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "read_text", changed)
            assert candidate._kernel_cpu() is None
    finally:
        candidate.close()


def test_trusted_affinity_failure_is_startup_infrastructure(monkeypatch):
    source = grader._WORKER_SOURCE.replace(
        "os.sched_setaffinity(0, {cpus[int.from_bytes(os.urandom(4)) % len(cpus)]})",
        "raise OSError('affinity unavailable')",
    )
    monkeypatch.setattr(grader, "_WORKER_SOURCE", source)
    with pytest.raises(grader.CandidateError) as failure:
        grader._Candidate(TASK, SOURCE + "#" + "x" * 100000, ["echo"], 1, "unsafe-local")
    assert failure.value.infra_fault == "worker startup failed"
    assert failure.value.setup_retries == 0


@pytest.mark.parametrize("phase", ["after_request_ready", "during_imports"])
def test_abrupt_trusted_startup_exit_never_becomes_policy_zero(monkeypatch, phase):
    worker = grader._WORKER_SOURCE
    if phase == "after_request_ready":
        worker = worker.replace(
            "    request = json.loads(sys.stdin.buffer.readline(MAX_MESSAGE_BYTES + 1))", "    os._exit(1)"
        )
    else:
        worker = worker.replace(
            "    for root in sorted(allowed):", "    os._exit(1)\n    for root in sorted(allowed):"
        )
    monkeypatch.setattr(grader, "_WORKER_SOURCE", worker)
    with pytest.raises(grader.CandidateError) as failure:
        grader._Candidate(TASK, SOURCE + "#" + "x" * 100000, ["echo"], 1, "unsafe-local")
    assert failure.value.infra_fault == "worker startup failed"


def test_candidate_exit_after_imports_marker_cannot_forge_startup_fault(monkeypatch):
    worker = grader._WORKER_SOURCE.replace("        exec(compiled, namespace)", "        os._exit(1)")
    monkeypatch.setattr(grader, "_WORKER_SOURCE", worker)
    with pytest.raises(grader.CandidateError) as failure:
        grader._Candidate(TASK, SOURCE + "#" + "x" * 100000, ["echo"], 1, "unsafe-local")
    assert failure.value.infra_fault is None
