"""Only pre-request bubblewrap loopback setup failures may retry."""

import sys
from types import SimpleNamespace

import pytest

from competition.patchproof import grader
from competition.patchproof.generator import _pq_guard

pytestmark = pytest.mark.cpu
ERROR = "bwrap: loopback: Failed RTM_NEWADDR: No such file or directory"
TASK = {"allowed_imports": []}
SOURCE = "def echo(value):\n    return value\n"


def _launcher(monkeypatch, failures, *, started=False, error=ERROR, skip=0):
    calls = []

    def command(inner, *, ro_binds):
        root = ro_binds[0][0]
        calls.append(root)
        if skip < len(calls) <= failures + skip:
            greeting = "print('{\"worker_started\":true}', flush=True);" if started else ""
            return [sys.executable, "-c", greeting + f"import sys;sys.stderr.write({error!r});sys.exit(1)"]
        return [sys.executable, "-I", str(root / "worker.py")]

    monkeypatch.setattr(grader, "bubblewrap_command", command)
    monkeypatch.setattr(grader.time, "sleep", lambda _: None)
    return calls


def test_setup_error_retries_before_sending_candidate_and_counts(monkeypatch):
    calls = _launcher(monkeypatch, 2)
    candidate = grader._Candidate(TASK, SOURCE, ["echo"], 2, "bubblewrap")
    try:
        assert candidate.call("echo", ["ok"], {}) == "ok"
        assert candidate.setup_retries == 2
        assert len(calls) == 3
    finally:
        candidate.close()


@pytest.mark.parametrize(
    "started,error", [(True, ERROR), (False, "candidate says " + ERROR), (False, "bwrap: unrelated failure")]
)
def test_candidate_start_and_other_errors_never_retry(monkeypatch, started, error):
    calls = _launcher(monkeypatch, 5, started=started, error=error)
    with pytest.raises(grader.CandidateError):
        grader._Candidate(TASK, SOURCE, ["echo"], 2, "bubblewrap")
    assert len(calls) == 1


def test_persistent_setup_error_is_fault_with_five_attempts(monkeypatch):
    calls = _launcher(monkeypatch, 10)
    outcome = grader._run_case_fresh(
        TASK,
        SOURCE,
        ["echo"],
        {"kind": "functional", "index": 0, "code": "assert service.echo('ok') == 'ok'"},
        2,
        "bubblewrap",
    )
    assert outcome["status"] == "error"
    assert outcome["infra_fault"] == "bubblewrap failed"
    assert ERROR in outcome["error"]
    assert outcome["setup_retries"] == 4
    assert len(calls) == 5


def test_retry_metric_survives_candidate_initialization_failure(monkeypatch):
    calls = _launcher(monkeypatch, 2)
    with pytest.raises(grader.CandidateError) as failure:
        grader._Candidate(TASK, "raise RuntimeError('init failure')", ["echo"], 2, "bubblewrap")
    assert failure.value.setup_retries == 2
    assert len(calls) == 3


@pytest.mark.parametrize("failures", [2, 5])
def test_spawned_candidate_retries_are_counted_in_parent(monkeypatch, failures):
    calls = _launcher(monkeypatch, failures)
    parent = SimpleNamespace(setup_retries=1, broken=None, timeout_proven=False)
    tools = grader._CaseTools(TASK, parent, SOURCE, "bubblewrap")
    if failures == 5:
        with pytest.raises(grader._CaseError, match="second candidate process failed"):
            tools.spawn_candidate("", "", ["echo"])
        assert parent.setup_retries == 5
    else:
        child = tools.spawn_candidate("", "", ["echo"])
        try:
            assert child.call("echo", "ok") == "ok"
            assert parent.setup_retries == 3
        finally:
            child.close()
    assert len(calls) == min(failures + 1, 5)


def test_secondary_setup_exhaustion_survives_pq_guard(monkeypatch):
    calls = _launcher(monkeypatch, 5, skip=1)
    code = _pq_guard('second = spawn_candidate("", "", ["echo"])')
    outcome = grader._run_case_fresh(
        TASK, SOURCE, ["echo"], {"kind": "pq_hidden", "index": 0, "code": code}, 2, "bubblewrap"
    )
    assert outcome["status"] == "error"
    assert outcome["infra_fault"] == "bubblewrap failed"
    assert ERROR in outcome["error"]
    assert outcome["setup_retries"] == 4
    assert len(calls) == 6
