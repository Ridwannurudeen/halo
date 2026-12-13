"""K6: what a hidden case may ask of the grader (K4 requests, REVIEW-03 #30/#57/#31).

* the first characters of a ``ValueError`` reach the hidden test, so two different refusals can be told apart;
* ``last_cpu()`` is the CPU time the candidate process used on its last call, which the load of the grading host
  cannot inflate (wall clock around the RPC can);
* ``spawn_candidate`` / ``refresh_deadline`` replace the walk through the RPC closures;
* ``differs`` judges an attack answer against a baseline the candidate may have refused.
"""

import time
import types

import pytest

from competition.patchproof import generator, grader
from competition.patchproof.generator import _attack_case
from competition.patchproof.grader import CandidateRejected, run_case
from competition.patchproof.tasks import PATCHPROOF_CANARY

pytestmark = pytest.mark.cpu

BACKEND = "unsafe-local"


def _task(source: str, allowed: list[str] | None = None) -> dict:
    return {
        "task_id": "patchproof-k6-grader-000",
        "family": "k6",
        "vulnerability_class": "test",
        "metric": "exploitfix",
        "split": "train",
        "canary": PATCHPROOF_CANARY,
        "allowed_imports": allowed or [],
        "interface_spec": {},
        "vulnerable_source": source,
        "reference_fix": source,
        "exploit_tests": [],
        "functional_tests": [],
        "visible_tests": [],
    }


def _case(source: str, code: str, allowed: list[str] | None = None, kind: str = "functional") -> dict:
    return run_case(_task(source, allowed), source, code, kind=kind, backend=BACKEND, timeout=20.0)


ORACLE = """def check(value):
    if value == 1:
        raise ValueError("bad padding")
    if value == 2:
        raise ValueError("bad mac")
    return value
"""


def test_the_message_of_a_value_error_reaches_the_hidden_test():
    code = """messages = []
for value in (1, 2):
    try:
        service.check(value)
    except Exception as error:
        messages.append(str(error))
assert len(messages) == 2 and messages[0] != messages[1], messages
assert "bad padding" in messages[0] and "bad mac" in messages[1], messages
"""
    assert _case(ORACLE, code)["status"] == "passed"


def test_a_long_message_is_cut_and_a_non_value_error_stays_an_error():
    source = "def check(value):\n    raise ValueError('x' * 5000)\n\ndef other(value):\n    raise KeyError('secret-detail')\n"
    code = """try:
    service.check(1)
except Exception as error:
    assert 20 < len(str(error)) < 200, len(str(error))
try:
    service.other(1)
except Exception as error:
    assert "secret-detail" not in str(error)
    raise
"""
    outcome = _case(source, code)
    assert outcome["status"] == "error" and "secret-detail" not in outcome["error"], outcome


def test_a_rejection_is_still_only_a_block_through_attack():
    code = "attack(service.check, 1)\n"
    assert _case(ORACLE, code, kind="exploit")["status"] == "blocked"


CPU_SOURCE = """def nap():
    return 1

def spin(count):
    total = 0
    for value in range(count):
        total += value
    return total
"""


@pytest.mark.parametrize("wall_clock_mutation", [False, True])
def test_last_cpu_is_the_candidates_cpu_time_and_not_the_wall_clock_of_the_call(monkeypatch, wall_clock_mutation):
    anchor = "            started = _process_time()\n"
    worker_source = grader._WORKER_SOURCE
    assert worker_source.count(anchor) == 1
    worker_source = worker_source.replace(
        anchor, anchor + "            if call['name'] == 'nap':\n                time.sleep(0.4)\n"
    )
    if wall_clock_mutation:
        worker_source = worker_source.replace("_process_time = time.process_time", "_process_time = time.monotonic")
    monkeypatch.setattr(grader, "_WORKER_SOURCE", worker_source)
    code = """service.nap()
idle = last_cpu()
service.spin(4000000)
busy = last_cpu()
assert idle < 0.05, idle
assert busy > 0.05 and busy > 5 * idle, (idle, busy)
"""
    started = time.monotonic()
    outcome = _case(CPU_SOURCE, code)
    assert time.monotonic() - started >= 0.35
    assert outcome["status"] == ("failed" if wall_clock_mutation else "passed"), outcome


def test_last_cpu_cannot_be_forged_by_the_candidate():
    """The worker measures, the candidate never writes the figure: a reply carrying a ``cpu`` field of its own is
    still the worker's number, and a bad figure breaks the candidate."""
    candidate = grader._Candidate.__new__(grader._Candidate)
    candidate.broken = None
    candidate.deadline = grader.time.monotonic() + 5
    candidate.last_cpu = 0.0
    candidate._send = lambda payload: None
    for reply in (
        {"value": 1, "cpu": "fast"},
        {"value": 1, "cpu": -1},
        {"value": 1, "cpu": True},
        {"value": 1, "extra": 1},
    ):
        candidate.broken = None
        candidate._reply = lambda reply=reply: reply
        with pytest.raises(grader.CandidateError, match="schema"):
            candidate.call("f", (), {})
    candidate.broken = None
    candidate._reply = lambda: {"value": 1, "cpu": 0.25}
    assert candidate.call("f", (), {}) == 1 and candidate.last_cpu == 0.25


def test_a_case_can_start_a_second_process_and_refresh_the_deadline():
    source = "def echo(value):\n    return value\n"
    code = """refresh_deadline(20)
second = spawn_candidate("MARK = 7\\n", "def mark():\\n    return MARK\\n", ["echo", "mark"])
try:
    assert second.call("mark") == 7
    assert second.call("echo", 5) == 5
finally:
    second.close()
assert service.echo(3) == 3
"""
    assert _case(source, code)["status"] == "passed"


def test_hidden_cases_no_longer_walk_the_rpc_closures():
    assert "__closure__" not in generator._SPAWN_LIB and "_base_candidate" not in generator._SPAWN_LIB
    namespace = grader._hidden_namespace(types.ModuleType("service"), "")
    assert {"last_cpu", "refresh_deadline", "spawn_candidate", "differs"} <= set(namespace)


def test_differs_reads_an_answer_against_a_baseline_the_candidate_refused():
    namespace = grader._hidden_namespace(types.ModuleType("service"), "")
    differs, refused = namespace["differs"], namespace["REFUSED"]
    assert differs("x", "y") is True and differs("x", "x") is False
    assert differs("", refused) is False and differs(None, refused) is False and differs(0, refused) is False
    assert differs("a secret", refused) is True and differs({"role": "admin"}, refused) is True


def _stub(baseline_refused: bool, attack_answer):
    stub = types.ModuleType("service")

    def lookup(name):
        if name == "nobody":
            if baseline_refused:
                raise CandidateRejected("candidate rejected the call with ValueError")
            return ""
        return attack_answer

    stub.lookup = lookup
    return stub


@pytest.mark.parametrize("baseline_refused", [True, False])
def test_the_standard_attack_takes_its_baseline_through_attempt(baseline_refused):
    """REVIEW-03 #31: a strict validator that refuses the probe name used to score 0 ('rejected a non-attack call')."""
    code = _attack_case(
        "service.lookup", '"x\' OR 1=1"', 'service.lookup("nobody")', "_legit_ok = True\n", "differs(stolen, baseline)"
    )
    assert "attempt(service.lookup" in code, code
    for answer, exploited in (("", False), ("TOP-SECRET", True)):
        namespace = grader._hidden_namespace(_stub(baseline_refused, answer), "")
        try:
            exec(compile(code, "<case>", "exec"), namespace)
            outcome = "exploited"
        except grader._Blocked:
            outcome = "blocked"
        assert (outcome == "exploited") is exploited, (baseline_refused, answer, outcome)
