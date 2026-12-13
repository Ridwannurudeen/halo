"""Each jailed grade runs in its own process, killed shortly after its budget.

Halo grades concurrent episodes in threads of one process. In one interpreter, 30 judged grades convoyed on the GIL
for over 10 minutes (padding-oracle cases make thousands of candidate round trips), and the in-process budget only
looks at the clock while waiting on a candidate reply, so grader-side work ran past it.
"""

import time

import pytest

from competition.patchproof import grader
from competition.patchproof.generator import build_templates, to_task

BACKEND = "unsafe-local"


def _task(family="sql_injection"):
    return to_task(build_templates([family], 1, 20261205)[0], 0)


def test_a_grade_in_its_own_process_matches_the_in_process_grade():
    task = _task()
    isolated = grader.grade_in_process("grade", task, task["reference_fix"], timeout=30.0, backend=BACKEND)
    assert isolated["passed"] is True
    vulnerable = grader.grade_in_process("grade", task, task["vulnerable_source"], timeout=30.0, backend=BACKEND)
    assert vulnerable["passed"] is False
    assert vulnerable["exploits_total"] == len(task["exploit_tests"])


def test_a_pq_grade_runs_in_its_own_process():
    task = _task("pq_kem_rsa")
    result = grader.grade_in_process("pq_grade", task, task["reference_fix"], timeout=60.0, backend=BACKEND)
    assert result["pq_ready"] is True


def test_a_builtin_exception_crosses_the_process_boundary_with_its_type():
    task = {key: value for key, value in _task().items() if key != "functional_tests"}
    with pytest.raises(KeyError):
        grader.grade_in_process("grade", task, _task()["reference_fix"], timeout=30.0, backend=BACKEND)
    with pytest.raises(ValueError, match="unknown grade function"):
        grader.grade_in_process("naive_grade", task, "", backend=BACKEND)


def test_grader_side_work_past_the_budget_is_killed():
    """A hidden case that never waits on the candidate: only the parent's kill can stop it."""
    task = _task()
    task = {**task, "exploit_tests": ["while True:\n    pass\n"] + task["exploit_tests"][1:]}
    started = time.monotonic()
    with pytest.raises(grader.GradeProcessError, match="budget"):
        grader.grade_in_process("grade", task, task["reference_fix"], timeout=30.0, backend=BACKEND, budget=2.0)
    elapsed = time.monotonic() - started
    assert elapsed < 2.0 + grader.GRADE_KILL_SLACK_S + 10, f"killed after {elapsed:.1f} s"
