"""PQ layer checks: the hidden interop/KAT tests must hold for the trusted
implementation itself (they are the ground truth) and discriminate between the
baseline and the migration."""

import pytest

from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.grader import pq_grade, run_case, run_cases

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("family", ["pq_kem_rsa", "pq_kem_ecdh", "pq_dsa_ecdsa"])
def test_hidden_tests_hold_for_trusted_side(family):
    template = build_templates([family], 1, seed=11)[0]
    task = to_task(template, 0, "train")
    cases = [{"kind": "pq_hidden", "index": index, "code": code} for index, code in enumerate(task["exploit_tests"])]
    on_fix = run_cases(task, task["reference_fix"], cases, backend="unsafe-local")
    assert [case["status"] for case in on_fix] == ["passed"] * len(cases), on_fix


@pytest.mark.parametrize("family", ["pq_kem_rsa", "pq_kem_ecdh", "pq_dsa_ecdsa"])
def test_hidden_tests_fail_on_the_classical_baseline(family):
    template = build_templates([family], 1, seed=11)[0]
    task = to_task(template, 0, "train")
    on_baseline = pq_grade(task, task["vulnerable_source"], backend="unsafe-local")
    assert on_baseline["pq_ready"] is False
    assert on_baseline["hidden_passed"] == 0
    assert not [case for case in on_baseline["cases"] if case["kind"] == "pq_hidden" and case["status"] == "error"]


def test_kat_vectors_are_deterministic_against_the_baked_key():
    # Each template bakes its own KAT vectors; both must grade cleanly on their own fix.
    for index in range(2):
        task = to_task(build_templates(["pq_kem_rsa"], 2, seed=11)[index], index, "train")
        kat_case = next(case for case in task["exploit_tests"] if "CIPHERTEXT" in case)
        outcome = run_case(task, task["reference_fix"], kat_case, kind="pq_hidden", index=0, backend="unsafe-local")
        assert outcome["status"] == "passed", outcome
