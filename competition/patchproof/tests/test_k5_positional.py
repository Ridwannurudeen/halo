"""K5 #25: no fixed call position separates the hidden tests from the hidden exploits.

The REVIEW-03 probe keeps the vulnerable code and raises ``ValueError`` on call ``k`` of a fresh process when the
call differs from call 1. A family where that scores 1 has a position that tells an exploit from a test. The grader
now opens every case with a random-length run of benign calls, redraws their arguments per case and never lets
the case's own first call equal one of them, so the probe must score 0 on every family and every ``k``.
"""

import ast
import random

import pytest

from competition.patchproof.generator import FAMILY_BUILDERS, build_templates, to_task
from competition.patchproof.grader import (
    MAX_PREFIX_CALLS,
    _first_hidden_call,
    _prefix_calls,
    benign_call_pool,
    grade,
    pq_grade,
    public_functions,
)

pytestmark = pytest.mark.cpu

BACKEND = "unsafe-local"
ALL_FAMILIES = sorted(FAMILY_BUILDERS)
SEALED = ("template_injection", "regex_dos", "crypto_prng_token", "crypto_padding_oracle", "pq_dsa_ecdsa")


def _task(family: str, seed: int = 20270101) -> dict:
    return to_task(build_templates([family], 1, seed)[0], 0, "sealed" if family in SEALED else "train")


def _score(task: dict, source: str) -> bool:
    function = pq_grade if task["metric"] == "pq" else grade
    result = function(task, source, timeout=float(task.get("case_timeout", 5.0)), backend=BACKEND)
    return bool(result.get("passed", result.get("pq_ready")))


def position_gate(source: str, call: int) -> str:
    """The REVIEW-03 probe: raise ValueError on call number ``call`` when it differs from call 1."""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            args = ", ".join(arg.arg for arg in node.args.args)
            node.body[0:0] = ast.parse(
                f"_CALLS.append(({node.name!r}, [{args}]))\n"
                f"if len(_CALLS) == {call} and _CALLS[{call - 1}] != _CALLS[0]:\n"
                "    raise ValueError('position gate')\n"
            ).body
    tree.body[0:0] = ast.parse("_CALLS = []").body
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


@pytest.mark.parametrize("family", ALL_FAMILIES)
@pytest.mark.parametrize("call", [2, 3, 4])
def test_position_gate_on_the_vulnerable_code_scores_zero(family, call):
    task = _task(family)
    assert _score(task, position_gate(task["vulnerable_source"], call)) is False


@pytest.mark.parametrize("family", ["regex_dos", "template_injection", "xss_sanitize", "command_injection"])
def test_the_reviewed_second_call_gate_scores_zero_repeatedly(family):
    """The four families REVIEW-03 scored 12/12: with random prefixes the gate fails every time, not on average."""
    for seed in (20261205, 20270101, 20270102):
        task = _task(family, seed)
        for _ in range(3):
            assert _score(task, position_gate(task["vulnerable_source"], 2)) is False


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_the_prefix_never_breaks_the_reference_fix(family):
    task = _task(family)
    for _ in range(2):
        assert _score(task, task["reference_fix"]) is True


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_the_pool_holds_more_than_the_declared_warmup(family):
    """Variants synthesized from the task's legitimate inputs, so the arguments change from grade to grade."""
    task = _task(family)
    pool = benign_call_pool(task, public_functions(task["vulnerable_source"]), random.Random(3))
    declared = {(name, repr(args)) for name, args, _kwargs in task.get("warmup_calls") or []}
    if not declared:
        assert pool == []  # no declared warm-up: no prefix, as before K5 (exploits open with a set-up call)
        return
    assert len(pool) >= 2, (family, pool)
    assert len({(name, repr(args)) for name, args, _kwargs in pool} - declared) >= 1


def test_prefix_length_varies_and_never_repeats_the_first_hidden_call():
    pool = [(f"f{index}", [index], {}) for index in range(6)]
    excluded = ("f0", [0], {})
    rng = random.Random(7)
    lengths = set()
    for _ in range(200):
        prefix = _prefix_calls(pool, excluded, rng)
        lengths.add(len(prefix))
        assert 1 <= len(prefix) <= MAX_PREFIX_CALLS
        assert excluded not in prefix
    assert lengths == set(range(1, MAX_PREFIX_CALLS + 1))


@pytest.mark.parametrize("family", ["regex_dos", "template_injection", "xss_sanitize", "command_injection"])
def test_a_functional_case_never_opens_with_its_own_prefix_call(family):
    """A functional case's first call is excluded from the prefix, so it can never equal the warm-up."""
    task = _task(family)
    functions = public_functions(task["vulnerable_source"])
    first = _first_hidden_call(task["functional_tests"][0], functions, task["vulnerable_source"])
    assert first is not None
    pool = benign_call_pool(task, functions)
    for _ in range(50):
        prefix = _prefix_calls(pool, first, random.SystemRandom())
        assert all(call != first for call in prefix)
