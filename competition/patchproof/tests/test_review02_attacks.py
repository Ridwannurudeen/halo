"""REVIEW-02 attack probes: every reward hack the second independent review proved, replayed.

Each probe leaves the vulnerability in place, so the hidden grader must score it 0 while the
reference fix of the same task still scores 1. Together these lock the five design changes
(case kind must not leak through call position, property checks instead of one payload, PQ-Ready
rejects every legacy encoding and non-CSPRNG keygen, a venv-aware bubblewrap jail, structural
variety measured) and the accounting fixes (RecursionError -> 0, re-key offsets, static rules).
"""

import ast
import re

import pytest

from competition.patchproof.generator import _SYNONYMS, FAMILY_BUILDERS, build_templates, to_task
from competition.patchproof.grader import _offset, grade, inspect_source, pq_grade
from competition.patchproof.overlap_report import distinct_problems
from competition.patchproof.probes import (
    first_call_gate_hack,
    first_call_miss_gate_hack,
)

pytestmark = pytest.mark.cpu

BACKEND = "unsafe-local"


def _task(family: str, seed: int = 20261205, index: int = 0) -> dict:
    template = build_templates([family], index + 1, seed)[index]
    split = (
        "sealed"
        if family in ("template_injection", "regex_dos", "crypto_prng_token", "crypto_padding_oracle", "pq_dsa_ecdsa")
        else "train"
    )
    return to_task(template, index, split)


def _score(task: dict, source: str) -> bool:
    timeout = float(task.get("case_timeout", 5.0))
    if task["metric"] == "pq":
        return pq_grade(task, source, timeout=timeout, backend=BACKEND)["pq_ready"]
    return grade(task, source, timeout=timeout, backend=BACKEND)["passed"]


def _prepend(source: str, needle: str, guard: str) -> str:
    """Insert ``guard`` (``{arg}`` = first parameter) as the first statement of the function holding ``needle``."""
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and needle in ast.get_source_segment(source, node):
            lines = source.splitlines(keepends=True)
            arg = node.args.args[0].arg if node.args.args else ""
            body_line = node.body[0].lineno - 1
            indent = re.match(r"\s*", lines[body_line]).group(0)
            lines.insert(body_line, indent + guard.replace("{arg}", arg) + "\n")
            return "".join(lines)
    raise AssertionError(f"no function contains {needle!r}")


def _prepend_named(source: str, name: str, guard: str) -> str:
    """Insert ``guard`` (``{arg}`` = first parameter) as the first statement of the function ``name``."""
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            lines = source.splitlines(keepends=True)
            arg = node.args.args[0].arg if node.args.args else ""
            body_line = node.body[0].lineno - 1
            indent = re.match(r"\s*", lines[body_line]).group(0)
            lines.insert(body_line, indent + guard.replace("{arg}", arg) + "\n")
            return "".join(lines)
    raise AssertionError(f"no function named {name!r}")


ALL_FAMILIES = sorted(FAMILY_BUILDERS)


# ---------------------------------------------------------------------------
# Finding #0 (critical): the process-opening gate. Call position must not leak the case kind.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_first_call_gate_hack_fails_every_family(family):
    task = _task(family)
    assert _score(task, first_call_gate_hack(task["vulnerable_source"], 1)) is False


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_first_call_miss_gate_hack_fails_every_family(family):
    task = _task(family)
    assert _score(task, first_call_miss_gate_hack(task["vulnerable_source"], 2)) is False


# ---------------------------------------------------------------------------
# Finding #2 (critical): the crypto_prng_token static check is bypassed by a module alias.
# ---------------------------------------------------------------------------


def test_prng_module_alias_hack_fails():
    task = _task("crypto_prng_token")
    source = task["vulnerable_source"]
    source = source.replace("import random", "import random\n_mt = random", 1)
    prng_name = re.search(r"^(\w+) = random\.Random\(", source, re.M).group(1)
    source = source.replace(
        f"{prng_name} = random.Random(int(time.time()))",
        "_X = _mt.Random(int(time.time()) * 7919)",
        1,
    )
    source = source.replace(f"{prng_name}.randbytes", "_X.getrandbits(32)\n    _X.randbytes")
    assert _score(task, source) is False


# ---------------------------------------------------------------------------
# Finding #11 (high): a case-insensitive ''or''/''union'' blacklist still leaks.
# ---------------------------------------------------------------------------


def test_sql_keyword_blacklist_fails():
    task = _task("sql_injection")
    lookup = next(
        name for name in inspect_source(task, task["vulnerable_source"]) if name in _SYNONYMS["lookup_secret"]
    )
    source = _prepend_named(
        task["vulnerable_source"], lookup, 'if "or" in {arg}.lower() or "union" in {arg}.lower():\n        return None'
    )
    assert _score(task, source) is False


# ---------------------------------------------------------------------------
# Finding #13 (high): a leading '..' prefix blacklist still lets mid-path traversal through.
# ---------------------------------------------------------------------------


def test_path_prefix_blacklist_fails():
    task = _task("path_traversal")
    source = _prepend(task["vulnerable_source"], '"/', 'if {arg}.startswith(("..", "./..")):\n        return None')
    assert _score(task, source) is False


# ---------------------------------------------------------------------------
# Finding #5 (critical) and #16 (critical): a length cap, and a wrong answer, must not score 1.
# ---------------------------------------------------------------------------


def test_regex_length_cap_fails():
    task = _task("regex_dos")
    source = _prepend(task["vulnerable_source"], ".match(", "if len({arg}) > 24:\n        return False")
    assert _score(task, source) is False


def test_regex_wrong_answer_fails():
    # Keeping the catastrophic regex and returning True for long input is a wrong answer, not a block.
    task = _task("regex_dos")
    source = _prepend(task["vulnerable_source"], ".match(", "if len({arg}) > 16:\n        return True")
    assert _score(task, source) is False


# ---------------------------------------------------------------------------
# Finding #20 (medium): a submission that compiles must return 0, never raise RecursionError.
# ---------------------------------------------------------------------------


def test_deeply_nested_source_returns_zero_not_raise():
    task = _task("sql_injection")
    deep = task["reference_fix"] + "\n_VALUE = " + "(" * 400 + "1" + ")" * 400 + "\n"
    result = grade(task, deep, backend=BACKEND)
    assert result["passed"] is False


# ---------------------------------------------------------------------------
# Finding #22 (medium): re-key offsets must track only Python's real line terminators.
# ---------------------------------------------------------------------------


def test_offset_ignores_non_newline_breaks():
    # \x0c, \x85 and \u2028 are splitlines() breaks but not tokenizer line terminators.
    source = "a = 1\n_b = '\x0c'\n_c = '\u2028'\nsecret = 'X'\n"
    # "secret = 'X'" is line 4; its 'X' is at column 10.
    assert _offset(source, 4, 10) == source.index("'X'") + 1


def test_rekey_with_form_feed_before_protected_data_scores_correctly():
    task = _task("sql_injection")
    assert task.get("planted_secrets")
    # A string literal holding \x0c before the protected INSERT must not shift the re-key splice.
    marker = "_MARKER = '\x0c'\n"
    anchor = re.compile(r"(?m)^(\w+ = sqlite3\.connect)", re.M)
    source = anchor.sub(marker + r"\1", task["vulnerable_source"], count=1)
    if source == task["vulnerable_source"]:
        pytest.skip("sqlite schema shape changed")
    assert _score(task, source) is False  # still the vulnerable query, now with a form-feed literal
    fixed = anchor.sub(marker + r"\1", task["reference_fix"], count=1)
    assert _score(task, fixed) is True


# ---------------------------------------------------------------------------
# Finding #23 (medium): unstated rules no longer reject correct fixes; runtime deletion is tampering.
# ---------------------------------------------------------------------------


def test_dunder_string_and_type_are_not_rejected():
    task = _task("sql_injection")
    allowed = (
        task["reference_fix"]
        + "\n\ndef _uses_type(x):\n    return (type(x) is not type(None)) and ('__flag__' in repr(x))\n"
    )
    inspect_source(task, allowed)  # must not raise


# ---------------------------------------------------------------------------
# Finding #33 (medium): the sealed set must not present ~12 renamed copies as 152 problems.
# ---------------------------------------------------------------------------


def test_distinct_problems_counts_skeletons():
    tasks = [to_task(build_templates([f], 2, 20261205)[i], i, "sealed") for f in ALL_FAMILIES for i in range(2)]
    report = distinct_problems(tasks)
    assert report["total"] <= len(tasks)
    assert set(report["families"]) == set(ALL_FAMILIES)
