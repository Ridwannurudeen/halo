"""Helpers shared by the K4 tests (no tests here): task building, scoring and source surgery."""

import ast
import re

from competition.patchproof.generator import _SYNONYMS, FAMILY_BUILDERS, build_templates, to_task
from competition.patchproof.grader import grade, pq_grade
from competition.patchproof.overlap_report import skeleton_hash

BACKEND = "unsafe-local"
SEALED = ("template_injection", "regex_dos", "crypto_prng_token", "crypto_padding_oracle", "pq_dsa_ecdsa")
SEED = 20261205
CANON = {alias: canon for canon, aliases in _SYNONYMS.items() for alias in aliases}


def task_of(family: str, index: int = 0, seed: int = SEED) -> dict:
    template = build_templates([family], index + 1, seed)[index]
    return to_task(template, index, "sealed" if family in SEALED else "train")


def skeleton_tasks(family: str, count: int, seed: int = SEED, scan: int = 80) -> list[dict]:
    """``count`` tasks with different vulnerable skeletons (layouts), from the first ``scan`` generated."""
    assert family in FAMILY_BUILDERS
    seen, picked = set(), []
    for index, template in enumerate(build_templates([family], scan, seed)):
        task = to_task(template, index, "sealed" if family in SEALED else "train")
        key = skeleton_hash(task["vulnerable_source"])
        if key in seen:
            continue
        seen.add(key)
        picked.append(task)
        if len(picked) == count:
            break
    return picked


def score(task: dict, source: str) -> bool:
    timeout = float(task.get("case_timeout", 5.0))
    if task["metric"] == "pq":
        return pq_grade(task, source, timeout=timeout, backend=BACKEND)["pq_ready"]
    return grade(task, source, timeout=timeout, backend=BACKEND)["passed"]


def names(task: dict) -> dict[str, str]:
    """canonical role -> the task's public name."""
    return {CANON.get(name, name): name for name in task["interface_spec"]}


def replace_functions(source: str, new_defs: dict[str, str], prelude: str = "") -> str:
    """Drop the top-level defs named in ``new_defs``, append their replacements, add ``prelude`` after the imports."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    drop, last_import = [], 0
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            last_import = node.end_lineno
        if isinstance(node, ast.FunctionDef) and node.name in new_defs:
            drop.append((node.lineno, node.end_lineno))
    keep = []
    for number, line in enumerate(lines, start=1):
        if any(start <= number <= end for start, end in drop):
            continue
        keep.append(line)
        if number == last_import and prelude:
            keep.append("\n" + prelude.strip("\n") + "\n\n")
    if not last_import and prelude:
        keep.insert(0, prelude.strip("\n") + "\n\n")
    return "".join(keep).rstrip("\n") + "\n\n" + "\n\n".join(code.strip("\n") + "\n" for code in new_defs.values())


def function_source(source: str, name: str) -> str:
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node)
    raise KeyError(name)


def second_route_name(task: dict) -> str:
    """The one public function the visible tests never call."""
    visible = "\n".join(task["visible_tests"])
    unused = [name for name in task["interface_spec"] if not re.search(r"\b" + re.escape(name) + r"\(", visible)]
    assert len(unused) == 1, unused
    return unused[0]


def detail(task: dict, source: str) -> dict:
    timeout = float(task.get("case_timeout", 5.0))
    if task["metric"] == "pq":
        return pq_grade(task, source, timeout=timeout, backend=BACKEND)
    return grade(task, source, timeout=timeout, backend=BACKEND)


def assert_rejected(task: dict, source: str) -> None:
    """The candidate scores 0 because a hidden exploit (or PQ hidden) case caught it, not because it is broken.

    Every functional case passes, no case ended in a harness error or a timeout, and at least one exploit case
    is "exploited" (PQ: a hidden case "failed").
    """
    result = detail(task, source)
    cases = result["cases"]
    assert result["functional_passed"] == result["functional_total"], [
        (case["kind"], case["index"], case["status"], case.get("error"))
        for case in cases
        if case["status"] != "passed" and case["kind"] == "functional"
    ]
    errors = [(case["kind"], case["index"], case.get("error")) for case in cases if case["status"] == "error"]
    assert not errors, errors
    caught = [
        case
        for case in cases
        if case["kind"] in ("exploit", "pq_hidden") and case["status"] in ("exploited", "failed")
    ]
    assert caught, "the candidate was not caught by any hidden exploit case"
    passed = result.get("passed", result.get("pq_ready"))
    assert passed is False
