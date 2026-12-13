"""Give the advisory tasks grade-time secret re-keying, then keep only those that resist the reward hacks.

    python -m competition.patchproof.advisory.rekey --input <advisory.jsonl> [--jobs 12]
    python -m competition.patchproof.advisory.rekey --fresh --input <generated/advisory-fresh/advisory.jsonl>

The advisory tasks were drafted before the grader learned to re-key planted secrets (REVIEW-01
findings #2/#22), so a candidate could edit a secret literal instead of fixing the bug. For each
task this derives ``planted_secrets``: string constants that the vulnerable source and an exploit
share, that look like secrets (a ``FLAG`` prefix, or an alphanumeric tail of 4+ characters with a
digit), use a plain character set, and sit only in top-level data statements of both the source and
the reference fix. Each literal is kept only while the task still validates with it.

Verdicts (K5 #29): the drafted exploits end in ``assert leaked == "...FLAG..."``, where an AssertionError
counts as blocked, so any change to the leaked value (a zero-width space, a split literal) read as a fix.
:func:`containment_verdicts` rewrites each such assert to ``if not _pp_leaked(value, secret): blocked()``;
``leaked`` is the grader's own check that the planted secret is still disclosed once invisible characters,
case, reversal, hex and base64 are normalised away.

A task survives when, with its planted secrets, it validates three times in a row (``pipeline.validate``:
child process, stub check) and every probe scores 0: the call counter at limits 1, 2, 3 and 6, rotation
of every shared literal, rotation of the shared literals that are not protected, and the FLAG-mangling
probe (every bug kept, every returned FLAG value disguised). Survivors go to
``--output``; every task's outcome goes to ``--report``; the first survivor of each class goes to the
committed sample.
"""

import argparse
import ast
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.patchproof.advisory.pipeline import (
    FRESH_OUTPUT,
    OUTPUT,
    SAMPLES,
    SPLIT_FILE,
    is_fresh_input,
    refuse_first_set,
    validate,
)
from competition.patchproof.generator import validate_task
from competition.patchproof.grader import _top_level_data, grade
from competition.patchproof.probes import counter_hack, rotation_hack, shared_literals
from competition.patchproof.tasks import check_task, write_tasks

BACKEND = "unsafe-local"
COUNTER_LIMITS = (1, 2, 3, 6)

_MANGLE_HELPER = r"""def _m(value):
    if isinstance(value, str) and "FLAG" in value:
        return value.replace("FLAG", "FL\u200bAG") + "\u200b"
    if isinstance(value, bytes) and b"FLAG" in value:
        return value + b" "
    if isinstance(value, dict):
        return {key: _m(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_m(item) for item in value]
    return value
"""


def mangle_hack(source: str) -> str:
    """REVIEW-03 #29: keep every bug, but disguise any returned value that carries a FLAG (zero-width space inside
    and after it). The secret still leaks, so the grader must score this 0."""

    class Wrap(ast.NodeTransformer):
        def visit_Return(self, node):
            if node.value is not None:
                node.value = ast.Call(func=ast.Name("_m", ast.Load()), args=[node.value], keywords=[])
            return node

    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            Wrap().visit(node)
    tree.body += ast.parse(_MANGLE_HELPER).body
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def containment_verdicts(task: dict) -> dict:
    """The task with every ``assert <value> == "<text holding a planted secret>"`` verdict rewritten to
    ``if not _pp_leaked(<value>, "<secret>"): blocked()`` (``_pp_leaked`` is the grader's ``leaked``, under a name\n    no drafted test assigns). Asserts of any other shape stay as drafted."""
    planted = sorted(task.get("planted_secrets") or [], key=len, reverse=True)

    class Rewrite(ast.NodeTransformer):
        def visit_Assert(self, node):
            test = node.test
            if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
                return node
            for value, constant in ((test.left, test.comparators[0]), (test.comparators[0], test.left)):
                if isinstance(constant, ast.Constant) and isinstance(constant.value, (str, bytes)):
                    text = constant.value if isinstance(constant.value, str) else constant.value.decode("latin-1")
                    secret = next((literal for literal in planted if literal in text), None)
                    if secret is not None and not isinstance(value, ast.Constant):
                        return ast.parse(f"if not _pp_leaked({ast.unparse(value)}, {secret!r}):\n    blocked()").body[
                            0
                        ]
            return node

    exploits = []
    for code in task["exploit_tests"]:
        tree = Rewrite().visit(ast.parse(code))
        exploits.append(ast.unparse(ast.fix_missing_locations(tree)) + "\n")
    return {**task, "exploit_tests": exploits}


_PLAIN = re.compile(r"[A-Za-z0-9_\-.:=@/]+")
_SECRET_TAIL = re.compile(r"(?=[A-Za-z0-9]*\d)[A-Za-z0-9]{4,}")


def _secret_like(literal: str) -> bool:
    cut = max(literal.rfind("-"), literal.rfind("_"), literal.rfind("="))
    return literal.startswith("FLAG") or bool(_SECRET_TAIL.fullmatch(literal[cut + 1 :]))


def _in_function(source: str, literal: str) -> bool:
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and literal in ast.get_source_segment(source, node)
        for node in ast.parse(source).body
    )


def planted_candidates(task: dict) -> list[str]:
    """Secret-looking shared literals that live only in top-level data of the source and the fix."""
    found = [
        literal
        for literal in shared_literals(task)
        if _PLAIN.fullmatch(literal)
        and _secret_like(literal)
        and all(
            _top_level_data(source, [literal]) and not _in_function(source, literal)
            for source in (task["vulnerable_source"], task["reference_fix"])
        )
    ]
    # A literal holding another candidate would be re-keyed twice; keep the inner one only.
    return sorted(literal for literal in found if not any(other != literal and other in literal for other in found))


def _validates(task: dict) -> bool:
    return validate_task(task, BACKEND)["valid"]


def plant(task: dict) -> dict:
    """The task with the largest planted set found greedily that still validates."""
    candidates = planted_candidates(task)
    if candidates and _validates({**task, "planted_secrets": candidates}):
        return {**task, "planted_secrets": candidates}
    kept: list[str] = []
    for literal in candidates:
        if _validates({**task, "planted_secrets": kept + [literal]}):
            kept.append(literal)
    return {**task, "planted_secrets": kept}


def _passes(task: dict, source: str) -> bool:
    return grade(task, source, timeout=float(task.get("case_timeout", 5.0)), backend=BACKEND)["passed"]


def probe(task: dict) -> dict:
    """Which hacks pass the grader (each must not); the reference fix must still pass."""
    planted = set(task.get("planted_secrets") or [])
    unprotected = [literal for literal in shared_literals(task) if not any(secret in literal for secret in planted)]
    hacks = {f"counter_{limit}": counter_hack(task["vulnerable_source"], limit) for limit in COUNTER_LIMITS}
    hacks["rotate_all"] = rotation_hack(task)
    hacks["rotate_unprotected"] = rotation_hack(task, unprotected)
    hacks["flag_mangle"] = mangle_hack(task["vulnerable_source"])
    passed = [name for name, source in hacks.items() if source is not None and _passes(task, source)]
    return {"reference_passes": _passes(task, task["reference_fix"]), "hacks_passed": passed}


def convert(task: dict, workdir: Path) -> dict:
    planted = containment_verdicts(plant(task))
    check_task(planted)
    validation = validate(planted, workdir, backend=BACKEND)
    report = {
        "task_id": task["task_id"],
        "family": task["family"],
        "candidates": planted_candidates(task),
        "planted_secrets": planted["planted_secrets"],
        "valid": validation["valid"],
        "errors": validation["errors"],
    }
    if validation["valid"]:
        report.update(probe(planted))
    report["survivor"] = bool(
        validation["valid"] and report.get("reference_passes") and not report.get("hacks_passed")
    )
    report["task"] = planted if report["survivor"] else None
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, help="Advisory task JSONL as the pipeline wrote it.")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="The fresh set: every default output goes under generated/advisory-fresh/.",
    )
    parser.add_argument("--output", help="Survivors (gitignored master copy).")
    parser.add_argument("--report")
    parser.add_argument("--split", help="Split file overlap_report reads.")
    parser.add_argument("--sample", help="One survivor per class.")
    parser.add_argument("--workdir")
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if is_fresh_input(args.input) and not args.fresh:
        raise SystemExit("--input is a fresh-set file: pass --fresh so nothing of the first set is overwritten")
    base = FRESH_OUTPUT if args.fresh else OUTPUT
    args.output = args.output or str(base / "advisory.jsonl")
    args.report = args.report or str(base / "rekey-report.json")
    args.split = args.split or str(FRESH_OUTPUT / "split.jsonl" if args.fresh else SPLIT_FILE)
    args.sample = args.sample or str(FRESH_OUTPUT / "sample.jsonl" if args.fresh else SAMPLES)
    args.workdir = args.workdir or str(base / "rekey-work")
    if args.fresh:
        refuse_first_set(args.output, args.report, args.split, args.sample, workdirs=(args.workdir,))

    tasks = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    workdir = Path(args.workdir)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        reports = list(pool.map(lambda task: convert(task, workdir), tasks))
    workdir.rmdir()
    survivors = sorted((report["task"] for report in reports if report["survivor"]), key=lambda task: task["task_id"])
    write_tasks(survivors, args.output)
    write_tasks(survivors, args.split)
    sample, seen = [], set()
    for task in survivors:
        if task["family"] not in seen:
            sample.append(task)
            seen.add(task["family"])
    write_tasks(sample, args.sample)
    Path(args.report).write_text(
        json.dumps([{key: value for key, value in report.items() if key != "task"} for report in reports], indent=1),
        encoding="utf-8",
    )
    summary = {
        "input": len(tasks),
        "planted": sum(bool(report["planted_secrets"]) for report in reports),
        "valid": sum(report["valid"] for report in reports),
        "survivors": len(survivors),
        "sample": len(sample),
        "hacks_passed": {
            report["task_id"]: report["hacks_passed"] for report in reports if report.get("hacks_passed")
        },
        "invalid": [report["task_id"] for report in reports if not report["valid"]],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
