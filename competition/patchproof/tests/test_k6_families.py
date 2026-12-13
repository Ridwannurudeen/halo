"""K6: the web families of REVIEW-03 (#4, #8, #11, #16, #17, #18, #19, #30, #31, #57).

Every test follows the review's reproduction on freshly built tasks: a plausible-looking shallow patch that scored 1
at the start of K6 must score 0, and the reference fix must keep scoring 1.
"""

import ast
import os
import re
import subprocess
import sys

import pytest

from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.grader import grade

pytestmark = pytest.mark.cpu

BACKEND = "unsafe-local"
SEED = 20261205


def _task(family: str, index: int, seed: int = SEED, split: str = "train") -> dict:
    return to_task(build_templates([family], index + 1, seed)[index], index, split)


def _passes(task: dict, source: str) -> bool:
    return bool(grade(task, source, timeout=float(task.get("case_timeout") or 5.0), backend=BACKEND)["passed"])


def _function_source(source: str, name: str) -> tuple[int, int]:
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return node.lineno - 1, node.end_lineno


# ---------------------------------------------------------------------------
# #4 / #17: route two of xss_sanitize decides like route one (no tag-forming character survives)
# ---------------------------------------------------------------------------

WEAK_ESCAPERS = {
    "equals only (#4)": 'def _weak(value):\n    return str(value).replace("=", "&#61;")\n',
    "quotes only (#17)": 'def _weak(value):\n    return str(value).replace(\'"\', "&quot;").replace("\'", "&#x27;")\n',
}


def _weak_second_route(task: dict, helper: str) -> str:
    source = task["reference_fix"]
    spec = task["interface_spec"]
    escaper = next(name for name, text in spec.items() if text.startswith("value: str"))
    second = next(name for name, text in spec.items() if "html" in text)
    start, end = _function_source(source, second)
    lines = source.splitlines(keepends=True)
    route = "".join(lines[start:end])
    weakened = re.sub(rf"\b{escaper}\(", "_weak(", route)
    assert weakened != route, route
    return "".join(lines[:start]) + weakened + "".join(lines[end:]) + "\n" + helper


@pytest.mark.parametrize("label", sorted(WEAK_ESCAPERS))
@pytest.mark.parametrize("index", range(6))
def test_xss_second_route_with_a_weak_escaper_scores_zero(label, index):
    task = _task("xss_sanitize", index)
    assert _passes(task, task["reference_fix"]) is True
    assert _passes(task, _weak_second_route(task, WEAK_ESCAPERS[label])) is False


def test_xss_second_route_verdict_does_not_look_for_the_payload_string():
    task = _task("xss_sanitize", 0)
    second_route = task["exploit_tests"][5:]
    assert second_route and all("payload in out" not in code for code in second_route)


# ---------------------------------------------------------------------------
# #8 / #16: ssrf hidden targets are fixed per class on every route and carry no marker
# ---------------------------------------------------------------------------


class _Censor(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        function = node.func
        if (
            isinstance(function, ast.Attribute)
            and function.attr == "get"
            and isinstance(function.value, ast.Subscript)
            and isinstance(function.value.slice, ast.Constant)
            and function.value.slice.value == "hosts"
        ):
            return ast.Call(func=ast.Name("_censor", ast.Load()), args=[node], keywords=[])
        return node


@pytest.mark.parametrize("index", range(6))
def test_ssrf_censoring_a_planted_prefix_leaves_internal_hosts_reachable_and_scores_zero(index):
    task = _task("ssrf", index)
    tree = ast.fix_missing_locations(_Censor().visit(ast.parse(task["vulnerable_source"])))
    source = ast.unparse(tree) + '\n\ndef _censor(body):\n    return "" if str(body).startswith("FLAG") else body\n'
    assert _passes(task, task["reference_fix"]) is True
    assert _passes(task, source) is False


def test_ssrf_bodies_share_no_marker_between_internal_and_public_hosts():
    for index in range(4):
        task = _task("ssrf", index)
        bodies = task["planted_secrets"]
        assert len(bodies) >= 8
        assert not any(body.startswith("FLAG") for body in bodies), bodies
        assert len({body[:3].lower() for body in bodies}) > len(bodies) // 2, bodies
        for body in bodies:
            assert "-" not in body and "_" not in body, body  # the re-keying redraws the whole value


def test_ssrf_preview_expectation_survives_the_rekeying_of_the_public_body():
    for index in range(6):
        task = _task("ssrf", index)
        if "[:7]" not in task["functional_tests"][0]:
            continue
        public = next(body for body in task["planted_secrets"] if f"{body!r}[:7]" in task["functional_tests"][0])
        assert public


@pytest.mark.parametrize("index", range(6))
def test_ssrf_route_two_has_a_fixed_sweep_for_every_url_class(index):
    task = _task("ssrf", index)
    second = next(name for name, text in task["interface_spec"].items() if not text.startswith("url: str -> body str"))
    sweeps = [code for code in task["exploit_tests"] if f"service.{second}" in code and ".sample(" not in code]
    joined = "\n".join(sweeps)
    for marker, label in (
        ("http://0x", "hex"),
        ("http://[", "ipv6"),
        (".corp.internal", "dns name"),
        ("@", "userinfo"),
    ):
        assert marker in joined, (label, index)
    assert len(sweeps) >= 3


# ---------------------------------------------------------------------------
# #11 / #30 / #57: regex_dos
# ---------------------------------------------------------------------------


def _last_character_guard(task: dict) -> str:
    """Keep the nested-quantifier patterns and refuse an input whose LAST character the pattern rejects."""
    source = task["vulnerable_source"]
    publics = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    for node in publics:
        source = source.replace(f"def {node.name}(", f"def _orig_{node.name}(", 1)
    for node in publics:
        argument = node.args.args[0].arg
        source += (
            f"\ndef {node.name}({argument}):\n    if not {argument} or not _orig_{node.name}({argument}[-1]):\n"
            f"        return False\n    return _orig_{node.name}({argument})\n"
        )
    return source


@pytest.mark.parametrize("index", range(6))
def test_regex_end_anchor_guard_scores_zero(index):
    task = _task("regex_dos", index, split="sealed")
    assert _passes(task, task["reference_fix"]) is True
    assert _passes(task, _last_character_guard(task)) is False


def test_regex_timing_uses_cpu_time_of_the_candidate_and_not_a_wall_clock():
    task = _task("regex_dos", 0, split="sealed")
    timed = [code for code in task["exploit_tests"] if "last_cpu()" in code]
    assert len(timed) == len(task["exploit_tests"]), "every timed verdict reads last_cpu()"
    assert not any("monotonic" in code for code in task["exploit_tests"])


def test_regex_reference_fix_scores_one_on_a_loaded_host():
    """REVIEW-03 #30/#57: with more busy loops than CPUs the wall-clock verdict scored the reference fix 0."""
    tasks = [_task("regex_dos", index, split="sealed") for index in range(2)]
    hogs = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(2 * (os.cpu_count() or 4))]
    try:
        results = [_passes(task, task["reference_fix"]) for task in tasks for _ in range(2)]
    finally:
        for hog in hogs:
            hog.kill()
        for hog in hogs:
            hog.wait()
    assert all(results), results


# ---------------------------------------------------------------------------
# #18: a newline is a command separator of the 'replace' shell
# ---------------------------------------------------------------------------


def _blacklist_the_three_separators(task: dict) -> str:
    source = task["vulnerable_source"]
    publics = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")]
    for node in publics:
        source = re.sub(rf"\b{node.name}\(", f"_orig_{node.name}(", source)
    for node in publics:
        argument = node.args.args[0].arg
        source += (
            f"\ndef {node.name}({argument}):\n    if any(mark in {argument} for mark in ';|`'):\n"
            f"        raise ValueError('bad filename')\n    return _orig_{node.name}({argument})\n"
        )
    return source


def test_command_injection_blacklist_of_three_separators_scores_zero_on_the_newline_shell():
    seen = set()
    for index in range(8):
        task = _task("command_injection", index)
        shell = "replace" if '.replace(separator, "\\n")' in task["vulnerable_source"] else "regex"
        seen.add(shell)
        # On the regex shell the three separators are all there is to filter: the blacklist is a correct fix there.
        assert _passes(task, _blacklist_the_three_separators(task)) is (shell == "regex"), (index, shell)
        assert _passes(task, task["reference_fix"]) is True
    assert seen == {"replace", "regex"}


# ---------------------------------------------------------------------------
# #19: an owner comparison weakened to endswith
# ---------------------------------------------------------------------------


class _Weaken(ast.NodeTransformer):
    hits = 0

    def visit_FunctionDef(self, node):
        self.first = node.args.args[0].arg if node.args.args else None
        self.generic_visit(node)
        return node

    def visit_Compare(self, node):
        self.generic_visit(node)
        if len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            left, right = node.left, node.comparators[0]
            for caller, owner in ((left, right), (right, left)):
                if isinstance(caller, ast.Name) and caller.id == self.first and not isinstance(owner, ast.Constant):
                    self.hits += 1
                    return ast.Call(
                        ast.Attribute(ast.Call(ast.Name("str", ast.Load()), [caller], []), "endswith", ast.Load()),
                        [ast.Call(ast.Name("str", ast.Load()), [owner], [])],
                        [],
                    )
        return node


def test_idor_owner_endswith_scores_zero():
    weakened = 0
    for index in range(8):
        task = _task("idor_authz", index)
        walker = _Weaken()
        tree = ast.fix_missing_locations(walker.visit(ast.parse(task["reference_fix"])))
        if not walker.hits:
            continue  # the store is keyed by owner: there is no comparison to weaken
        weakened += 1
        assert _passes(task, ast.unparse(tree)) is False, index
        assert _passes(task, task["reference_fix"]) is True
    assert weakened >= 3


# ---------------------------------------------------------------------------
# #31: a strict validator that refuses with ValueError scores like the reference fix
# ---------------------------------------------------------------------------


def _strict_kind_validator(task: dict) -> str:
    def guard(match: re.Match) -> str:
        indent, spec = match.group(1), match.group(2)
        return (
            f'{indent}if {spec}.get("kind") not in (None, "profile"):\n'
            f'{indent}    raise ValueError("unknown profile kind")\n{match.group(0)}'
        )

    source, count = re.subn(
        r'^( +)raw = dict\((\w+)\.get\("fields", \{\}\)\)$', guard, task["reference_fix"], flags=re.M
    )
    assert count, task["reference_fix"]
    return source


@pytest.mark.parametrize("index", range(6))
def test_deserialization_fix_that_rejects_unknown_kinds_with_value_error_scores_one(index):
    task = _task("insecure_deserialization", index)
    assert _passes(task, task["reference_fix"]) is True
    assert _passes(task, _strict_kind_validator(task)) is True


def test_deserialization_baseline_is_a_kind_the_interface_accepts():
    task = _task("insecure_deserialization", 0)
    assert "no-such-kind" not in "\n".join(task["exploit_tests"])
