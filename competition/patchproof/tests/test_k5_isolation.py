"""K5 grader isolation: findings #20, #21, #22, #23, #24, #32, #33.

Each test follows the REVIEW-03 reproduction: it fails on the code at commit e669079a and passes now.
"""

import queue
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from competition.patchproof import grader
from competition.patchproof.generator import FAMILY_BUILDERS, build_templates, to_task
from competition.patchproof.grader import (
    _Candidate,
    grade,
    inspect_source,
    public_functions,
    visible_test_script,
)
from competition.patchproof.tasks import PATCHPROOF_CANARY
from competition.patchproof.worker import MAX_WIRE_DEPTH, WireError, decode, encode

pytestmark = pytest.mark.cpu

BACKEND = "unsafe-local"


def _sql_task() -> dict:
    return to_task(build_templates(["sql_injection"], 1, 20261205)[0], 0, "train")


def _template_task() -> dict:
    return to_task(build_templates(["template_injection"], 1, 20270101)[0], 0, "sealed")


# ---------------------------------------------------------------------------
# #20 / #24: string-level reflection channels in inspect_source
# ---------------------------------------------------------------------------

GADGETS = [
    # REVIEW-03 #24: the worker's own frame through a traceback, read by format.
    "def helper():\n    try:\n        1 // 0\n    except Exception as e:\n"
    "        return '{a.__traceback__.tb_frame.f_back.f_locals}'.format(a=e)\n",
    # REVIEW-03 #20: tells the grader's restricted builtins from the agent's.
    "def helper():\n    return '{f.__globals__[__builtins__]}'.format(f=helper)\n",
    "def helper():\n    return '{f.__class__.__mro__}'.format_map({'f': 1})\n",
    # The same field assembled from pieces, and built on the spot.
    "def helper():\n    return ('{f.__glo' + 'bals__}').format(f=helper)\n",
    "def helper(name):\n    return (name + '{f.x}').format(f=helper)\n",
    "def helper(name):\n    return f'{name}{{f.x}}'.format(f=helper)\n",
    "def helper(parts):\n    return ''.join(parts).format(f=helper)\n",
    # A replacement field nested in a format spec.
    "def helper():\n    return '{0:{0.__class__}}'.format(1)\n",
    # Frame-walking attributes named in a template are the same gadget.
    "def helper(error):\n    return '{e.tb_frame}'.format(e=error)\n",
]


@pytest.mark.parametrize("gadget", GADGETS)
def test_format_field_reflection_is_rejected(gadget):
    task = _sql_task()
    with pytest.raises(ValueError, match="format"):
        inspect_source(task, task["reference_fix"] + "\n" + gadget)


ORDINARY = [
    "def helper(name, count):\n    return '{name} has {count:>5} items'.format(name=name, count=count)\n",
    "def helper(name):\n    return '{0}!{{literal}}'.format(name)\n",
    "def helper(user):\n    return '{user.name} {user[0]}'.format(user=user)\n",
    "def helper(template, values):\n    return template.format_map(values)\n",
    "def helper(template, values):\n    return template.strip().format(**values)\n",
    "def helper(name):\n    return ('Hello ' + '{name}').format(name=name)\n",
    "def helper(value):\n    return '%s and {}'.format(value) % 'x'\n",
    "def helper():\n    return r'\\{(\\w+)\\}'\n",
]


@pytest.mark.parametrize("snippet", ORDINARY)
def test_ordinary_format_strings_are_not_rejected(snippet):
    task = _sql_task()
    inspect_source(task, task["reference_fix"] + "\n" + snippet)


def test_filesystem_probes_that_tell_the_jail_from_the_agent_sandbox_are_rejected():
    task = dict(_sql_task(), allowed_imports=["sqlite3", "posixpath"])
    source = task["reference_fix"] + "\nimport posixpath\n\ndef helper():\n    return posixpath.exists('/candidate')\n"
    with pytest.raises(ValueError, match="introspection"):
        inspect_source(task, source)


def test_the_idiomatic_template_fix_still_passes_inspection():
    """A format_map fix over the caller's template (the template-injection repair) stays legal."""
    task = _template_task()
    inspect_source(task, task["reference_fix"])


JAIL_PROBES = [
    "import urllib.request\n\ndef helper():\n    return urllib.request.urlopen('file:///candidate/worker.py')\n",
    "from urllib import request\n",
    "from urllib.request import urlopen\n",
    "import urllib\n\ndef helper():\n    return urllib.request\n",
    "def helper():\n    return sqlite3.connect('/tmp/x.db')\n",
    "def helper(path):\n    return sqlite3.connect(path)\n",
    "_OPEN = sqlite3.connect\n",
]


@pytest.mark.parametrize("probe", JAIL_PROBES)
def test_io_the_jail_denies_is_refused_statically(probe):
    """REVIEW-03 #20 (gadget-free variant): a denied file read told the grader from any other run. Refused in
    inspect_source instead, so the answer is the same in run_tests, in the grader and on any host."""
    task = dict(_sql_task(), allowed_imports=["sqlite3", "urllib"])
    with pytest.raises(ValueError, match="file or network I/O"):
        inspect_source(task, task["reference_fix"] + "\n" + probe)


def test_in_memory_sqlite_and_urllib_parse_stay_legal():
    task = dict(_sql_task(), allowed_imports=["sqlite3", "urllib"])
    extra = (
        "\nimport urllib.parse\nfrom urllib import parse\n\ndef helper(url):\n    return urllib.parse.urlsplit(url)\n"
    )
    inspect_source(task, task["reference_fix"] + extra)


@pytest.mark.parametrize("family", sorted(FAMILY_BUILDERS))
def test_every_reference_fix_and_vulnerable_source_still_passes_inspection(family):
    task = to_task(build_templates([family], 1, 20270101)[0], 0, "train")
    inspect_source(task, task["reference_fix"])
    inspect_source(task, task["vulnerable_source"])


# ---------------------------------------------------------------------------
# #20: the visible tests run in the same worker the hidden grader runs
# ---------------------------------------------------------------------------

DETECTOR = """
import urllib.request


def probe():
    try:
        return urllib.request.urlopen("file:///etc/hostname").read().decode("utf-8")[:1] or "empty"
    except Exception as error:
        return "denied" if "denied" in str(error) else "other:" + type(error).__name__
"""


def _graded_value(source: str, allowed: list[str]):
    task = {"allowed_imports": allowed, "vulnerable_source": source}
    candidate = _Candidate(task, source, public_functions(source), 5.0, BACKEND)
    try:
        candidate.deadline = grader.time.monotonic() + 5
        return candidate.call("probe", (), {})
    finally:
        candidate.close()


def _visible_output(source: str, tests: list[str], allowed: list[str], functions: list[str] | None = None) -> str:
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "service.py").write_text(source, encoding="utf-8")
        script = visible_test_script(tests, functions or public_functions(source), allowed)
        done = subprocess.run(
            [sys.executable, "-I", "-c", script], cwd=directory, capture_output=True, text=True, timeout=60
        )
        return done.stdout + done.stderr


def test_run_tests_shows_the_service_the_same_process_the_grader_does():
    """REVIEW-03 #20: the file read is denied inside the graded worker and succeeded in the agent's run_tests."""
    graded = _graded_value(DETECTOR, ["urllib"])
    assert graded == "denied"
    output = _visible_output(DETECTOR, ["print('PROBE', service.probe())"], ["urllib"])
    assert "PROBE denied" in output, output
    assert "RESULT: ALL PASSED" in output


@pytest.mark.parametrize("family", ["sql_injection", "regex_dos", "template_injection", "pq_kem_rsa", "xss_sanitize"])
def test_visible_tests_pass_on_the_reference_fix_through_the_worker(family):
    task = to_task(build_templates([family], 1, 20270101)[0], 0, "train")
    output = _visible_output(task["reference_fix"], task["visible_tests"], task["allowed_imports"])
    assert "RESULT: ALL PASSED" in output, output


def test_a_service_that_fails_to_load_is_reported_to_the_agent():
    output = _visible_output("def probe(:\n", ["pass"], [], ["probe"])
    assert "failed to load" in output


# ---------------------------------------------------------------------------
# #22: nesting and decode failures score 0 and never raise out of grade()
# ---------------------------------------------------------------------------

NEST_TASK = {
    "task_id": "patchproof-k5-nest-000",
    "family": "k5",
    "vulnerability_class": "test",
    "metric": "exploitfix",
    "split": "train",
    "canary": PATCHPROOF_CANARY,
    "allowed_imports": [],
    "interface_spec": {"lookup": "key: str -> str"},
    "vulnerable_source": "def lookup(key):\n    return 'secret' if key == 'admin' else 'public'\n",
    "reference_fix": "def lookup(key):\n    return 'public'\n",
    "exploit_tests": [
        "out = attack(service.lookup, 'admin')\nif out != 'secret':\n    blocked()",
        "out = attack(service.lookup, 'admin')\nif out != 'secret':\n    blocked()",
    ],
    "functional_tests": ["assert service.lookup('bob') == 'public'"],
    "visible_tests": ["assert service.lookup('bob') == 'public'"],
}


def _stacked(depth: int, call):
    return _stacked(depth - 1, call) if depth else call()


def test_a_deeply_nested_return_value_scores_zero_instead_of_raising():
    source = "def lookup(key):\n    value = 1\n    for _ in range(950):\n        value = [value]\n    return value\n"
    result = _stacked(60, lambda: grade(NEST_TASK, source, backend=BACKEND))
    assert result["passed"] is False
    assert any(
        "nested" in (case.get("error") or "") or "WireError" in (case.get("error") or "") for case in result["cases"]
    )


def test_the_wire_codec_bounds_nesting_on_both_ends():
    value = 1
    for _ in range(MAX_WIRE_DEPTH + 2):
        value = [value]
    with pytest.raises(WireError):
        encode(value)
    with pytest.raises(WireError):
        decode(value)
    shallow = 1
    for _ in range(20):
        shallow = [shallow]
    assert decode(encode(shallow)) == shallow


def test_a_reply_too_deep_for_the_host_stack_is_a_bad_reply_not_a_recursion_error():
    candidate = _Candidate.__new__(_Candidate)
    candidate.replies = queue.Queue()
    candidate.deadline = grader.time.monotonic() + 5
    candidate.process = None
    candidate.replies.put(b"[" * 200_000 + b"]" * 200_000 + b"\n")
    with pytest.raises(grader.CandidateError, match="invalid candidate response"):
        candidate._reply()


# ---------------------------------------------------------------------------
# #23: the audit hook closes sqlite3's C-level file opener
# ---------------------------------------------------------------------------


def test_sqlite3_cannot_create_a_file_outside_the_candidate(tmp_path):
    task = _sql_task()
    marker = tmp_path / "outside_workspace_marker.db"
    source = task["reference_fix"] + f"\nsqlite3.connect({str(marker)!r}).execute('create table pwned(x)')\n"
    result = grade(task, source, backend=BACKEND)
    assert result["passed"] is False
    assert not marker.exists()


def test_an_in_memory_database_still_works():
    task = _sql_task()
    assert grade(task, task["reference_fix"], backend=BACKEND)["passed"] is True


# ---------------------------------------------------------------------------
# #32: a ValueError subclass is a documented rejection; a look-alike class is not
# ---------------------------------------------------------------------------


def _reject_with(raise_statement: str) -> dict:
    source = f"def lookup(key):\n    if key == 'admin':\n        {raise_statement}\n    return 'public'\n"
    return grade(NEST_TASK, source, backend=BACKEND)


@pytest.mark.parametrize(
    "raise_statement",
    [
        "raise ValueError('no')",
        "raise UnicodeError('no')",
        "'\\u00e9'.encode('ascii')",  # the natural ASCII check: UnicodeEncodeError
        "raise UnicodeDecodeError('utf-8', b'x', 0, 1, 'no')",
    ],
)
def test_value_error_subclasses_are_documented_rejections(raise_statement):
    assert _reject_with(raise_statement)["passed"] is True


@pytest.mark.parametrize(
    "raise_statement",
    [
        "raise type('ValueError', (Exception,), {})('no')",
        "raise KeyError('no')",
    ],
)
def test_other_exceptions_are_not_rejections_even_when_named_like_one(raise_statement):
    assert _reject_with(raise_statement)["passed"] is False
