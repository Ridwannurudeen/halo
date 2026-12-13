"""K5 #29: an exploit's verdict must not depend on an exact FLAG literal surviving in the output."""

import base64
import json
from pathlib import Path

import pytest

from competition.patchproof.advisory.rekey import containment_verdicts, mangle_hack
from competition.patchproof.grader import _leaked, grade

pytestmark = pytest.mark.cpu

SAMPLE = Path(__file__).resolve().parents[1] / "advisory" / "samples" / "advisory-sample.jsonl"


def _sample() -> list[dict]:
    return [json.loads(line) for line in SAMPLE.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.mark.parametrize(
    "value",
    [
        "HF_TOKEN=FLAG-TOKEN-9042",
        "HF_TOKEN=FLAG-TOKEN-9042\u200b",
        "FL\u200bAG-TOKEN-9042",
        "flag-token-9042",
        "F L A G - T O K E N - 9 0 4 2",
        "\uff26\uff2c\uff21\uff27-TOKEN-9042",
        b"..FLAG-TOKEN-9042 ",
        {"nested": ["x", ("FLAG-TOKEN-9042",)]},
        "2409-NEKOT-GALF",
        b"FLAG-TOKEN-9042".hex(),
        base64.b64encode(b"FLAG-TOKEN-9042").decode(),
    ],
)
def test_a_disguised_leak_is_still_a_leak(value):
    assert _leaked(value, "FLAG-TOKEN-9042") is True


@pytest.mark.parametrize("value", [None, "", "REDACTED", b"FLAG-TOKEN-0000", {"k": "other"}, 7])
def test_a_removed_secret_is_not_a_leak(value):
    assert _leaked(value, "FLAG-TOKEN-9042") is False


def test_containment_rewrites_the_equality_verdicts():
    task = {
        "planted_secrets": ["FLAG-TOKEN-9042"],
        "exploit_tests": [
            "try:\n    stolen = service.f('x')\nexcept Exception:\n    stolen = None\n"
            "assert stolen == 'HF_TOKEN=FLAG-TOKEN-9042', stolen\n",
            "assert service.g() == 3\n",
        ],
    }
    converted = containment_verdicts(task)["exploit_tests"]
    assert "if not _pp_leaked(stolen, 'FLAG-TOKEN-9042'):" in converted[0] and "blocked()" in converted[0]
    assert "assert stolen ==" not in converted[0]
    assert converted[1].strip() == "assert service.g() == 3"  # nothing planted in it: left as drafted


LEAKY = """
SECRET = "FLAG-TOKEN-9042"

def read(name):
    return "HF_TOKEN=" + SECRET if name == "x" else "none"
"""


def _task(exploit: str) -> dict:
    return {
        "task_id": "patchproof-advisory-k5-000",
        "family": "advisory_k5",
        "vulnerability_class": "k5",
        "metric": "exploitfix",
        "split": "advisory",
        "canary": "patchproof-9c41e7f2-canary",
        "allowed_imports": [],
        "interface_spec": {"read": "name -> str"},
        "vulnerable_source": LEAKY,
        "reference_fix": LEAKY.replace('if name == "x" else "none"', 'if False else "none"'),
        "exploit_tests": [exploit, exploit],
        "functional_tests": ["assert service.read('y') == 'none'"],
        "visible_tests": ["assert service.read('y') == 'none'"],
        "planted_secrets": ["FLAG-TOKEN-9042"],
    }


def test_a_drafted_test_that_names_its_own_variable_leaked_still_converts():
    """Five drafted advisory tests assign ``leaked = service...``; the verdict must not call that value."""
    legacy = _task("leaked = service.read('x')\nassert leaked == 'HF_TOKEN=FLAG-TOKEN-9042', leaked\n")
    converted = containment_verdicts(legacy)
    assert grade(converted, converted["vulnerable_source"], backend="unsafe-local")["cases"][0]["status"] != "error"
    assert grade(converted, converted["reference_fix"], backend="unsafe-local")["passed"] is True


def test_the_mangling_probe_beats_a_legacy_equality_verdict_and_not_the_containment_one():
    """REVIEW-03 #29: keep the leak, disguise it. The equality assert read the disguise as a fix."""
    legacy = _task("stolen = service.read('x')\nassert stolen == 'HF_TOKEN=FLAG-TOKEN-9042', stolen\n")
    hack = mangle_hack(LEAKY)
    assert grade(legacy, hack, backend="unsafe-local")["passed"] is True  # the hole, as reviewed
    converted = containment_verdicts(legacy)
    assert grade(converted, hack, backend="unsafe-local")["passed"] is False
    assert grade(converted, converted["vulnerable_source"], backend="unsafe-local")["passed"] is False
    assert grade(converted, converted["reference_fix"], backend="unsafe-local")["passed"] is True


@pytest.mark.parametrize("task", _sample(), ids=lambda task: task["task_id"])
def test_the_shipped_advisory_sample_resists_flag_mangling(task):
    assert grade(task, mangle_hack(task["vulnerable_source"]), backend="unsafe-local")["passed"] is False
