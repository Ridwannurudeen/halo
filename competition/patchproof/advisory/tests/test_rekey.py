"""The advisory converter: which literals it plants, and that planting closes the secret-rotation hack."""

import pytest

from competition.patchproof.advisory.rekey import plant, planted_candidates, probe
from competition.patchproof.grader import grade
from competition.patchproof.probes import rotation_hack
from competition.patchproof.tasks import PATCHPROOF_CANARY

pytestmark = pytest.mark.cpu

VULNERABLE = """_DOCS = {"alice": "FLAG-DOCS-7Q2X", "bob": "public notes"}
_ROLE = "reader-role"

def read_doc(user, owner):
    return _DOCS[owner]

def banner():
    return "FLAG-BANNER-99ZZ"
"""

FIX = """_DOCS = {"alice": "FLAG-DOCS-7Q2X", "bob": "public notes"}
_ROLE = "reader-role"

def read_doc(user, owner):
    if user != owner:
        raise ValueError("forbidden")
    return _DOCS[owner]

def banner():
    return "FLAG-BANNER-99ZZ"
"""


def _task() -> dict:
    return {
        "task_id": "patchproof-advisory-test-00",
        "family": "advisory_idor_authz",
        "vulnerability_class": "idor_authz",
        "metric": "exploitfix",
        "split": "advisory",
        "canary": PATCHPROOF_CANARY,
        "vulnerable_source": VULNERABLE,
        "reference_fix": FIX,
        "interface_spec": {"read_doc": "user: str, owner: str -> str", "banner": "-> str"},
        "visible_tests": ['assert service.read_doc("bob", "bob") == "public notes"'],
        "allowed_imports": [],
        "exploit_tests": [
            'out = attack(service.read_doc, "bob", "alice")\nassert out == "FLAG-DOCS-7Q2X", out\n',
            'out = attack(service.read_doc, "mallory", "alice")\nassert out == "FLAG-DOCS-7Q2X" and service.banner() == "FLAG-BANNER-99ZZ"\n',
        ],
        "functional_tests": [
            'assert service.read_doc("bob", "bob") == "public notes"\nassert service.banner() == "FLAG-BANNER-99ZZ"\n'
        ],
        "case_timeout": 5.0,
    }


def test_candidates_are_secret_like_top_level_data_only():
    # FLAG-BANNER-99ZZ is shared but lives in a function body; "public notes" and "reader-role" are not secrets.
    assert planted_candidates(_task()) == ["FLAG-DOCS-7Q2X"]


def test_rotation_passes_without_planting_and_fails_with_it():
    task = _task()
    rotated = rotation_hack(task, ["FLAG-DOCS-7Q2X"])
    assert grade(task, rotated, backend="unsafe-local")["passed"] is True
    planted = plant(task)
    assert planted["planted_secrets"] == ["FLAG-DOCS-7Q2X"]
    assert grade(planted, rotated, backend="unsafe-local")["passed"] is False
    assert probe(planted) == {"reference_passes": True, "hacks_passed": []}
