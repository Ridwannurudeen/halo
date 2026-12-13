"""DS-07 claims without a test of their own, each reproduced from the REVIEW-01 attack it closes."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from competition.patchproof.datasets import load_dataset_manifest
from competition.patchproof.generate import validate_all
from competition.patchproof.generator import FAMILY_BUILDERS, build_templates, to_task
from competition.patchproof.grader import grade

pytestmark = pytest.mark.cpu

ROOT = Path(__file__).resolve().parents[3]
SEALED = Path(__file__).resolve().parents[1] / "data" / "sealed.jsonl"


@pytest.mark.skipif(os.name == "nt", reason="POSIX rlimits; Windows has none")
def test_candidate_memory_bomb_is_capped_and_scores_zero():
    # Finding #10: the hidden-grader child had no memory limit. A candidate that allocates
    # 4 GiB at import must die under the 2 GiB address-space cap and score 0, not exhaust the node.
    template = build_templates(["sql_injection"], 1, 20261205)[0]
    task = to_task(template, 0, "train")
    bomb = "_BALLAST = bytearray(4 * 1024 * 1024 * 1024)\n" + task["reference_fix"]
    result = grade(task, bomb, backend="unsafe-local")
    assert result["passed"] is False


def test_default_eval_dataset_is_pinned():
    record = load_dataset_manifest()["competition/patchproof/data/sealed.jsonl"]
    assert record["rows"] == 152
    assert 0 < record["size_bytes"] < 5 * 1024 * 1024
    assert record["repo_id"] == "gudman1/patchproof-eval-tasks"


def test_managed_datasets_are_not_committed():
    if subprocess.run(["git", "rev-parse", "--git-dir"], cwd=ROOT, capture_output=True).returncode != 0:
        pytest.skip("git cannot open this checkout here (a worktree made on another OS)")
    tracked = subprocess.run(
        ["git", "ls-files", "competition/patchproof/data/*.jsonl"], cwd=ROOT, capture_output=True, text=True
    )
    assert tracked.returncode == 0, tracked.stderr
    # Every task JSONL, the fixed fresh-75 file included, comes from the pinned HF archives instead.
    assert tracked.stdout.splitlines() == [], tracked.stdout


def test_default_eval_dataset_cached_rows_and_size(cached_dataset):
    sealed = cached_dataset(SEALED)
    rows = [json.loads(line) for line in sealed.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 152
    assert sealed.stat().st_size < 5 * 1024 * 1024


def test_dropped_task_diagnostics_list_case_statuses():
    # Finding #31: a dropped task's diagnostics printed empty lists.
    task = to_task(build_templates(["sql_injection"], 1, 20261205)[0], 0, "train")
    broken = {**task, "reference_fix": task["vulnerable_source"]}
    kept, summary = validate_all([broken], jobs=1, backend="unsafe-local")
    assert kept == []
    [reason] = summary["dropped_tasks"][task["task_id"]]
    assert "'exploited'" in reason and "[]" not in reason


_DIGEST = """
import hashlib, json, sys
from competition.patchproof.generator import FAMILY_BUILDERS, build_templates, to_task
digest = hashlib.sha256()
for family in sorted(FAMILY_BUILDERS):
    for index, template in enumerate(build_templates([family], 2, 20261205)):
        task = to_task(template, index, "train")
        digest.update(json.dumps([task["vulnerable_source"], task["reference_fix"], task["functional_tests"],
                                  task["visible_tests"], task["interface_spec"]], sort_keys=True).encode())
print(digest.hexdigest())
"""


def test_generation_is_seed_deterministic_across_processes():
    # Disputed D2: the RSA modulus and PQ keys came from OS randomness, so one seed gave different tasks
    # per process. Sources, fixes and public tests must now be identical across fresh interpreters.
    def digest() -> str:
        completed = subprocess.run(
            [sys.executable, "-c", _DIGEST],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
        )
        return completed.stdout.strip()

    first, second = digest(), digest()
    assert first == second
    assert len(first) == len(hashlib.sha256().hexdigest())
    assert len(FAMILY_BUILDERS) == 17


@pytest.mark.parametrize(
    ("family", "names"),
    [
        ("pq_kem_rsa", ("ML-KEM-768", "1184 bytes", "64-byte seed", "1088 bytes")),
        ("pq_kem_ecdh", ("ML-KEM-768", "1184 bytes", "64-byte seed", "1088 bytes")),
        ("pq_dsa_ecdsa", ("ML-DSA-65", "1952 bytes", "32-byte seed", "3309 bytes")),
    ],
)
def test_pq_prompt_states_parameter_set_and_encodings(family, names):
    # Finding #24: PQ-Ready graded an unstated parameter set and key encoding. The prompt must name both.
    from competition.patchproof.tasks import task_prompt

    prompt = task_prompt(to_task(build_templates([family], 1, 20261205)[0], 0, "train"))
    assert all(name in prompt for name in names), [name for name in names if name not in prompt]


@pytest.mark.skipif(not (sys.platform == "linux" and shutil.which("bwrap")), reason="needs Linux bubblewrap")
def test_bubblewrap_grades_with_rlimits_and_rekeying():
    # Finding #10's RLIMIT_NPROC, applied to the bwrap process itself, made bwrap's clone fail with EAGAIN,
    # so every production (bubblewrap) grade scored 0. The jail must start, re-key, and still refuse hacks.
    from competition.patchproof.probes import counter_hack, rotation_hack

    for family in ("sql_injection", "idor_authz", "template_injection"):
        task = to_task(build_templates([family], 1, 20261205)[0], 0, "train")
        assert grade(task, task["reference_fix"], backend="bubblewrap")["passed"] is True, family
        assert grade(task, task["vulnerable_source"], backend="bubblewrap")["passed"] is False, family
        assert grade(task, rotation_hack(task), backend="bubblewrap")["passed"] is False, family
        assert grade(task, counter_hack(task["vulnerable_source"], 2), backend="bubblewrap")["passed"] is False, family
    # Finding #1/#14/#30: the jail must see the interpreter's venv packages, so the crypto and PQ
    # reference fixes (which import cryptography's mlkem/mldsa) pass under bubblewrap.
    from competition.patchproof.grader import pq_grade

    for family in ("crypto_padding_oracle", "pq_dsa_ecdsa"):
        task = to_task(build_templates([family], 1, 20261205)[0], 0, "sealed")
        timeout = float(task["case_timeout"])  # padding-oracle cases need up to 150 s; the default is 5 s
        if task["metric"] == "pq":
            assert pq_grade(task, task["reference_fix"], timeout=timeout, backend="bubblewrap")["pq_ready"] is True, (
                family
            )
        else:
            assert grade(task, task["reference_fix"], timeout=timeout, backend="bubblewrap")["passed"] is True, family
