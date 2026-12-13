"""PatchProof CPU test support: the ``cpu`` marker and an isolated environment registry."""

import json
import sys
from pathlib import Path

import pytest

from competition.patchproof import generate
from competition.patchproof.datasets import DatasetUnavailableError, resolve_dataset_path
from competition.patchproof.tasks import PATCHPROOF_CANARY

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "cpu: CPU-only test (no GPU required)")


@pytest.fixture
def cached_dataset():
    """Use a verified full dataset without network access; skip only unavailable private snapshots."""

    def resolve(path):
        try:
            return resolve_dataset_path(path, local_files_only=True)
        except DatasetUnavailableError:
            pytest.skip(
                f"Pinned dataset {Path(path).name} is not in the local Hugging Face cache; cache it before this offline integration test"
            )

    return resolve


@pytest.fixture
def local_published_dataset(tmp_path, monkeypatch):
    """A benign local published task for orchestration tests that do not assert full-corpus properties."""
    task = {
        "task_id": "benign-echo-000",
        "family": "benign_echo",
        "vulnerability_class": "input preservation",
        "metric": "exploitfix",
        "split": "sealed",
        "canary": PATCHPROOF_CANARY,
        "vulnerable_source": "def echo(value):\n    return value\n",
        "reference_fix": "def echo(value):\n    return value\n",
        "interface_spec": {"echo": "Return the input unchanged."},
        "allowed_imports": [],
        "visible_tests": ["assert service.echo('hello') == 'hello'"],
        "functional_tests": ["assert service.echo(3) == 3"],
        "exploit_tests": ["assert service.echo('safe') == 'safe'", "assert service.echo(None) is None"],
    }
    path = tmp_path / "published-benign.jsonl"
    path.write_text(json.dumps(task) + "\n", encoding="utf-8")
    monkeypatch.setattr(generate, "PUBLISHED_SEALED", path)
    return path


@pytest.fixture
def isolated_registry():
    """Undo whatever env types the test registers, keeping other entries as the test left them."""
    registry = pytest.importorskip("halo.environments.registry")
    before = dict(registry._environment_registry)
    yield
    for name in set(registry._environment_registry) - set(before):
        del registry._environment_registry[name]
    registry._environment_registry.update(
        {k: v for k, v in before.items() if registry._environment_registry.get(k) is not v}
    )
