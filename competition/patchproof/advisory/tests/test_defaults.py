"""Default discovery must match the original first-set implementation."""

import ast
import subprocess

import pytest

from competition.patchproof.advisory import pipeline

pytestmark = pytest.mark.cpu


@pytest.fixture
def parent():
    # A git-archive export or a shallow clone has no d5690b7a to compare against.
    history = subprocess.run(["git", "cat-file", "-e", "d5690b7a^{commit}"], cwd=pipeline.ROOT, capture_output=True)
    if history.returncode:
        pytest.skip("git history with d5690b7a is not available in this checkout")
    source = subprocess.run(
        ["git", "show", "d5690b7a:competition/patchproof/advisory/pipeline.py"],
        cwd=pipeline.ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    names = {"CAPS", "CLASS_QUERIES", "SEARCH_DOMAINS", "resolve", "search_queries"}
    nodes = [
        node
        for node in ast.parse(source).body
        if (isinstance(node, ast.FunctionDef) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)
        )
    ]
    namespace = dict(vars(pipeline))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "original-defaults", "exec"), namespace)
    return namespace


def test_default_caps_and_queries_equal_parent(parent):
    assert pipeline.CAPS == parent["CAPS"] == {"tavily": 190, "firecrawl": 290, "nebius_usd": 9.5}
    assert pipeline.search_queries() == parent["search_queries"]()
    assert len(pipeline.search_queries()) == 38
    assert len(pipeline.search_queries(fresh=True)) == 66


@pytest.mark.parametrize("published", ["2025-08-05", "2025-08-06", "2026-01-01"])
@pytest.mark.parametrize("nvd", [None, "2025-07-30", "2025-08-06"])
@pytest.mark.parametrize("alias", ["CVE-2024-9999", "CVE-2025-9999"])
def test_default_resolve_filters_equal_parent(parent, monkeypatch, published, nvd, alias):
    record = {
        "id": "GHSA-aaaa-bbbb-cccc",
        "aliases": [alias],
        "published": published,
        "affected": [{"package": {"ecosystem": "PyPI", "name": "fixture"}}],
        "database_specific": {"cwe_ids": ["CWE-918"], "nvd_published_at": nvd},
    }

    def fetch(advisory_id, ledger):
        return record

    monkeypatch.setattr(pipeline, "osv_record", fetch)
    parent["osv_record"] = fetch
    assert pipeline.resolve(record["id"], None) == parent["resolve"](record["id"], None)
