"""Fresh cache writes are isolated while existing responses remain reusable offline."""

import io
import json
import sys
import zipfile

import pytest

from competition.patchproof.advisory import pipeline

pytestmark = pytest.mark.cpu


@pytest.fixture
def fresh_cache(tmp_path, monkeypatch):
    fresh, previous = tmp_path / "generated" / "advisory-fresh", tmp_path / "old-cache"
    previous.mkdir()
    monkeypatch.setattr(pipeline, "FRESH_OUTPUT", fresh)
    monkeypatch.setattr(pipeline, "FRESH_DATA", tmp_path / "data" / "advisory-fresh.jsonl")
    monkeypatch.setattr(pipeline, "CACHE", fresh / "cache")
    monkeypatch.setattr(pipeline, "CACHE_READ", previous)
    return fresh, previous


def test_fresh_cache_reads_legacy_without_copying_and_writes_only_fresh(fresh_cache):
    fresh, previous = fresh_cache
    old = previous / "drafts" / "old.json"
    old.parent.mkdir()
    old.write_text('{"content": "cached"}', encoding="utf-8")
    assert pipeline.cached("drafts", "old", lambda: pytest.fail("repeated paid request")) == {"content": "cached"}
    assert not (fresh / "cache").exists()
    assert pipeline.cached("drafts", "new", lambda: {"content": "new"}) == {"content": "new"}
    assert (fresh / "cache" / "drafts" / "new.json").exists()
    assert not (previous / "drafts" / "new.json").exists()


def test_fresh_cache_refuses_escape_before_fetch(fresh_cache):
    with pytest.raises(SystemExit, match="refusing to write"):
        pipeline.cached("../../../../escape", "new", lambda: pytest.fail("fetched before guard"))


def test_fresh_osv_zip_uses_existing_cache_offline(fresh_cache, monkeypatch):
    fresh, previous = fresh_cache
    monkeypatch.setattr(pipeline, "OFFLINE", True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("advisory.json", json.dumps({"id": "GHSA-aaaa-bbbb-cccc", "published": "2026-01-01"}))
    old = previous / "osv-dump" / "PyPI-all.zip"
    old.parent.mkdir()
    old.write_bytes(buffer.getvalue())
    assert pipeline.osv_listing_ids() == ["GHSA-aaaa-bbbb-cccc"]
    assert not fresh.exists()


def test_fresh_output_override_is_refused_before_any_write(fresh_cache, monkeypatch):
    _, previous = fresh_cache
    monkeypatch.setattr(pipeline, "OUTPUT", previous)
    with pytest.raises(SystemExit, match="refusing to write"):
        pipeline.write_outputs([], 12)
    assert not list(previous.iterdir())


@pytest.mark.parametrize("task_id", ["../escape", "absolute"])
def test_validation_rejects_task_ids_that_escape_workdir(tmp_path, task_id):
    workdir = tmp_path / "work"
    if task_id == "absolute":
        task_id = str(tmp_path / "absolute-escape")
    with pytest.raises(ValueError, match="task_id"):
        pipeline.validate({"task_id": task_id, "reference_fix": "def f():\n    return 1\n"}, workdir)
    assert not workdir.exists()


def test_main_selects_mode_caps_queries_and_releases_run_lock(tmp_path, monkeypatch):
    previous = tmp_path / "old-cache"
    fresh = tmp_path / "generated" / "advisory-fresh"
    for name in ("OUTPUT", "SPLIT_FILE", "SAMPLES", "CACHE_READ", "OFFLINE", "SCRAPE_CAP_FALLBACK"):
        monkeypatch.setattr(pipeline, name, getattr(pipeline, name))
    monkeypatch.setattr(pipeline, "CACHE", previous)
    monkeypatch.setattr(pipeline, "FRESH_OUTPUT", fresh)
    monkeypatch.setattr(pipeline, "load_keys", lambda: {})
    monkeypatch.setattr(pipeline, "cached", lambda kind, key, fetch: fetch())
    monkeypatch.setattr(pipeline, "used_advisories", set)
    seen = []

    def discover(keys, ledger, max_searches, osv_listing=False):
        seen.append((dict(ledger.caps), max_searches, osv_listing, pipeline.OUTPUT))
        return []

    monkeypatch.setattr(pipeline, "discover", discover)
    for flags in (["--fresh"], []):
        monkeypatch.setattr(sys, "argv", ["pipeline", "discover", "--offline", *flags])
        pipeline.main()
        assert not (previous / "ledger.lock").exists()
    assert seen == [(pipeline.FRESH_CAPS, 66, True, fresh), (pipeline.CAPS, 38, False, pipeline.DEFAULT_OUTPUT)]
    assert (pipeline.OUTPUT, pipeline.SPLIT_FILE, pipeline.SAMPLES) == (
        pipeline.DEFAULT_OUTPUT,
        pipeline.DEFAULT_SPLIT_FILE,
        pipeline.DEFAULT_SAMPLES,
    )
