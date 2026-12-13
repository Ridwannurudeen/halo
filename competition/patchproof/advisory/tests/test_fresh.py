"""The ``--fresh`` set: exclusion of the first set's advisories, the stricter cutoff checks, output paths that
never touch the first set, the OSV listing, the Firecrawl-cap fallback and the in-flight Nebius reservation.
No network: every cache and output path is redirected to ``tmp_path``."""

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

from competition.patchproof.advisory import bwrap_revalidate, pipeline, rekey

pytestmark = pytest.mark.cpu

FIRST_SET_PATHS = {path.resolve() for path in pipeline.FIRST_SET_FILES}


def _task(advisory_id, aliases):
    return {"advisory": {"id": advisory_id, "aliases": aliases}}


@pytest.fixture
def first_set(tmp_path, monkeypatch):
    """A first set on disk: eval rows (``task`` as a JSON string), bare task rows, the backup report, backup
    drafts and a backup OSV record carrying an alias."""
    root, cache, backup = tmp_path / "root", tmp_path / "cache", tmp_path / "backup"
    monkeypatch.setattr(pipeline, "ROOT", root)
    monkeypatch.setattr(pipeline, "CACHE", cache)
    monkeypatch.setattr(pipeline, "FIRST_SET_BACKUP", backup)
    data = root / "competition" / "patchproof" / "data" / "advisory.jsonl"
    data.parent.mkdir(parents=True)
    data.write_text(json.dumps({"task": json.dumps(_task("GHSA-2222-3333-4444", ["CVE-2026-1"]))}) + "\n")
    master = root / "competition" / "patchproof" / "generated" / "advisory" / "advisory.jsonl"
    master.parent.mkdir(parents=True)
    master.write_text(json.dumps(_task("GHSA-5555-6666-7777", [])) + "\n")
    (backup / "advisory").mkdir(parents=True)
    (backup / "advisory" / "report.json").write_text(json.dumps([{"advisory": "GHSA-8888-9999-cccc"}]))
    (backup / "cache" / "drafts").mkdir(parents=True)
    (backup / "cache" / "drafts" / "GHSA-ffff-gggg-hhhh-zai-org_GLM-5.4-0.json").write_text("{}")
    (backup / "cache" / "osv").mkdir(parents=True)
    osv = backup / "cache" / "osv" / pipeline._cache_path("osv", "GHSA-ffff-gggg-hhhh").name
    osv.write_text(json.dumps({"id": "GHSA-ffff-gggg-hhhh", "aliases": ["CVE-2026-9"]}))
    return cache


def test_used_advisories_covers_ids_aliases_and_backup_drafts(first_set):
    used = pipeline.used_advisories()
    assert {
        "GHSA-2222-3333-4444",
        "CVE-2026-1",
        "GHSA-5555-6666-7777",
        "GHSA-8888-9999-cccc",
        "GHSA-ffff-gggg-hhhh",
        "CVE-2026-9",
    } <= used


def test_fresh_drafts_in_the_live_cache_are_not_excluded(first_set):
    # Regression: the fresh pilot drafts into the live cache/drafts; a rerun must not count them as used.
    (first_set / "drafts").mkdir(parents=True)
    (first_set / "drafts" / "GHSA-jjjj-mmmm-pppp-zai-org_GLM-5.4-0.json").write_text("{}")
    assert "GHSA-jjjj-mmmm-pppp" not in pipeline.used_advisories()


def test_used_advisories_refuses_a_missing_backup(first_set, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "FIRST_SET_BACKUP", tmp_path / "nowhere")
    with pytest.raises(SystemExit, match="backup"):
        pipeline.used_advisories()


def _candidate(advisory_id, published, aliases=()):
    return {"id": advisory_id, "published": published, "aliases": list(aliases), "class": "ssrf"}


def test_exclude_used_drops_shared_ids_and_aliases_and_keeps_the_newest():
    candidates = [
        _candidate("GHSA-aaaa-aaaa-aaaa", "2026-01-01"),
        _candidate("GHSA-bbbb-bbbb-bbbb", "2026-01-02", ["CVE-2026-5"]),
        _candidate("GHSA-cccc-cccc-cccc", "2026-01-03", ["CVE-2026-7"]),
        _candidate("GHSA-dddd-dddd-dddd", "2026-01-04", ["CVE-2026-7"]),
    ]
    kept = pipeline.exclude_used(candidates, {"GHSA-aaaa-aaaa-aaaa", "CVE-2026-5"})
    assert [candidate["id"] for candidate in kept] == ["GHSA-dddd-dddd-dddd"]


def test_resolve_rejects_early_nvd_dates_and_old_cves(monkeypatch):
    def record(advisory_id, aliases=(), nvd=None):
        return {
            "id": advisory_id,
            "aliases": list(aliases),
            "published": "2025-09-01T00:00:00Z",
            "affected": [{"package": {"ecosystem": "PyPI", "name": "pkg"}}],
            "database_specific": {"cwe_ids": ["CWE-918"], "nvd_published_at": nvd},
        }

    records = {
        "GHSA-aaaa-bbbb-cccc": record("GHSA-aaaa-bbbb-cccc", nvd="2025-07-30T00:00:00Z"),
        "GHSA-cccc-dddd-ffff": record("GHSA-cccc-dddd-ffff", aliases=["CVE-2024-99"]),
        "GHSA-ffff-gggg-hhhh": record("GHSA-ffff-gggg-hhhh", aliases=["CVE-2025-99"], nvd="2025-08-06T00:00:00Z"),
    }
    monkeypatch.setattr(pipeline, "osv_record", lambda advisory_id, ledger: records[advisory_id])
    assert pipeline.resolve("GHSA-aaaa-bbbb-cccc", None, fresh=True) == (None, "nvd published before cutoff")
    assert pipeline.resolve("GHSA-cccc-dddd-ffff", None, fresh=True) == (None, "CVE alias from 2024 or earlier")
    facts, reason = pipeline.resolve("GHSA-ffff-gggg-hhhh", None, fresh=True)
    assert reason == "ok" and facts["class"] == "ssrf"


def test_osv_listing_keeps_post_cutoff_ghsa_only(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CACHE", tmp_path)
    monkeypatch.setattr(pipeline, "OFFLINE", True)
    with pytest.raises(pipeline.NotCached):
        pipeline.osv_listing_ids()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for advisory_id, published in [
            ("GHSA-mmmm-mmmm-mmmm", "2026-02-01T00:00:00Z"),
            ("GHSA-cccc-cccc-cccc", "2025-08-06T00:00:00Z"),
            ("GHSA-pppp-pppp-pppp", "2025-08-05T23:00:00Z"),
            ("PYSEC-2026-1", "2026-02-01T00:00:00Z"),
        ]:
            archive.writestr(f"{advisory_id}.json", json.dumps({"id": advisory_id, "published": published}))
    (tmp_path / "osv-dump").mkdir()
    (tmp_path / "osv-dump" / "PyPI-all.zip").write_bytes(buffer.getvalue())
    assert pipeline.osv_listing_ids() == ["GHSA-cccc-cccc-cccc", "GHSA-mmmm-mmmm-mmmm"]


ADVISORY = {
    "id": "GHSA-test-test-test",
    "class": "ssrf",
    "url": "https://example.invalid/advisory",
    "summary": "SSRF in the URL fetcher",
    "details": "The fetcher follows redirects to internal addresses. " * 10,
}


def _cap_reached(url, keys, ledger):
    raise pipeline.BudgetExceeded("firecrawl cap 290 reached")


def test_scrape_cap_drops_without_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CACHE", tmp_path)
    monkeypatch.setattr(pipeline, "scrape", _cap_reached)
    report = pipeline.build_one(ADVISORY, {}, None, {}, [])
    assert report["errors"] == ["scrape: firecrawl cap 290 reached"] and "source" not in report


def test_scrape_cap_falls_back_to_osv_text_with_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CACHE", tmp_path)
    monkeypatch.setattr(pipeline, "scrape", _cap_reached)
    monkeypatch.setattr(pipeline, "SCRAPE_CAP_FALLBACK", True)
    seen = []
    monkeypatch.setattr(pipeline, "draft_messages", lambda advisory, markdown: seen.append(markdown) or [])
    report = pipeline.build_one(ADVISORY, {}, None, {}, [])
    assert report["source"] == "osv-details" and not report["errors"]
    assert seen == [pipeline.trim_markdown(f"# {ADVISORY['summary']}\n\n{ADVISORY['details']}")]


def test_fresh_paths_never_equal_first_set_paths():
    fresh = [pipeline.FRESH_OUTPUT, pipeline.FRESH_DATA]
    for path in fresh:
        assert path.resolve() not in FIRST_SET_PATHS
        assert not any(protected in path.resolve().parents for protected in FIRST_SET_PATHS)
    with pytest.raises(SystemExit):
        pipeline.refuse_first_set(pipeline.SPLIT_FILE)
    with pytest.raises(SystemExit):
        pipeline.refuse_first_set(pipeline.OUTPUT / "rekey-report.json")
    pipeline.refuse_first_set(pipeline.FRESH_OUTPUT / "advisory.jsonl", pipeline.FRESH_DATA)


def test_pipeline_main_fresh_rebinds_outputs(first_set, monkeypatch):
    for name in ("OUTPUT", "SPLIT_FILE", "SAMPLES", "SCRAPE_CAP_FALLBACK", "OFFLINE", "CACHE_READ"):
        monkeypatch.setattr(pipeline, name, getattr(pipeline, name))
    monkeypatch.setattr(pipeline, "FRESH_OUTPUT", first_set.parent / "advisory-fresh")
    monkeypatch.setattr(pipeline, "load_keys", lambda: {})
    state = first_set / "state"
    state.mkdir(parents=True)
    (state / "candidates-fresh.json").write_text(
        json.dumps([_candidate("GHSA-ffff-gggg-hhhh", "2026-01-01"), _candidate("GHSA-qqqq-qqqq-qqqq", "2026-01-02")])
    )
    monkeypatch.setattr(sys, "argv", ["pipeline", "discover", "--fresh", "--offline"])
    pipeline.main()
    # The owner's 10 Dec decision: the OSV-text fallback is disabled, so ``--fresh`` must leave it off.
    assert pipeline.OUTPUT == pipeline.FRESH_OUTPUT and pipeline.SCRAPE_CAP_FALLBACK is False
    for path in (pipeline.OUTPUT, pipeline.SPLIT_FILE, pipeline.SAMPLES):
        assert path.resolve() not in FIRST_SET_PATHS
        assert pipeline.FRESH_OUTPUT in path.parents or path == pipeline.FRESH_OUTPUT
    assert not (state / "candidates.json").exists()


def _run_main(module, monkeypatch, tmp_path, *flags):
    """Run ``module.main`` on an empty input with fresh outputs redirected to ``tmp_path``; return the paths written."""
    fresh = tmp_path / "advisory-fresh"
    (fresh / "rekey-work").mkdir(parents=True)
    monkeypatch.setattr(pipeline, "FRESH_OUTPUT", fresh)
    monkeypatch.setattr(module, "FRESH_OUTPUT", fresh)
    monkeypatch.setattr(rekey, "BACKEND", rekey.BACKEND)  # bwrap_revalidate.main sets it to bubblewrap
    written = []
    monkeypatch.setattr(module, "write_tasks", lambda tasks, path: written.append(Path(path)))
    source = fresh / "advisory.jsonl"
    source.write_text("")
    monkeypatch.setattr(sys, "argv", [module.__name__, "--input", str(source), *flags])
    module.main()
    return fresh, written


@pytest.mark.parametrize("module", [rekey, bwrap_revalidate])
def test_hardening_fresh_defaults_stay_in_the_fresh_dir(module, monkeypatch, tmp_path):
    fresh, written = _run_main(module, monkeypatch, tmp_path, "--fresh")
    assert written and all(fresh in path.parents for path in written)
    assert not any(path.resolve() in FIRST_SET_PATHS for path in written)


@pytest.mark.parametrize("module", [rekey, bwrap_revalidate])
def test_hardening_refuses_fresh_input_without_fresh(module, monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="--fresh"):
        _run_main(module, monkeypatch, tmp_path)


@pytest.mark.parametrize("module", [rekey, bwrap_revalidate])
def test_hardening_fresh_refuses_a_first_set_output(module, monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="first advisory set"):
        _run_main(module, monkeypatch, tmp_path, "--fresh", "--sample", str(pipeline.SAMPLES))


def test_nebius_reservations_hold_in_flight_cost(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.CAPS, "nebius_usd", 1.0)
    ledger = pipeline.Ledger(tmp_path / "ledger.json")
    ledger.reserve("nebius", 0.4)
    ledger.reserve("nebius", 0.4)
    with pytest.raises(pipeline.BudgetExceeded):
        ledger.reserve("nebius", 0.4)
    ledger.settle(0.4)
    ledger.settle(0.4, unsettled=True)
    assert ledger.inflight == pytest.approx(0.0)
    assert ledger.data["nebius_usd_unsettled"] == pytest.approx(0.4) and ledger.data["nebius_usd"] == 0.0
    ledger.reserve("nebius", 0.4)
    with pytest.raises(pipeline.BudgetExceeded):
        ledger.reserve("nebius", 0.3)


def test_nebius_timeout_keeps_its_estimate(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise TimeoutError("read timed out")

    monkeypatch.setattr(pipeline, "http_json", timeout)
    ledger = pipeline.Ledger(tmp_path / "ledger.json")
    with pytest.raises(TimeoutError):
        pipeline.nebius_chat(
            "m", [{"role": "user", "content": "x" * 100}], {"NEBIUS_API_KEY": ""}, ledger, {"m": (1e-6, 2e-6)}
        )
    assert ledger.inflight == pytest.approx(0.0)
    assert ledger.data["nebius_usd_unsettled"] > 16000 * 2e-6
