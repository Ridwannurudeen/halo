"""Offline accounting regressions, including deterministic settlement interleaving."""

import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from competition.patchproof.advisory import pipeline

pytestmark = pytest.mark.cpu


def test_settlement_never_releases_budget_before_actual_usage(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.CAPS, "nebius_usd", 1.0)
    ledger = pipeline.Ledger(tmp_path / "ledger.json")
    settled = threading.Event()
    admitted = []
    original = ledger.settle

    def settle(*args, **kwargs):
        original(*args, **kwargs)
        settled.set()
        assert attempted.wait(5)

    def competitor():
        assert settled.wait(5)
        try:
            ledger.reserve("nebius", 0.6)
        except pipeline.BudgetExceeded:
            admitted.append(False)
        else:
            admitted.append(True)
        finally:
            attempted.set()

    attempted = threading.Event()
    monkeypatch.setattr(ledger, "settle", settle)
    monkeypatch.setattr(
        pipeline,
        "http_json",
        lambda *args, **kwargs: {
            "usage": {"prompt_tokens": 60, "completion_tokens": 0},
            "choices": [{"message": {"content": "ok"}}],
        },
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(competitor)
        try:
            assert pipeline.nebius_chat("m", [], {"NEBIUS_API_KEY": ""}, ledger, {"m": (0.01, 0.00003)}) == "ok"
            future.result(timeout=5)
            assert admitted == [False]
            assert ledger.data["nebius_usd"] == pytest.approx(0.6)
        finally:
            attempted.set()
            settled.set()


def test_reservation_is_durable_before_dispatch(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    ledger = pipeline.Ledger(path)

    def response(*args, **kwargs):
        assert json.loads(path.read_text())["nebius_usd_inflight_estimate"] > 0
        return {"usage": {"prompt_tokens": 1, "completion_tokens": 2}, "choices": [{"message": {"content": ""}}]}

    monkeypatch.setattr(pipeline, "http_json", response)
    pipeline.nebius_chat("m", [], {"NEBIUS_API_KEY": ""}, ledger, {"m": (1e-6, 2e-6)})
    saved = json.loads(path.read_text())
    assert saved["nebius_usd_inflight_estimate"] == pytest.approx(0)
    assert saved["nebius_usd"] == pytest.approx(5e-6)


def test_restart_counts_unreconciled_reservations(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.CAPS, "nebius_usd", 1.0)
    path = tmp_path / "ledger.json"
    ledger = pipeline.Ledger(path)
    ledger.reserve("nebius", 0.6)
    assert json.loads(path.read_text())["nebius_usd_inflight_estimate"] == pytest.approx(0.6)
    ledger.close()
    with pipeline.Ledger(path) as restarted:
        with pytest.raises(pipeline.BudgetExceeded):
            restarted.reserve("nebius", 0.6)
        assert restarted.data["nebius_usd_unsettled"] == pytest.approx(0.6)


def test_concurrent_ledgers_are_refused_and_close_releases_lock(tmp_path):
    path = tmp_path / "ledger.json"
    with pipeline.Ledger(path), pytest.raises(RuntimeError, match="lock"):
        pipeline.Ledger(path)
    with pipeline.Ledger(path) as ledger:
        ledger.reserve("tavily")


@pytest.mark.parametrize(
    "reply",
    [
        {},
        {"usage": {}},
        *(
            {"usage": {"prompt_tokens": value, "completion_tokens": 2}}
            for value in ("invalid", -1, 0.5, True, float("nan"))
        ),
    ],
)
def test_unusable_usage_keeps_conservative_reservation(tmp_path, monkeypatch, reply):
    with pipeline.Ledger(tmp_path / "ledger.json") as ledger:
        monkeypatch.setattr(pipeline, "http_json", lambda *args, **kwargs: reply)
        with pytest.raises((KeyError, ValueError)):
            pipeline.nebius_chat("m", [], {"NEBIUS_API_KEY": ""}, ledger, {"m": (1e-6, 2e-6)})
        assert ledger.data["nebius_usd_unsettled"] > 0
        assert ledger.inflight == pytest.approx(0)


def test_killed_process_leaves_lock_and_conservative_exposure(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.CAPS, "nebius_usd", 1.0)
    path = tmp_path / "ledger.json"
    code = (
        "import os, sys\nfrom pathlib import Path\n"
        "from competition.patchproof.advisory.pipeline import Ledger\n"
        "ledger = Ledger(Path(sys.argv[1]))\nledger.reserve('nebius', 0.6)\nos._exit(0)\n"
    )
    subprocess.run([sys.executable, "-c", code, str(path)], cwd=pipeline.ROOT, check=True)
    with pytest.raises(RuntimeError, match="lock"):
        pipeline.Ledger(path)
    # The child has exited; emulate the documented explicit stale-lock recovery.
    path.with_suffix(".lock").unlink()
    with pipeline.Ledger(path) as restarted, pytest.raises(pipeline.BudgetExceeded):
        restarted.reserve("nebius", 0.6)


def test_failed_reservation_save_prevents_dispatch_and_future_admission(tmp_path, monkeypatch):
    path = tmp_path / "ledger.json"
    with pipeline.Ledger(path) as ledger:
        ledger.add(osv=1)
        before = path.read_bytes()

        def fail_replace(*args):
            raise OSError("simulated disk failure")

        monkeypatch.setattr(pipeline.os, "replace", fail_replace)
        monkeypatch.setattr(
            pipeline, "http_json", lambda *args, **kwargs: pytest.fail("dispatched without durable reservation")
        )
        with pytest.raises(OSError, match="simulated disk failure"):
            pipeline.nebius_chat("m", [], {"NEBIUS_API_KEY": ""}, ledger, {"m": (1e-6, 2e-6)})
        with pytest.raises(RuntimeError, match="write failed"):
            ledger.reserve("nebius", 0.01)
        assert path.read_bytes() == before
        assert not path.with_suffix(".tmp").exists()


def test_double_close_cannot_remove_new_owner_lock(tmp_path):
    path = tmp_path / "ledger.json"
    old = pipeline.Ledger(path)
    old.close()
    with pipeline.Ledger(path):
        old.close()
        with pytest.raises(RuntimeError, match="closed"):
            old.reserve("tavily")
        with pytest.raises(RuntimeError, match="lock"):
            pipeline.Ledger(path)


def test_bad_initial_ledger_releases_only_its_own_lock(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        pipeline.Ledger(path)
    assert not path.with_suffix(".lock").exists()
