"""D8: the full fresh sealed plan, spare validation candidates and rolling concurrency."""

import json
from collections import Counter

import pytest

from competition.patchproof import eval_patchproof as ev
from competition.patchproof import generate
from competition.patchproof.overlap_report import compare_fresh, load_task_rows
from competition.patchproof.serving import compose_env

pytestmark = pytest.mark.cpu


def _valid(tasks, jobs, backend):
    return list(tasks), {"validated": len(tasks), "dropped_tasks": {}}


@pytest.mark.parametrize("seed", [20270101, 20270102, 20270103])
def test_full_fresh_plan_keeps_152_items_and_two_spares_per_family(seed, tmp_path, monkeypatch, cached_dataset):
    published = cached_dataset(generate.PUBLISHED_SEALED)
    seen = []

    def validate(tasks, jobs, backend):
        seen.extend(tasks)
        return _valid(tasks, jobs, backend)

    monkeypatch.setattr(generate, "validate_all", validate)
    fresh = ev.build_fresh_subset(seed, tmp_path, 35, jobs=1, published=published)
    rows = ev.load_rows(fresh["dataset"])
    expected = {"insecure_deserialization": 35, "path_traversal": 35, "ssrf": 35, "crypto_ecb": 35, "pq_dsa_ecdsa": 12}
    assert Counter(row["family"] for row in rows) == expected
    assert fresh["kept"] == 152 and fresh["planned"] == 162
    assert Counter(task["family"] for task in seen) == {family: count + 2 for family, count in expected.items()}
    overlap = compare_fresh(load_task_rows(published), [json.loads(row["task"]) for row in rows])
    assert overlap["skeleton_matches"] == 0


def test_full_fresh_plan_refuses_a_family_shortfall_after_retry(tmp_path, monkeypatch, local_published_dataset):
    def drop(tasks, jobs, backend):
        failures = {
            task["task_id"]: ["invalid"]
            for task in tasks
            if task["family"] == "ssrf" and int(task["task_id"].rsplit("-", 1)[1]) < 3
        }
        return [task for task in tasks if task["task_id"] not in failures], {
            "validated": len(tasks),
            "dropped_tasks": failures,
        }

    monkeypatch.setattr(generate, "validate_all", drop)
    with pytest.raises(ValueError, match="insufficient validated tasks"):
        ev.build_fresh_subset(20270101, tmp_path, 35, jobs=1, published=local_published_dataset)


def test_judged_defaults_are_the_two_hour_contract():
    args = ev.parse_args(["--model", "m"])
    assert args.time_budget == 6000 and args.subset_per_family == 35
    assert args.concurrency == 32 and args.wave_size is None and args.num_samples == 1
    assert ev.JUDGED_GRADE_BUDGET_S == 60 and ev.REQUEST_TIMEOUT_S == 600
    assert ev.EPISODE_STALL_GUARD_S == 1800
    assert ev.read_contract(ev.EVAL_CONTRACT)["request_timeout"] == 600
    assert compose_env("m")["VLLM_EXTRA_ARGS"] == "--max-num-seqs 64"


def test_all_items_enter_one_process_with_32_rolling_workers(tmp_path, monkeypatch):
    dataset = tmp_path / "sealed.jsonl"
    rows = [
        {"task_id": f"t{i}", "family": "ssrf", "metric": "exploitfix", "task": "{}", "prompt": "p"} for i in range(152)
    ]
    ev.write_rows(rows, dataset)
    monkeypatch.setattr(ev, "select_stratified", lambda rows, *args: rows)
    monkeypatch.setattr(ev, "_wave_env", lambda *args: ({}, "cache"))
    monkeypatch.setattr(ev, "wait_until_healthy", lambda *args, **kwargs: None)
    monkeypatch.setattr(ev, "check_served_model", lambda *args: None)
    seen = []

    class Captured(Exception):
        pass

    def run(command, timeout_s, checkout, env):
        seen.append(command)
        assert len(ev.load_rows(command[command.index("--dataset") + 1])) == 152
        assert command[command.index("--max_workers") + 1] == "32"
        assert command[command.index("--episode_deadline_s") + 1] == "1800.0"
        assert command[command.index("--request_timeout") + 1] == "600"
        assert 5900 < timeout_s < 6000
        raise Captured

    monkeypatch.setattr(ev, "_run_wave", run)
    with pytest.raises(Captured):
        ev.main(
            [
                "--model",
                "m",
                "--base_url",
                "http://host:8000/v1",
                "--no_fresh",
                "--dataset",
                str(dataset),
                "--sandbox_backend",
                "modal",
                "--output_dir",
                str(tmp_path / "out"),
            ]
        )
    assert len(seen) == 1
