import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from competition.patchproof.eval_statistics import write_comparison_exports


def _run(root, seed=11, role="base", scores=(0, 1), fresh_seed=1011, samples=1, **settings):
    directory = root / f"{role}-{seed}"
    directory.mkdir()
    summary = {
        "seed": seed,
        "fresh_seed": fresh_seed,
        "mode": "base" if role == "base" else "adapter-test",
        "env_type": "patchproof",
        "model": role,
        "adapter": None if role == "base" else "test",
        "num_examples": len(scores),
        "num_samples": samples,
        "subset_per_family": 1,
        "max_turns": 20,
        "contract_sha256": "a" * 64,
        "dataset_tag": "published" if fresh_seed is None else f"fresh{fresh_seed}",
        "dataset_sha256": "b" * 64,
        "judged_subset": {"status": "complete", "headline": True},
        "tokenizer_source": "cache",
        **settings,
    }
    tasks, episodes = [], []
    for index, score in enumerate(scores):
        task_id = f"task-{index // samples}"
        if index % samples == 0:
            tasks.append(
                {
                    "task_id": task_id,
                    "metric": "exploitfix",
                    "family": "ssrf",
                    "fresh_seed": fresh_seed,
                    "vulnerable_source": "source",
                }
            )
        episodes.append(
            {
                "type": "episode",
                "id": task_id,
                "sample_index": index % samples,
                "generation_error": False,
                "info": {
                    "metric": "exploitfix",
                    "exploitfix": score,
                    "pq_ready": 0,
                    "exploitfix_strict": score,
                    "pq_ready_strict": 0,
                },
            }
        )
    summary["dataset_sha256"] = hashlib.sha256(
        json.dumps(
            sorted([t["task_id"], t["vulnerable_source"]] for t in tasks), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    (directory / f"summary-seed{seed}-{summary['mode']}.json").write_text(json.dumps(summary))
    (directory / "public_tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (directory / "public_trajectories.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
    return directory


def _read(root, name):
    return json.loads((root / name).read_text())


def test_fresh_single_samples_use_wilson_and_paired_mcnemar(tmp_path):
    runs = [_run(tmp_path, scores=(0, 0, 0, 0)), _run(tmp_path, role="tuned", scores=(1, 1, 1, 1))]
    output = tmp_path / "out"
    write_comparison_exports(runs, output)
    base = _read(output, "aggregate-base.json")["exploitfix"]
    assert base["ci_method"] == "wilson" and base["ci_unit"] == "task"
    assert base["episodes"] == 4 and base["ci_low"] == 0 and base["ci_high"] > 0
    row = next(
        r for r in _read(output, "paired_comparison.json") if r["seed"] == "pooled" and r["metric"] == "exploitfix"
    )
    assert row["complete_seeds_pooled"] == 1 and row["compatible"]
    assert row["tuned_wins"] == 4 and row["mcnemar_exact_p"] == 0.125
    assert row["delta"] == row["delta_ci_low"] == row["delta_ci_high"] == 1


def test_repeated_samples_and_published_tasks_are_clustered_deterministically(tmp_path):
    runs = [
        _run(tmp_path, scores=(0, 0, 1, 1), samples=2),
        _run(tmp_path, seed=22, scores=(0, 0, 1, 1), samples=2, fresh_seed=1022),
    ]
    output = tmp_path / "out"
    write_comparison_exports(runs, output)
    first = (output / "aggregate-base.json").read_bytes()
    block = _read(output, "aggregate-base.json")["exploitfix"]
    assert block["ci_method"] == "cluster_bootstrap"
    write_comparison_exports(list(reversed(runs)), output)
    assert (output / "aggregate-base.json").read_bytes() == first
    published = _run(tmp_path, seed=33, fresh_seed=None)
    write_comparison_exports([published], output)
    assert _read(output, "aggregate-base.json")["exploitfix"]["ci_method"] == "cluster_bootstrap"


def test_mismatched_pairs_fail_closed_and_partial_pairs_do_not_pool(tmp_path):
    runs = [_run(tmp_path), _run(tmp_path, role="tuned", max_turns=12)]
    output = tmp_path / "out"
    write_comparison_exports(runs, output)
    rows = _read(output, "paired_comparison.json")
    row = next(r for r in rows if r["seed"] == 11 and r["metric"] == "exploitfix")
    assert not row["compatible"] and "different max_turns" in row["incompatibility_reasons"]
    assert row["paired_episodes"] == 0 and row["base_unmatched"] == row["tuned_unmatched"] == 2
    assert all(r["complete_seeds_pooled"] == 0 for r in rows if r["seed"] == "pooled")
    partial = tmp_path / "partial"
    partial.mkdir()
    runs = [_run(partial), _run(partial, role="tuned", judged_subset={"status": "partial", "headline": True})]
    write_comparison_exports(runs, output)
    assert all(
        r["complete_seeds_pooled"] == 0 for r in _read(output, "paired_comparison.json") if r["seed"] == "pooled"
    )


@pytest.mark.parametrize("version, paired_episodes", [(1, 2), (2, 0)])
def test_comparison_pairs_only_matching_benchmark_versions(tmp_path, version, paired_episodes):
    base = _run(tmp_path)
    tuned = _run(tmp_path, role="tuned", benchmark_version=version)
    output = tmp_path / "out"
    write_comparison_exports([base, tuned], output)
    rows = [r for r in _read(output, "paired_comparison.json") if r["metric"] == "exploitfix"]
    assert [r["paired_episodes"] for r in rows] == [paired_episodes, paired_episodes]
    assert [r["compatible"] for r in rows] == [version == 1, version == 1]
    if version == 2:
        assert rows[0]["incompatibility_reasons"] == ["different benchmark_version"]
        assert rows[1]["complete_seeds_pooled"] == 0


def test_comparison_refuses_cross_seed_benchmark_version_mixing(tmp_path):
    base = _run(tmp_path)
    new_base = _run(tmp_path, seed=12, fresh_seed=1012, benchmark_version=2)
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="different evaluation settings"):
        write_comparison_exports([base, new_base], output)
    assert not output.exists()


@pytest.mark.parametrize("version", [None, True, 3, "2"])
def test_comparison_rejects_invalid_benchmark_versions(tmp_path, version):
    run = _run(tmp_path, benchmark_version=version)
    with pytest.raises(ValueError, match="benchmark_version"):
        write_comparison_exports([run], tmp_path / "out")


def test_duplicates_and_different_aggregate_settings_are_refused(tmp_path):
    run = _run(tmp_path)
    with pytest.raises(ValueError, match="Duplicate role and seed"):
        write_comparison_exports([run, run], tmp_path / "out")
    other = _run(tmp_path, seed=22, max_turns=12)
    with pytest.raises(ValueError, match="different evaluation settings"):
        write_comparison_exports([run, other], tmp_path / "out")
    trajectory = run / "public_trajectories.jsonl"
    with trajectory.open("a") as stream:
        stream.write(trajectory.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="Duplicate public episode"):
        write_comparison_exports([run], tmp_path / "out")


def test_exports_pass_results_space_interval_loader(tmp_path):
    loader = Path(__file__).resolve().parents[4] / "results-space" / "loaders.py"
    if not loader.is_file():
        pytest.skip("results-space checkout is not present")
    spec = importlib.util.spec_from_file_location("patchproof_results_loader", loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    output = tmp_path / "out"
    write_comparison_exports([_run(tmp_path), _run(tmp_path, role="tuned")], output)
    aggregates, paired = module.load_exports(output)
    assert set(aggregates) == {"base", "tuned"}
    assert len(paired) == 8


@pytest.mark.parametrize(
    "change", [{"model": "other"}, {"adapter": "other"}, {"judged_subset": {"status": "complete", "headline": False}}]
)
def test_role_aggregation_refuses_model_adapter_and_headline_changes(tmp_path, change):
    runs = [_run(tmp_path), _run(tmp_path, seed=22, **change)]
    with pytest.raises(ValueError, match="different evaluation settings"):
        write_comparison_exports(runs, tmp_path / "out")


def test_missing_settings_and_task_hash_mismatch_fail_closed(tmp_path):
    run = _run(tmp_path)
    path = next(run.glob("summary-seed*.json"))
    summary = json.loads(path.read_text())
    del summary["contract_sha256"]
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="required evaluation settings"):
        write_comparison_exports([run], tmp_path / "out")
    summary["contract_sha256"] = "a" * 64
    summary["dataset_sha256"] = "b" * 64
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="dataset_sha256"):
        write_comparison_exports([run], tmp_path / "out")


def test_explicit_merged_model_role_overrides_legacy_mode(tmp_path):
    runs = [_run(tmp_path), _run(tmp_path, role="tuned", mode="base", adapter=None)]
    path = next(runs[1].glob("summary-seed*.json"))
    summary = json.loads(path.read_text())
    summary["role"] = "tuned"
    path.write_text(json.dumps(summary))
    output = tmp_path / "out"
    write_comparison_exports(runs, output)
    assert _read(output, "aggregate-tuned.json")["exploitfix"]["episodes"] == 2
    assert next(r for r in _read(output, "paired_comparison.json") if r["seed"] == "pooled")["paired_episodes"] == 2


def test_public_statistics_count_generation_errors_as_zeroes(tmp_path):
    run = _run(tmp_path, scores=(1, 1))
    path = run / "public_trajectories.jsonl"
    episodes = [json.loads(line) for line in path.read_text().splitlines()]
    episodes[1]["generation_error"] = True
    path.write_text("".join(json.dumps(e) + "\n" for e in episodes))
    output = tmp_path / "out"
    write_comparison_exports([run], output)
    block = _read(output, "aggregate-base.json")["exploitfix"]
    assert (block["solved"], block["episodes"], block["rate"]) == (1, 2, 0.5)
    assert block["by_family"]["ssrf"]["rate"] == 0.5


def test_explicit_null_role_is_rejected(tmp_path):
    run = _run(tmp_path)
    path = next(run.glob("summary-seed*.json"))
    summary = json.loads(path.read_text())
    summary["role"] = None
    path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="Public run role must be base or tuned"):
        write_comparison_exports([run], tmp_path / "out")
