"""The pre-registered benchmark v2 analysis on synthetic public runs (no model, no GPU)."""

import hashlib
import json
import shutil

import pytest

from competition.patchproof import benchmark_v2_analysis as analysis

pytestmark = pytest.mark.cpu

SOURCES = {
    "crypto_ecb": ["def a(x):\n    return x\n", "A = 1\n\ndef b(y):\n    return y + A\n"],
    "ssrf": ["def fetch(url):\n    return url\n"],
    "pq_dsa_ecdsa": ["def sign(m):\n    return m\n"],
}


def tasks_for(seed):
    tasks = []
    for family, sources in SOURCES.items():
        for index in range(4):
            tasks.append(
                {
                    "task_id": f"patchproof-{family}-{index:03d}",
                    "family": family,
                    "metric": "pq" if family == "pq_dsa_ecdsa" else "exploitfix",
                    "vulnerable_source": sources[index % len(sources)] + f"# {seed} {index}\n",
                    "fresh_seed": seed,
                }
            )
    return tasks


def write_cell(root, arm, seed, solved):
    folder = root / arm / "eval_sweep" / f"seed-{seed}"
    folder.mkdir(parents=True)
    tasks = tasks_for(seed)
    digest = hashlib.sha256(
        json.dumps(sorted([t["task_id"], t["vulnerable_source"]] for t in tasks), separators=(",", ":")).encode()
    ).hexdigest()
    model, role = analysis.ARMS[arm]
    summary = {
        "seed": seed,
        "fresh_seed": seed,
        "benchmark_version": 2,
        "model": model,
        "adapter": None,
        "role": role,
        "env_type": "patchproof",
        "num_examples": len(tasks),
        "num_samples": 1,
        "subset_per_family": 4,
        "max_turns": 20,
        "contract_sha256": analysis.CONTRACT_SHA256,
        "dataset_tag": f"fresh{seed}-v2",
        "dataset_sha256": digest,
        "generation_errors": 0,
        "deadline_cut_rate": 0.0,
        "sandbox_fault_rate": 0.0,
        "tokenizer_source": "cache",
        "judged_subset": {"headline": True, "status": "complete"},
    }
    (folder / f"summary-seed{seed}-{arm}-fresh{seed}-v2.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "public_tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
    episodes = []
    for task in tasks:
        score = int(solved(task))
        info = {"metric": task["metric"], "exploitfix": 0, "pq_ready": 0, "exploitfix_strict": 0, "pq_ready_strict": 0}
        info["pq_ready" if task["metric"] == "pq" else "exploitfix"] = score
        episodes.append(
            {"type": "episode", "id": task["task_id"], "sample_index": 0, "generation_error": False, "info": info}
        )
    (folder / "public_trajectories.jsonl").write_text(
        "".join(json.dumps(e) + "\n" for e in episodes), encoding="utf-8"
    )


def session_record(arm):
    # The launcher's session.json, as the --benchmark-arm dry-run plans write it.
    return {
        "source_sha": analysis.LAUNCH_SHA,
        "status": "completed",
        "benchmark_v2": {
            "arm": arm,
            "model": analysis.ARMS[arm][0],
            "revision": analysis.REVISIONS[arm],
            "seeds": list(analysis.SEEDS),
            "archive_sha256": analysis.ARCHIVE_SHA256,
            "contract_sha256": analysis.CONTRACT_SHA256,
        },
    }


def build(root, monkeypatch):
    for arm in analysis.ARMS:
        (root / arm).mkdir()
        (root / arm / "session.json").write_text(json.dumps(session_record(arm)), encoding="utf-8")
    for seed in analysis.SEEDS:
        write_cell(root, "base", seed, lambda task: task["task_id"].endswith("000"))
        write_cell(root, "merged", seed, lambda task: not task["task_id"].endswith("003"))
    declared = {}
    for seed in analysis.SEEDS:
        [path] = (root / "base" / "eval_sweep" / f"seed-{seed}").glob("summary-seed*.json")
        declared[seed] = json.loads(path.read_text(encoding="utf-8"))["dataset_sha256"]
    monkeypatch.setattr(analysis, "DATASET_SHA256", declared)


def analyze(root):
    return analysis.analyze(root / "base" / "eval_sweep", root / "merged" / "eval_sweep")


def test_complete_comparison_reports_the_declared_tables(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    result = analyze(tmp_path)
    assert result["status"] == "COMPLETE" and not result["problems"]
    assert len(result["cells"]) == 6 and result["cells"][f"merged/seed-{analysis.SEEDS[0]}"]["solved"] == 9
    primary = result["primary"]
    # Per seed and exploit family: base solves item 0; merged solves items 0-2. Two families, three seeds.
    assert (primary["items"], primary["base"], primary["merged"]) == (24, 6, 18)
    assert (primary["wins"], primary["losses"], primary["ties"]) == (12, 0, 12)
    assert primary["p_value"] == pytest.approx(2 / 2**12)
    assert primary["outcome"] == "merged higher"
    assert result["pq_ready"]["items"] == 12 and result["pq_ready"]["wins"] == 6
    assert result["without_clustered_families"]["items"] == 12
    assert result["per_family"]["crypto_ecb"]["p_value"] is None
    assert result["per_family"]["ssrf"]["p_value"] == pytest.approx(2 / 2**6)
    assert set(result["per_seed"]) == {str(seed) for seed in analysis.SEEDS}
    crypto = result["skeleton_clustered"]["crypto_ecb"]
    assert crypto["skeletons"] == 2 and sum(row["items"] for row in crypto["rows"]) == 12
    assert crypto["skeletons_merged_higher"] == 2


def test_any_failed_cell_makes_the_result_incomplete(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    shutil.rmtree(tmp_path / "merged" / "eval_sweep" / f"seed-{analysis.SEEDS[1]}")
    output = tmp_path / "result.json"
    assert (
        analysis.main(
            ["--base", str(tmp_path / "base" / "eval_sweep"), "--merged", str(tmp_path / "merged" / "eval_sweep")]
            + ["--output", str(output)]
        )
        == 2
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["status"] == "INCOMPLETE" and result["primary"] is None and result["pq_ready"] is None
    assert all(entry["p_value"] is None for entry in result["per_family"].values())
    assert len(result["cells"]) == 5


def test_items_other_than_the_declared_ones_are_refused(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    monkeypatch.setitem(analysis.DATASET_SHA256, analysis.SEEDS[2], "0" * 64)
    result = analyze(tmp_path)
    assert result["status"] == "INCOMPLETE" and result["primary"] is None


def test_a_v1_or_mismatched_cell_is_refused(tmp_path, monkeypatch):
    build(tmp_path, monkeypatch)
    folder = tmp_path / "base" / "eval_sweep" / f"seed-{analysis.SEEDS[0]}"
    [path] = folder.glob("summary-seed*.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    summary["benchmark_version"] = 1
    path.write_text(json.dumps(summary), encoding="utf-8")
    result = analyze(tmp_path)
    assert result["status"] == "INCOMPLETE"
    assert any("benchmark_version" in problem for problem in result["problems"])


@pytest.mark.parametrize(
    ("arm", "change"),
    [
        ("merged", {"source_sha": "0" * 40}),
        ("base", {"benchmark_v2": {**session_record("base")["benchmark_v2"], "archive_sha256": "0" * 64}}),
        ("merged", {"benchmark_v2": {**session_record("merged")["benchmark_v2"], "revision": "main"}}),
        ("base", {"benchmark_v2": session_record("merged")["benchmark_v2"]}),
        ("base", None),
    ],
)
def test_a_session_other_than_the_declared_launch_is_refused(tmp_path, monkeypatch, arm, change):
    build(tmp_path, monkeypatch)
    path = tmp_path / arm / "session.json"
    if change is None:
        path.unlink()
    else:
        path.write_text(json.dumps({**session_record(arm), **change}), encoding="utf-8")
    result = analyze(tmp_path)
    assert result["status"] == "INCOMPLETE" and result["primary"] is None
    assert any(problem.startswith(f"{arm} session:") for problem in result["problems"])
    assert len(result["cells"]) == 6
