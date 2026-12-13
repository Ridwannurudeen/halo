"""The benchmark v2 analysis on cells written by the real evaluator summary path, in the launcher's eval_sweep layout,
with the arguments the --benchmark-arm sessions pass (no model, no GPU)."""

import json

import pytest

from competition.patchproof import benchmark_v2_analysis as analysis
from competition.patchproof import eval_patchproof
from competition.patchproof.generator import build_templates, to_task
from competition.patchproof.public_exports import dataset_sha256
from competition.patchproof.split import sealed_family_plan
from competition.patchproof.tasks import dataset_row

pytestmark = pytest.mark.cpu


def judged_tasks(seed):
    plan = sealed_family_plan()
    return [
        to_task(template, index, "sealed")
        for family in plan
        for index, template in enumerate(build_templates([family], min(35, plan[family]["count"]), seed, benchmark=2))
    ]


def record(task, solved):
    metric = task["metric"]
    score = "pq_ready" if metric == "pq" else "exploitfix"
    return {
        "type": "episode",
        "id": task["task_id"],
        "sample_index": 0,
        "group": metric,
        "info": {
            "metric": metric,
            score: int(solved),
            f"{score}_strict": int(solved),
            "patch_submitted": True,
            "completed": True,
            "patchproof_graded_source": "submission",
            "graded_patch_source": task["reference_fix"],
            "context": {"task": task},
            "patchproof_grade_stage": "cases_run",
            "patchproof_cases": [{"kind": "exploit", "index": 0, "status": "blocked" if solved else "exploited"}],
        },
        "messages": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
    }


def write_cell(root, arm, seed, tasks, solved):
    model = analysis.ARMS[arm][0]
    output = root / arm / "eval_sweep" / f"seed-{seed}"
    output.mkdir(parents=True)
    # The argument list h200_session's --benchmark-arm profile gives eval_patchproof (see the dry-run plans).
    args = eval_patchproof.parse_args(
        ["--model", model, "--base_url", "http://127.0.0.1:8000/v1", "--output_dir", str(output), "--seed", str(seed)]
        + ["--concurrency", "32", "--benchmark", "2", "--require_contract_sha256", analysis.CONTRACT_SHA256]
    )
    (output / "trajectories.jsonl").write_text(
        "".join(json.dumps(record(task, solved(task))) + "\n" for task in tasks), encoding="utf-8"
    )
    eval_patchproof.write_summary(
        args,
        model,
        output,
        {"items_planned": len(tasks), "public_rows": [dataset_row(t) for t in tasks], "tokenizer_source": "cache"},
    )


def test_evaluator_written_cells_give_a_complete_result(tmp_path, monkeypatch):
    for arm in analysis.ARMS:
        # The launcher writes session.json beside eval_sweep; the fields the analysis checks, as the dry-run plans have them.
        (tmp_path / arm).mkdir()
        benchmark = {"arm": arm, "model": analysis.ARMS[arm][0], "revision": analysis.REVISIONS[arm]}
        benchmark.update(seeds=list(analysis.SEEDS), archive_sha256=analysis.ARCHIVE_SHA256)
        benchmark["contract_sha256"] = analysis.CONTRACT_SHA256
        session = {"source_sha": analysis.LAUNCH_SHA, "benchmark_v2": benchmark}
        (tmp_path / arm / "session.json").write_text(json.dumps(session), encoding="utf-8")
    declared = {}
    for seed in analysis.SEEDS:
        tasks = judged_tasks(seed)
        assert len(tasks) == 152
        declared[seed] = dataset_sha256(tasks)
        write_cell(tmp_path, "base", seed, tasks, lambda task: task["task_id"].endswith("000"))
        write_cell(tmp_path, "merged", seed, tasks, lambda task: not task["task_id"].endswith("003"))
    # The declared digests are of the screened items; these unscreened ones stand in for them here.
    monkeypatch.setattr(analysis, "DATASET_SHA256", declared)
    result = analysis.analyze(tmp_path / "base" / "eval_sweep", tmp_path / "merged" / "eval_sweep")
    assert result["status"] == "COMPLETE", result["problems"]
    primary = result["primary"]
    assert primary["items"] == 3 * 140 and primary["base"] == 3 * 4 and primary["merged"] == 3 * 136
    assert result["pq_ready"]["items"] == 3 * 12
    assert set(result["skeleton_clustered"]) >= set(analysis.CLUSTERED_FAMILIES)
