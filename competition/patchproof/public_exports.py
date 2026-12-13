"""Allowlisted evaluation artifacts for the public results Space."""

import hashlib
import json
import re
import shutil
from pathlib import Path

from competition.patchproof.eval_statistics import write_comparison_exports
from competition.patchproof.tasks import PUBLIC_FIELDS

CANARY = re.compile(r"patchproof-[\w-]*canary", re.IGNORECASE)
TOOLS = {
    "read_file": ("path",),
    "write_file": ("path", "content"),
    "list_files": ("directory",),
    "run_code": ("code",),
    "run_tests": (),
    "submit_patch": ("path",),
}
SUMMARY_FIELDS = (
    "env_type",
    "model",
    "adapter",
    "num_examples",
    "num_samples",
    "subset_per_family",
    "max_turns",
    "contract_sha256",
    "benchmark_version",
    "seed",
    "mode",
    "role",
    "fresh_seed",
    "submit_rate",
    "truncation_rate",
    "exploitfix@1",
    "pq_ready@1",
    "exploitfix_strict@1",
    "pq_ready_strict@1",
    "exploitfix_episodes",
    "pq_episodes",
    "generation_errors",
    "unbucketed_episodes",
    "tokenizer_source",
    "dataset_tag",
    "dataset_sha256",
    "training_config_name",
    "by_metric",
    "by_family",
)


def redact(value):
    if isinstance(value, str):
        return CANARY.sub("[redacted]", value)
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, dict):
        return {CANARY.sub("[redacted]", key): redact(item) for key, item in value.items()}
    return value


def dataset_sha256(tasks: list[dict]) -> str:
    pairs = sorted([task["task_id"], task["vulnerable_source"]] for task in tasks)
    return hashlib.sha256(json.dumps(pairs, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def public_messages(messages: list[dict]) -> list[dict]:
    result = []
    pending = []
    for message in messages:
        if message.get("role") == "assistant":
            pending = []
            projected = {"role": "assistant"}
            for field in ("tool_calls", "cut_tool_calls"):
                calls = []
                for call in message.get(field) or []:
                    function = call.get("function") or {}
                    name = function.get("name")
                    if name not in TOOLS:
                        continue
                    arguments = function.get("arguments", {})
                    if isinstance(arguments, str):
                        try:
                            arguments = json.loads(arguments)
                        except ValueError:
                            arguments = {}
                    if not isinstance(arguments, dict):
                        arguments = {}
                    calls.append(
                        {
                            "id": call.get("id"),
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": {key: arguments[key] for key in TOOLS[name] if key in arguments},
                            },
                        }
                    )
                    if field == "tool_calls" and call.get("id") is not None:
                        pending.append(call["id"])
                if calls:
                    projected[field] = calls
            if len(projected) > 1:
                result.append(projected)
        elif message.get("role") == "tool" and message.get("tool_call_id") in pending:
            pending.remove(message["tool_call_id"])
            result.append(
                {"role": "tool", "tool_call_id": message["tool_call_id"], "content": str(message.get("content", ""))}
            )
    return redact(result)


def project_run(rows: list[dict], records: list[dict], fresh_seed: int | None) -> tuple[list, list, list]:
    tasks = []
    for row in rows:
        task = row.get("task", row)
        if isinstance(task, str):
            task = json.loads(task)
        tasks.append(
            redact({**{key: task[key] for key in PUBLIC_FIELDS if key != "canary"}, "fresh_seed": fresh_seed})
        )
    task_map = {task["task_id"]: task for task in tasks}
    episodes, verdicts = [], []
    seen = set()
    for record in records:
        if record.get("type") != "episode":
            continue
        task_id = str(record["id"])
        if task_id not in task_map:
            raise ValueError(f"episode has no public task: {task_id}")
        sample = record.get("sample_index", 0)
        if type(sample) is not int or sample < 0 or (task_id, sample) in seen:
            raise ValueError("invalid or duplicate episode sample index")
        seen.add((task_id, sample))
        info = record.get("info") or {}
        metric = record.get("group") or info.get("metric") or task_map[task_id]["metric"]
        if metric != task_map[task_id]["metric"]:
            raise ValueError("episode metric differs from public task")
        failed = bool(record.get("generation_error"))
        source = None if failed else info.get("graded_patch_source")
        projected = {"metric": metric}
        for key in ("exploitfix", "pq_ready", "exploitfix_strict", "pq_ready_strict"):
            value = info.get(key, 0)
            if value not in (0, 1):
                raise ValueError("nonbinary episode verdict")
            projected[key] = 0 if failed else int(value)
        projected.update(
            patch_submitted=not failed and bool(info.get("patch_submitted")),
            completed=not failed and bool(info.get("completed")),
            patchproof_graded_source=None if failed else info.get("patchproof_graded_source"),
            graded_patch_source=source,
        )
        episodes.append(
            redact(
                {
                    "type": "episode",
                    "id": task_id,
                    "sample_index": sample,
                    "group": metric,
                    "generation_error": failed,
                    "truncated": bool(record.get("truncated")),
                    "stats": {"deadline_cut": bool((record.get("stats") or {}).get("deadline_cut"))},
                    "info": projected,
                    "messages": public_messages(record.get("messages") or []),
                }
            )
        )
        cases = (
            [{key: case[key] for key in ("kind", "index", "status")} for case in info.get("patchproof_cases", [])]
            if not failed
            else []
        )
        verdicts.append(
            {
                "id": task_id,
                "sample_index": sample,
                "graded_source": projected["patchproof_graded_source"],
                "grade_stage": "grading_error" if failed else info.get("patchproof_grade_stage", "grading_error"),
                "cases": sorted(cases, key=lambda case: (case["kind"], case["index"])),
            }
        )
    return tasks, episodes, verdicts


def breakdown(tasks: list[dict], episodes: list[dict]) -> tuple[dict, dict]:
    def counts(selected, metric, operational=False):
        good = [episode for episode in selected if not episode["generation_error"]]
        key = "pq_ready" if metric == "pq" else "exploitfix"
        n = len(selected)
        solved = sum(episode["info"][key] for episode in good)
        strict = sum(episode["info"][key + "_strict"] for episode in good)
        block = {
            "episodes": n,
            "solved": solved,
            "rate": solved / n if n else None,
            "strict_solved": strict,
            "strict_rate": strict / n if n else None,
        }
        if operational:
            submitted = sum(episode["info"]["patch_submitted"] for episode in good)
            truncated = sum(episode["truncated"] for episode in selected)
            block.update(
                submitted=submitted,
                submit_rate=submitted / n if n else None,
                truncated=truncated,
                truncation_rate=truncated / n if n else None,
                generation_errors=sum(episode["generation_error"] for episode in selected),
            )
        return block

    by_metric = {
        metric: counts([e for e in episodes if e["group"] == metric], metric, True) for metric in ("exploitfix", "pq")
    }
    task_map = {task["task_id"]: task for task in tasks}
    by_family = {}
    for task in tasks:
        family, metric = task["family"], task["metric"]
        if family not in by_family:
            selected = [e for e in episodes if task_map[e["id"]]["family"] == family]
            by_family[family] = {"metric": metric, **counts(selected, metric)}
    return by_metric, by_family


def write_public_run(output_dir: Path, rows: list[dict], records: list[dict], summary: dict) -> dict:
    tasks, episodes, verdicts = project_run(rows, records, summary["fresh_seed"])
    by_metric, by_family = breakdown(tasks, episodes)
    additions = {
        "dataset_tag": "published" if summary["fresh_seed"] is None else f"fresh{summary['fresh_seed']}",
        "dataset_sha256": dataset_sha256(tasks),
        "by_metric": by_metric,
        "by_family": by_family,
        "training_config_name": Path(summary["training_config"]).name if summary.get("training_config") else None,
    }
    public = {key: summary[key] for key in SUMMARY_FIELDS if key in summary}
    public.update(additions)
    public["judged_subset"] = {
        key: summary["judged_subset"][key]
        for key in ("status", "headline", "items_planned", "items_scored", "items_skipped")
    }
    if public["judged_subset"]["status"] == "empty":
        if episodes:
            public["judged_subset"]["status"] = "degraded"
        elif public["judged_subset"]["items_skipped"]:
            public["judged_subset"]["status"] = "partial"
    # UNCAPPED is carried by tokenizer_source; free-form headlines remain private.
    destination = output_dir / "public" / "runs" / output_dir.name
    destination.mkdir(parents=True, exist_ok=True)
    for stale in destination.glob("summary-seed*.json"):
        stale.unlink()
    for name, data in (
        ("public_tasks.jsonl", tasks),
        ("public_trajectories.jsonl", episodes),
        ("public_verdicts.jsonl", verdicts),
    ):
        text = "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in data)
        (output_dir / name).write_text(text, encoding="utf-8", newline="\n")
        (destination / name).write_text(text, encoding="utf-8", newline="\n")
    name = f"summary-seed{summary['seed']}-{summary['mode']}-{additions['dataset_tag']}.json"
    (destination / name).write_text(json.dumps(redact(public), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return additions


def export_comparison_bundle(run_dirs: list[Path], destination: Path) -> None:
    """Assemble only public artifacts, then compute paired intervals without model calls."""
    resolved = [path.resolve() for path in run_dirs]
    if len(set(resolved)) != len(resolved):
        raise ValueError("duplicate run directories")
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("public export destination must be empty")
    sources = []
    names = set()
    for run in resolved:
        source = run if run.parent.name == "runs" else run / "public" / "runs" / run.name
        if not (source / "public_tasks.jsonl").is_file():
            raise ValueError(f"run has no sanitized export: {run}")
        if run.name in names:
            raise ValueError("public run directory names must be unique")
        names.add(run.name)
        sources.append((source, run.name))
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for source, name in sources:
        target = destination / "runs" / name
        target.mkdir(parents=True)
        for filename in ("public_tasks.jsonl", "public_trajectories.jsonl", "public_verdicts.jsonl"):
            shutil.copyfile(source / filename, target / filename)
        summaries = list(source.glob("summary-seed*.json"))
        if len(summaries) != 1:
            raise ValueError("expected exactly one public summary per run")
        shutil.copyfile(summaries[0], target / summaries[0].name)
        copied.append(target)
    write_comparison_exports(copied, destination)
