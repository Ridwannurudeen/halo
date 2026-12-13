"""Predeclared paired-task analysis of four fixed-file draws per model."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

from competition.patchproof.eval_patchproof import task_request_seed

BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
SFT_MODEL = "gudman1/patchproof-gptoss20b-sft600-merged"
MASTER_SEEDS = (11, 22, 33, 44)
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 0
PAIR_SETTINGS = ("env_type", "max_turns", "subset_per_family", "fresh_seed", "tokenizer_source")


class IncompleteEvaluation(ValueError):
    """Collection stopped before required evidence was completely retained."""


def _is_sha256(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _read_jsonl(path: Path, journal: bool = False) -> list[dict]:
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    records = []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            if (
                journal
                and index == len(lines) - 1
                and not source.endswith("\n")
                and line.lstrip().startswith("{")
                and (
                    not line.rstrip().endswith("}")
                    or error.pos >= len(line.rstrip())
                    or error.msg.startswith("Unterminated string")
                )
            ):
                raise IncompleteEvaluation(f"Recovery journal ended during its final record: {path}") from error
            raise
    if any(not isinstance(record, dict) for record in records):
        raise ValueError(f"JSONL records must be objects: {path}")
    return records


def _load_run(directory: Path, model: str, task_sha256: str, task_count: int, contract_sha256: str) -> dict:
    summaries = sorted(directory.glob("summary-seed*.json"))
    if not summaries:
        raise IncompleteEvaluation(f"Run summary is missing: {directory}")
    if len(summaries) != 1:
        raise ValueError("Each run must have exactly one summary-seed*.json")
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    required = {
        "seed",
        "seed_namespace",
        "seed_stream",
        "model",
        "adapter",
        "num_examples",
        "num_samples",
        "contract_sha256",
        "task_file_sha256",
        *PAIR_SETTINGS,
    }
    if not isinstance(summary, dict) or required - summary.keys():
        raise ValueError("Run summary lacks required evaluation settings")
    if type(summary["seed"]) is not int or summary["seed"] not in MASTER_SEEDS:
        raise ValueError(f"Run seeds must be exactly {MASTER_SEEDS}")
    for name, expected in (
        ("seed_namespace", model),
        ("model", model),
        ("seed_stream", "patchproof-task-model-v1"),
        ("task_file_sha256", task_sha256),
        ("contract_sha256", contract_sha256),
        ("env_type", "patchproof"),
        ("max_turns", 20),
        ("subset_per_family", None),
        ("fresh_seed", None),
    ):
        if summary[name] != expected:
            raise ValueError(f"Run {name} differs from the declared fixed-file protocol")
    for name, expected in (("num_examples", task_count), ("num_samples", 1)):
        if type(summary[name]) is not int or summary[name] != expected:
            raise ValueError(f"Run {name} differs from the declared fixed-file protocol")
    if type(summary["max_turns"]) is not int or summary["max_turns"] < 1:
        raise ValueError("Run max_turns must be a positive integer")
    if summary["adapter"] is not None:
        raise ValueError("Run adapter must be null for the declared merged models")
    if summary["tokenizer_source"] not in ("cache", "hub", "local"):
        raise ValueError("Run tokenizer_source must prove the full contract was loaded")
    trajectories = directory / "trajectories.jsonl"
    if not trajectories.is_file():
        raise IncompleteEvaluation(f"Raw trajectories are missing: {directory}")
    return {"summary": summary, "records": _read_jsonl(trajectories)}


def _retry_binding(seed: int, model: str, task_id: str) -> dict:
    return {
        "schema": "patchproof-infrastructure-retry-v2",
        "attempt_id": json.dumps([seed, model, task_id, 0], ensure_ascii=True, separators=(",", ":")),
        "model": model,
        "task_id": task_id,
        "sample_index": 0,
        "master_seed": seed,
        "request_seed": task_request_seed(seed, model, task_id, 0, 0),
    }


def _retry_status(episode: dict, seed: int, model: str, interrupted: bool = False) -> tuple[list[dict], bool]:
    retries = episode.get("infrastructure_retries", [])
    if not isinstance(retries, list) or len(retries) > 2:
        raise ValueError("Infrastructure faults allow at most two logged retries")
    original = episode.get("original_graded_patch_source")
    if original is not None and (not isinstance(original, str) or not original):
        raise ValueError("The original graded patch source must be a nonempty string or null")
    if not retries and "infrastructure_original" not in episode:
        return retries, False
    if "original_graded_patch_source" not in episode:
        raise ValueError("Retry logs must preserve the original graded patch source, or null when no output existed")
    if episode.get("failure_origin") != "infrastructure" or episode.get("initial_failure_origin") != "infrastructure":
        raise ValueError("Infrastructure retry logs require an original infrastructure failure")
    initial_kind = episode.get("initial_failure_kind")
    if initial_kind not in ("host", "api", "sandbox"):
        raise ValueError("Infrastructure retry logs require a classified host, api or sandbox fault")
    initial = episode.get("infrastructure_original")
    if (
        not isinstance(initial, dict)
        or initial.get("id") != episode["id"]
        or type(initial.get("sample_index")) is not int
        or initial["sample_index"] != 0
    ):
        raise ValueError("Infrastructure retry logs must preserve the original attempt binding")
    if {"info", "stats", "truncated", "generation_error"} - initial.keys():
        raise ValueError("Infrastructure retry logs must preserve the original failure fields")
    if type(initial["truncated"]) is not bool:
        raise ValueError("The original attempt truncated flag must be boolean")
    initial_info = initial["info"] if initial["info"] is not None else {}
    initial_stats = initial["stats"] if initial["stats"] is not None else {}
    if not isinstance(initial_info, dict) or not isinstance(initial_stats, dict):
        raise ValueError("The original attempt info and stats must be objects")
    if (
        initial.get("failure_origin") in ("model", "candidate")
        or initial.get("final_failure_origin") in ("model", "candidate")
        or initial_info.get("candidate_timeout")
        or initial_info.get("policy_oversize")
        or initial_info.get("sandbox_fault") == "agent"
        or initial_stats.get("deadline_cut")
        or any(
            initial.get(key) or initial_info.get(key)
            for key in (
                "refusal",
                "format_error",
                "budget_exhausted",
                "context_overflow",
                "output_budget_exhausted",
                "request_timeout",
                "unrecovered_turn",
            )
        )
        or (
            initial.get("truncated")
            and not (
                initial.get("generation_error")
                or initial_info.get("grader_fault")
                or initial_info.get("episode_invalid")
                or initial_info.get("sandbox_fault") == "infra"
                or initial.get("infrastructure_fault")
            )
        )
    ):
        raise ValueError("Infrastructure retries cannot change an original model or candidate failure")
    if initial.get("failure_origin") != "infrastructure":
        raise ValueError("Infrastructure retry logs must preserve a classified original infrastructure fault")
    if initial_kind == "host":
        causes = initial_info.get("grader_infrastructure_faults")
        host_errno = initial_info.get("host_infrastructure_errno")
        if not (
            isinstance(causes, list)
            and causes
            and all(cause in ("bubblewrap failed", "worker startup failed") for cause in causes)
        ) and not (type(host_errno) is int and host_errno in (23, 24, 28)):
            raise ValueError("A host grader retry requires positive host infrastructure cause evidence")
    if initial_info.get("graded_patch_source") != original:
        raise ValueError("Infrastructure retry original saved output differs from the original attempt")
    binding = _retry_binding(seed, model, episode["id"])
    output_sha256 = hashlib.sha256(original.encode("utf-8")).hexdigest() if original is not None else None
    for index, retry in enumerate(retries, 1):
        if not isinstance(retry, dict) or type(retry.get("retry")) is not int or retry["retry"] != index:
            raise ValueError("Infrastructure retry numbers must be consecutive from one")
        for key, expected in binding.items():
            if type(retry.get(key)) is not type(expected) or retry[key] != expected:
                raise ValueError(f"Infrastructure retry {key} differs from its attempt binding")
        if retry.get("fault_class") not in ("host", "api", "sandbox"):
            raise ValueError("Infrastructure retry fault_class must be host, api or sandbox")
        if index == 1 and retry["fault_class"] != initial_kind:
            raise ValueError("Infrastructure retry fault_class differs from the original fault")
        reuse = "saved_output" if output_sha256 is not None else "same_seed"
        if retry.get("reuse") != reuse:
            raise ValueError("Infrastructure retries must reuse saved output, or the same seed when no output exists")
        if "input_output_sha256" not in retry or retry["input_output_sha256"] != output_sha256:
            raise ValueError("Infrastructure retry input_output_sha256 differs from its saved output")
        if "output_sha256" not in retry or (
            retry["output_sha256"] is not None and not _is_sha256(retry["output_sha256"])
        ):
            raise ValueError("Infrastructure retry output_sha256 must be a SHA-256 or null")
        if reuse == "saved_output" and retry["output_sha256"] != output_sha256:
            raise ValueError("Infrastructure retry output_sha256 differs from its saved output")
        output_sha256 = retry["output_sha256"]
        if retry.get("outcome") not in ("infrastructure", "resolved"):
            raise ValueError("Infrastructure retry outcome must be infrastructure or resolved")
        if "final_score" not in retry:
            raise ValueError("Infrastructure retry logs must record final_score")
        if retry["outcome"] == "resolved":
            if index != len(retries):
                raise ValueError("No retry is allowed after an infrastructure fault is resolved")
            if type(retry["final_score"]) is not int or retry["final_score"] not in (0, 1):
                raise ValueError("A resolved infrastructure retry requires a binary final_score")
        elif retry["final_score"] is not None:
            raise ValueError("An unresolved infrastructure retry cannot have a final_score")
    if not interrupted:
        final = (episode.get("info") or {}).get("graded_patch_source")
        if final is not None and (not isinstance(final, str) or not final):
            raise ValueError("The final graded patch source must be a nonempty string or null")
        final_sha256 = hashlib.sha256(final.encode("utf-8")).hexdigest() if final is not None else None
        if output_sha256 != final_sha256:
            raise ValueError("The retried grade must use the final receipt's saved output")
    return retries, bool(retries and retries[-1]["outcome"] == "resolved")


def _load_recovery_journals(directory: Path, summary: dict, records: list[dict]) -> tuple[list[dict], set[str], dict]:
    originals = {}
    finished = {}
    pending = {}
    original_fields = (
        "failure_origin",
        "initial_failure_origin",
        "initial_failure_kind",
        "original_graded_patch_source",
        "infrastructure_original",
    )
    for path in sorted(directory.glob("waves/wave-*/infrastructure-originals.jsonl")):
        for original in _read_jsonl(path, journal=True):
            task_id = original.get("task_id")
            if not isinstance(task_id, str) or not task_id or task_id in originals:
                raise ValueError("Recovery original journal requires unique task bindings")
            binding = _retry_binding(summary["seed"], summary["model"], task_id)
            if original.get("event") != "original" or any(
                type(original.get(key)) is not type(value) or original[key] != value for key, value in binding.items()
            ):
                raise ValueError("Recovery original journal differs from its attempt binding")
            if any(key not in original for key in original_fields) or not isinstance(
                original["infrastructure_original"], dict
            ):
                raise ValueError("Recovery original journal lacks the original attempt evidence")
            if original["infrastructure_original"].get("id") != task_id:
                raise ValueError("Recovery original journal differs from its original task binding")
            record = {
                **original["infrastructure_original"],
                **{key: original[key] for key in original_fields},
                "type": "episode",
                "infrastructure_retries": [],
            }
            _retry_status(record, summary["seed"], summary["model"], interrupted=True)
            originals[task_id] = record
            finished[task_id] = []
    for path in sorted(directory.glob("waves/wave-*/infrastructure-retries.jsonl")):
        for event in _read_jsonl(path, journal=True):
            task_id = event.get("task_id")
            if (
                not isinstance(task_id, str)
                or task_id not in originals
                or event.get("event") not in ("started", "finished")
            ):
                raise ValueError("Recovery retry journal lacks a bound original or valid event")
            receipt = {key: value for key, value in event.items() if key != "event"}
            if event["event"] == "started":
                if (
                    task_id in pending
                    or event.get("outcome") is not None
                    or event.get("final_score") is not None
                    or "output_sha256" not in event
                    or event["output_sha256"] != event.get("input_output_sha256")
                ):
                    raise ValueError("Recovery retry journal has an invalid or duplicate started event")
                _retry_status(
                    {
                        **originals[task_id],
                        "infrastructure_retries": [*finished[task_id], {**receipt, "outcome": "infrastructure"}],
                    },
                    summary["seed"],
                    summary["model"],
                    interrupted=True,
                )
                pending[task_id] = receipt
            else:
                started = pending.get(task_id)
                if started is None or any(
                    receipt.get(key) != value
                    for key, value in started.items()
                    if key not in ("output_sha256", "outcome", "final_score")
                ):
                    raise ValueError("Recovery retry journal finished event differs from its started event")
                _retry_status(
                    {**originals[task_id], "infrastructure_retries": [*finished[task_id], receipt]},
                    summary["seed"],
                    summary["model"],
                    interrupted=True,
                )
                finished[task_id].append(receipt)
                del pending[task_id]
    episodes = {record.get("id"): record for record in records if record.get("type") == "episode"}
    interrupted = set()
    for task_id, original in originals.items():
        episode = episodes.get(task_id)
        if episode is not None:
            if (
                any(episode.get(key) != original[key] for key in original_fields)
                or episode.get("infrastructure_retries", []) != finished[task_id]
            ):
                raise ValueError("Final episode and recovery journal evidence disagree")
            if task_id in pending:
                if episode.get("infrastructure_unresolved") is not True:
                    raise ValueError(
                        "Final episode must remain unresolved while its recovery journal has a pending retry"
                    )
                interrupted.add(task_id)
        else:
            records.append({**original, "infrastructure_retries": finished[task_id]})
            interrupted.add(task_id)
    return records, interrupted, {task_id: [receipt] for task_id, receipt in pending.items()}


def _attempt(
    episode: dict, role: str, seed: int, category: str, interrupted: bool, pending_retries: list[dict]
) -> dict:
    info = episode.get("info")
    if info is not None and not isinstance(info, dict):
        raise ValueError("Attempt info must be an object")
    info = info or {}
    stats = episode.get("stats") or {}
    if not isinstance(stats, dict):
        raise ValueError("Attempt stats must be an object")
    origin = episode.get("failure_origin")
    if origin not in (None, "model", "candidate", "infrastructure"):
        raise ValueError("failure_origin must be model, candidate or infrastructure")
    retries, recovered = _retry_status(episode, seed, BASE_MODEL if role == "base" else SFT_MODEL, interrupted)
    final_origin = episode.get("final_failure_origin")
    if final_origin not in (None, "model", "candidate"):
        raise ValueError("final_failure_origin must be model, candidate or null")
    sandbox_fault = info.get("sandbox_fault")
    known_infrastructure = bool(
        info.get("grader_fault")
        or info.get("episode_invalid")
        or episode.get("infrastructure_fault")
        or sandbox_fault == "infra"
    )
    unknown_fault = bool(
        episode.get("generation_error")
        or episode.get("error")
        or (sandbox_fault and sandbox_fault not in ("agent", "infra"))
    )
    candidate_failure = bool(info.get("candidate_timeout") or info.get("policy_oversize") or sandbox_fault == "agent")
    terminal_model_failure = bool(
        stats.get("deadline_cut")
        or any(
            episode.get(key) or info.get(key)
            for key in (
                "refusal",
                "format_error",
                "budget_exhausted",
                "context_overflow",
                "output_budget_exhausted",
                "request_timeout",
                "unrecovered_turn",
            )
        )
    )
    terminal_failure = candidate_failure or terminal_model_failure or final_origin in ("model", "candidate")
    unresolved = None
    if interrupted:
        unresolved = "infrastructure recovery interrupted before a final retry outcome was retained"
    elif origin == "infrastructure":
        if not recovered:
            unresolved = (
                "infrastructure fault unresolved after two retries"
                if len(retries) == 2
                else "infrastructure fault lacks completed retry logs"
            )
        elif (known_infrastructure or unknown_fault) and not terminal_failure:
            unresolved = "the recovered attempt still reports a fault"
    elif known_infrastructure and not terminal_failure:
        unresolved = "infrastructure fault lacks completed retry logs"
    elif unknown_fault and origin is None and not terminal_failure:
        unresolved = "fault cause is unclassified"
    elif not info and origin not in ("model", "candidate"):
        unresolved = "attempt lacks a classified failure or graded verdict"

    model_failure = bool(episode.get("truncated") or terminal_model_failure)
    if unresolved:
        score = None
    elif (
        origin in ("model", "candidate")
        or final_origin in ("model", "candidate")
        or candidate_failure
        or model_failure
    ):
        score = 0
    elif "exploitfix" not in info:
        score = None
        unresolved = "attempt lacks a classified failure or graded verdict"
    else:
        score = info["exploitfix"]
        if type(score) not in (int, float) or score not in (0, 1):
            raise ValueError("ExploitFix verdicts must be binary")
        score = int(score)
    if recovered and score is not None and retries[-1]["final_score"] != score:
        raise ValueError("Infrastructure retry final_score differs from the final attempt grade")
    failure_origin = "infrastructure" if known_infrastructure and (unresolved or not terminal_failure) else origin
    if failure_origin is None:
        if candidate_failure and not unresolved:
            failure_origin = "candidate"
        elif model_failure and not unresolved:
            failure_origin = "model"
    return {
        "role": role,
        "seed": seed,
        "task_id": episode["id"],
        "vulnerability_class": category,
        "score": score,
        "failure_origin": failure_origin,
        "final_failure_origin": final_origin,
        "failure_kind": episode.get("failure_kind"),
        "generation_error": bool(episode.get("generation_error")),
        "truncated": bool(episode.get("truncated")),
        "deadline_cut": bool(stats.get("deadline_cut")),
        "infrastructure_retries": retries,
        "infrastructure_pending_retries": pending_retries,
        "original_output_sha256": (
            hashlib.sha256(episode["original_graded_patch_source"].encode("utf-8")).hexdigest()
            if episode.get("original_graded_patch_source") is not None
            else None
        ),
        "unresolved_reason": unresolved,
    }


def sign_test(wins: int, losses: int) -> float:
    """The exact two-sided binomial sign-test probability, with all ties giving one."""
    non_ties = wins + losses
    return min(1.0, 2 * sum(math.comb(non_ties, k) for k in range(min(wins, losses) + 1)) / (1 << non_ties))


def _bootstrap_interval(deltas: list[float]) -> tuple[float, float]:
    rng = random.Random(BOOTSTRAP_SEED)
    count = len(deltas)
    means = sorted(sum(deltas[rng.randrange(count)] for _ in deltas) / count for _ in range(BOOTSTRAP_RESAMPLES))
    limits = []
    for percentile in (0.025, 0.975):
        index = (BOOTSTRAP_RESAMPLES - 1) * percentile
        low = math.floor(index)
        high = math.ceil(index)
        limits.append(means[low] + (means[high] - means[low]) * (index - low))
    return tuple(limits)


def _descriptive(tasks: list[dict]) -> dict:
    complete = all(task["delta"] is not None for task in tasks)
    attempts = len(tasks) * len(MASTER_SEEDS)
    block = {"tasks": len(tasks), "attempts_per_model": attempts}
    for role in ("base", "sft"):
        successes = sum(task[f"{role}_successes"] for task in tasks) if complete else None
        block[role] = {"successes": successes, "rate": successes / attempts if complete else None}
    block.update(
        delta=sum(task["delta"] for task in tasks) / len(tasks) if complete else None,
        wins=sum(task["delta"] > 0 for task in tasks) if complete else None,
        losses=sum(task["delta"] < 0 for task in tasks) if complete else None,
        ties=sum(task["delta"] == 0 for task in tasks) if complete else None,
    )
    return block


def analyze_runs(task_file: Path, base_runs: list[Path], sft_runs: list[Path], expected_contract_sha256: str) -> dict:
    """Return the fixed four-draw paired-task report; reject a missing or incompatible attempt census."""
    if not _is_sha256(expected_contract_sha256):
        raise ValueError("Expected contract_sha256 must be 64 lowercase hex characters")
    task_file = Path(task_file)
    tasks = _read_jsonl(task_file)
    if not tasks:
        raise ValueError("The fixed task file must not be empty")
    task_map = {}
    for task in tasks:
        task_id = task.get("task_id")
        if not isinstance(task_id, str) or not task_id or task_id in task_map:
            raise ValueError("Fixed tasks require unique nonempty task IDs")
        if (
            task.get("metric") != "exploitfix"
            or not isinstance(task.get("vulnerability_class"), str)
            or not task["vulnerability_class"]
        ):
            raise ValueError("Fixed tasks require exploitfix and a vulnerability_class")
        task_map[task_id] = task
    digest = hashlib.sha256(task_file.read_bytes()).hexdigest()
    runs = {"base": [], "sft": []}
    seen_directories = set()
    settings = None
    for role, directories, model in (("base", base_runs, BASE_MODEL), ("sft", sft_runs, SFT_MODEL)):
        if len(directories) != len(MASTER_SEEDS):
            raise ValueError("Each model requires exactly four runs with seeds 11, 22, 33, 44")
        seen_seeds = set()
        for directory in directories:
            directory = Path(directory).resolve()
            if directory in seen_directories:
                raise ValueError("Duplicate run directory")
            seen_directories.add(directory)
            run = _load_run(directory, model, digest, len(tasks), expected_contract_sha256)
            summary = run["summary"]
            run["records"], run["interrupted"], run["pending_retries"] = _load_recovery_journals(
                directory, summary, run["records"]
            )
            if summary["seed"] in seen_seeds:
                raise ValueError("Duplicate run seed for a model")
            seen_seeds.add(summary["seed"])
            current_settings = {key: summary[key] for key in PAIR_SETTINGS}
            if settings is not None and current_settings != settings:
                different = [key for key in PAIR_SETTINGS if current_settings[key] != settings[key]]
                raise ValueError(f"Runs have different evaluation settings: {', '.join(different)}")
            settings = current_settings
            runs[role].append(run)
        if seen_seeds != set(MASTER_SEEDS):
            raise ValueError("Run seeds must be exactly 11, 22, 33, 44")

    attempts = []
    lookup = {}
    for role in ("base", "sft"):
        for run in sorted(runs[role], key=lambda run: run["summary"]["seed"]):
            seed = run["summary"]["seed"]
            seen_tasks = set()
            for record in run["records"]:
                if record.get("type") == "meta":
                    continue
                if record.get("type") != "episode":
                    raise ValueError("Raw trajectories may contain only meta and episode records")
                task_id = record.get("id")
                if not isinstance(task_id, str) or task_id not in task_map:
                    raise ValueError("Unexpected task in raw trajectories")
                if type(record.get("sample_index")) is not int or record["sample_index"] != 0:
                    raise ValueError("Each master-seed run requires sample_index=0")
                if task_id in seen_tasks:
                    raise ValueError("Duplicate attempt for a task and master seed")
                seen_tasks.add(task_id)
                info = record.get("info") or {}
                if not isinstance(info, dict):
                    raise ValueError("Attempt info must be an object")
                if (
                    record.get("group", "exploitfix") != "exploitfix"
                    or info.get("metric", "exploitfix") != "exploitfix"
                ):
                    raise ValueError("Attempt metric differs from the fixed task")
                attempt = _attempt(
                    record,
                    role,
                    seed,
                    task_map[task_id]["vulnerability_class"],
                    task_id in run["interrupted"],
                    run["pending_retries"].get(task_id, []),
                )
                attempts.append(attempt)
                lookup[role, seed, task_id] = attempt
            if seen_tasks != task_map.keys():
                subset = run["summary"].get("judged_subset")
                if isinstance(subset, dict) and subset.get("status") in ("partial", "incomplete", "empty", "degraded"):
                    raise IncompleteEvaluation(
                        "Missing attempt for a fixed task and master seed after interrupted collection"
                    )
                raise ValueError("Missing attempt for a fixed task and master seed")
    attempts.sort(key=lambda attempt: (attempt["role"], attempt["seed"], attempt["task_id"]))
    incomplete = [
        f"{attempt['role']} seed {attempt['seed']} task {attempt['task_id']}: {attempt['unresolved_reason']}"
        for attempt in attempts
        if attempt["unresolved_reason"]
    ]
    complete = not incomplete
    per_task = []
    for task_id, task in sorted(task_map.items()):
        row = {"task_id": task_id, "vulnerability_class": task["vulnerability_class"]}
        for role in ("base", "sft"):
            scores = [lookup[role, seed, task_id]["score"] for seed in MASTER_SEEDS]
            row[f"{role}_successes"] = sum(scores) if None not in scores else None
        row["delta"] = (
            (row["sft_successes"] - row["base_successes"]) / len(MASTER_SEEDS)
            if row["sft_successes"] is not None and row["base_successes"] is not None
            else None
        )
        per_task.append(row)
    models = {}
    for role, model in (("base", BASE_MODEL), ("sft", SFT_MODEL)):
        selected = [attempt for attempt in attempts if attempt["role"] == role]
        resolved = [attempt for attempt in selected if attempt["score"] is not None]
        successes = sum(attempt["score"] for attempt in resolved)
        origins = Counter(attempt["failure_origin"] for attempt in selected)
        models[role] = {
            "model": model,
            "planned_attempts": len(selected),
            "resolved_attempts": len(resolved),
            "unresolved_attempts": len(selected) - len(resolved),
            "observed_successes": successes,
            "successes": successes if complete else None,
            "rate": successes / len(selected) if complete else None,
            "model_failures": sum(
                attempt["failure_origin"] == "model" or attempt["final_failure_origin"] == "model"
                for attempt in selected
            ),
            "candidate_failures": sum(
                attempt["failure_origin"] == "candidate" or attempt["final_failure_origin"] == "candidate"
                for attempt in selected
            ),
            "infrastructure_faults": origins["infrastructure"],
            "unclassified_faults": sum(
                attempt["unresolved_reason"] is not None and attempt["failure_origin"] is None for attempt in selected
            ),
            "infrastructure_retries": sum(
                len(attempt["infrastructure_retries"]) + len(attempt["infrastructure_pending_retries"])
                for attempt in selected
            ),
            "generation_errors": sum(attempt["generation_error"] for attempt in selected),
        }
    descriptive = _descriptive(per_task)
    low, high = _bootstrap_interval([task["delta"] for task in per_task]) if complete else (None, None)
    by_class = {
        category: _descriptive([task for task in per_task if task["vulnerability_class"] == category])
        for category in sorted({task["vulnerability_class"] for task in per_task})
    }
    by_seed = {}
    for seed in MASTER_SEEDS:
        block = {"tasks": len(tasks)}
        for role in ("base", "sft"):
            scores = [lookup[role, seed, task_id]["score"] for task_id in sorted(task_map)]
            successes = sum(scores) if None not in scores else None
            block[role] = {"successes": successes, "rate": successes / len(tasks) if successes is not None else None}
        block["delta"] = (
            block["sft"]["rate"] - block["base"]["rate"]
            if block["sft"]["rate"] is not None and block["base"]["rate"] is not None
            else None
        )
        by_seed[str(seed)] = block
    return {
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "incomplete_reasons": incomplete,
        "metric": "ExploitFix@1",
        "tasks": len(tasks),
        "task_file_sha256": digest,
        "contract_sha256": expected_contract_sha256,
        "master_seeds": list(MASTER_SEEDS),
        "draws_per_task_per_model": len(MASTER_SEEDS),
        "seed_stream": "patchproof-task-model-v1",
        "settings": settings,
        "models": models,
        "primary": {
            "test": "exact_two_sided_sign",
            "alpha": 0.05,
            "wins": descriptive["wins"],
            "losses": descriptive["losses"],
            "ties": descriptive["ties"],
            "non_ties": descriptive["wins"] + descriptive["losses"] if complete else None,
            "p_value": sign_test(descriptive["wins"], descriptive["losses"]) if complete else None,
        },
        "delta": descriptive["delta"],
        "delta_ci": {
            "low": low,
            "high": high,
            "level": 0.95,
            "method": "paired_task_percentile_bootstrap",
            "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "rng": "python.random.Random(MT19937).randrange",
            "percentile": "linear interpolation at (resamples - 1) * quantile",
        },
        "per_task": per_task,
        "exploratory": {
            "label": "descriptive/exploratory",
            "by_class": by_class,
            "by_seed": by_seed,
            "class_macro_delta": sum(block["delta"] for block in by_class.values()) / len(by_class)
            if complete
            else None,
        },
        "attempts": attempts,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_file", required=True, type=Path)
    parser.add_argument("--base_runs", required=True, nargs="+", type=Path)
    parser.add_argument("--sft_runs", required=True, nargs="+", type=Path)
    parser.add_argument("--contract_sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = analyze_runs(args.task_file, args.base_runs, args.sft_runs, args.contract_sha256)
    except IncompleteEvaluation as error:
        report = {"status": "INCOMPLETE", "incomplete_reasons": [str(error)], "census_verified": False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if report["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
