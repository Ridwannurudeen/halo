"""Task-aware confidence intervals and paired statistics for public eval exports."""

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path

from competition.patchproof.generator import BENCHMARK_VERSIONS
from competition.patchproof.split import sealed_family_plan

METRICS = ("exploitfix", "pq", "exploitfix_strict", "pq_strict")
PAIR_SETTINGS = (
    "env_type",
    "num_examples",
    "num_samples",
    "subset_per_family",
    "max_turns",
    "contract_sha256",
    "benchmark_version",
    "dataset_tag",
    "dataset_sha256",
    "fresh_seed",
)


def _interval(values: list[tuple[tuple, int]], independent: bool) -> tuple:
    if not values:
        return None, None, "cluster_bootstrap"
    n = len(values)
    if independent:
        rate = sum(v for _, v in values) / n
        z = 1.959963984540054
        center = (rate + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return max(0.0, center - half), min(1.0, center + half), "wilson"
    clusters = defaultdict(list)
    for key, value in values:
        clusters[key].append(value)
    totals = [(sum(v), len(v)) for _, v in sorted(clusters.items(), key=lambda item: repr(item[0]))]
    rng = random.Random(0)
    means = []
    for _ in range(2000):
        selected = [totals[rng.randrange(len(totals))] for _ in totals]
        means.append(sum(s for s, _ in selected) / sum(n for _, n in selected))
    means.sort()
    return means[49], means[1949], "cluster_bootstrap"


def _counts(values: list[tuple[tuple, int]], independent: bool) -> dict:
    low, high, _ = _interval(values, independent)
    return {
        "solved": sum(v for _, v in values),
        "episodes": len(values),
        "rate": sum(v for _, v in values) / len(values) if values else None,
        "ci_low": low,
        "ci_high": high,
    }


def _load_run(directory: Path) -> dict:
    summaries = sorted(directory.glob("summary-seed*.json"))
    if len(summaries) != 1:
        raise ValueError("Each public run must have exactly one summary")
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    version = summary.get("benchmark_version", 1)
    if type(version) is not int or version not in BENCHMARK_VERSIONS:
        raise ValueError(f"Public summary benchmark_version must be one of {BENCHMARK_VERSIONS}")
    summary["benchmark_version"] = version
    missing = set(PAIR_SETTINGS) | {"model", "adapter", "judged_subset"}
    missing -= summary.keys()
    if missing or "headline" not in summary.get("judged_subset", {}):
        raise ValueError("Public summary lacks required evaluation settings")
    if type(summary.get("seed")) is not int or (
        summary.get("fresh_seed") is not None and type(summary["fresh_seed"]) is not int
    ):
        raise ValueError("Run seed and fresh_seed must be integers or null")
    if "role" in summary:
        role = summary["role"]
        if role not in ("base", "tuned"):
            raise ValueError("Public run role must be base or tuned")
    elif summary.get("mode") == "base":
        role = "base"
    elif isinstance(summary.get("mode"), str) and summary["mode"].startswith("adapter-"):
        role = "tuned"
    else:
        raise ValueError("Public run mode must be base or adapter-*")
    tasks = {}
    for line in (directory / "public_tasks.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        task = json.loads(line)
        if task["task_id"] in tasks:
            raise ValueError("Duplicate public task ID")
        tasks[task["task_id"]] = task
    digest = hashlib.sha256(
        json.dumps(
            sorted([task_id, task["vulnerable_source"]] for task_id, task in tasks.items()),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    if digest != summary["dataset_sha256"]:
        raise ValueError("Public task dataset_sha256 disagrees with summary")
    episodes = []
    seen = set()
    for line in (directory / "public_trajectories.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        episode = json.loads(line)
        if episode.get("type") != "episode":
            raise ValueError("Public trajectories must contain only episodes")
        sample = episode["sample_index"]
        if type(sample) is not int or sample < 0:
            raise ValueError("sample_index must be a nonnegative integer")
        key = (episode["id"], sample)
        if key in seen:
            raise ValueError("Duplicate public episode")
        seen.add(key)
        if episode["id"] not in tasks:
            raise ValueError("Public episode lacks task metadata")
        task = tasks[episode["id"]]
        if task["fresh_seed"] != summary.get("fresh_seed"):
            raise ValueError("Public task fresh_seed disagrees with summary")
        info = episode["info"]
        metric = info["metric"]
        if metric != task["metric"] or metric not in ("exploitfix", "pq"):
            raise ValueError("Public episode metric disagrees with task")
        for score_key in ("exploitfix", "pq_ready", "exploitfix_strict", "pq_ready_strict"):
            if info[score_key] not in (0, 1):
                raise ValueError("Public scores must be binary")
            if episode["generation_error"]:
                info[score_key] = 0
        episodes.append(episode)
    if summary["subset_per_family"] == 35 and summary["judged_subset"]["headline"]:
        expected = {family: min(35, spec["count"]) for family, spec in sealed_family_plan().items()}
        counts = {family: sum(task["family"] == family for task in tasks.values()) for family in expected}
        scored = {episode["id"] for episode in episodes if not episode["generation_error"]}
        subset = summary["judged_subset"]
        if (
            counts != expected
            or len(tasks) != 152
            or len(scored) != 152
            or summary["num_examples"] != 152
            or subset.get("items_planned") != 152
            or subset.get("items_scored") != 152
            or subset.get("items_skipped") != 0
        ):
            raise ValueError("judged full-plan aggregation requires all 152 items in every seed")
    return {"summary": summary, "role": role, "tasks": tasks, "episodes": episodes}


def _values(run: dict, metric: str, family: str | None = None) -> list:
    summary = run["summary"]
    group = metric.removesuffix("_strict")
    score_key = metric.replace("pq", "pq_ready")
    return [
        ((summary.get("fresh_seed"), e["id"]), int(e["info"][score_key]))
        for e in run["episodes"]
        if e["info"]["metric"] == group and (family is None or run["tasks"][e["id"]]["family"] == family)
    ]


def _independent(runs: list[dict], values: list) -> bool:
    return (
        bool(runs)
        and all(r["summary"].get("fresh_seed") is not None and r["summary"].get("num_samples") == 1 for r in runs)
        and len({k for k, _ in values}) == len(values)
    )


def _aggregate(runs: list[dict], metric: str) -> dict:
    complete = [r for r in runs if r["summary"]["judged_subset"]["status"] == "complete"]
    values = [v for r in complete for v in _values(r, metric)]
    independent = _independent(complete, values)
    block = _counts(values, independent)
    block.update(ci_level=0.95, ci_method="wilson" if independent else "cluster_bootstrap", ci_unit="task")
    block["per_seed"] = []
    for run in runs:
        summary = run["summary"]
        per_seed = _values(run, metric)
        block["per_seed"].append(
            {
                "seed": summary["seed"],
                "fresh_seed": summary.get("fresh_seed"),
                "status": summary["judged_subset"]["status"],
                "tokenizer_source": summary.get("tokenizer_source"),
                **_counts(per_seed, _independent([run], per_seed)),
            }
        )
    families = sorted(
        {t["family"] for r in complete for t in r["tasks"].values() if t["metric"] == metric.removesuffix("_strict")}
    )
    block["by_family"] = {}
    for family in families:
        family_values = [v for r in complete for v in _values(r, metric, family)]
        block["by_family"][family] = {
            "metric": metric.removesuffix("_strict"),
            **_counts(family_values, _independent(complete, family_values)),
        }
    return block


def _pair_reasons(pair: dict) -> list[str]:
    if set(pair) != {"base", "tuned"}:
        return ["missing base or tuned run"]
    base, tuned = pair["base"]["summary"], pair["tuned"]["summary"]
    reasons = [f"different {k}" for k in PAIR_SETTINGS if base.get(k) != tuned.get(k)]
    if base["judged_subset"].get("headline") != tuned["judged_subset"].get("headline"):
        reasons.append("different judged_subset.headline")
    if pair["base"]["tasks"] != pair["tuned"]["tasks"]:
        reasons.append("different public tasks")
    return reasons


def _paired_row(seed, fresh_seed, metric: str, pairs: list[dict], reasons: list[str]) -> dict:
    outcomes = []
    unmatched = {"base": 0, "tuned": 0}
    for pair in pairs:
        maps = {}
        for role in ("base", "tuned"):
            run = pair.get(role)
            maps[role] = (
                {
                    (e["id"], e["sample_index"]): e
                    for e in run["episodes"]
                    if e["info"]["metric"] == metric.removesuffix("_strict")
                }
                if run
                else {}
            )
        common = maps["base"].keys() & maps["tuned"].keys() if not reasons else set()
        for role in unmatched:
            unmatched[role] += len(maps[role]) - len(common)
        for key in sorted(common):
            run = pair["base"]
            score_key = metric.replace("pq", "pq_ready")
            base = maps["base"][key]["info"][score_key]
            tuned = maps["tuned"][key]["info"][score_key]
            outcomes.append(((run["summary"].get("fresh_seed"), key[0]), base, tuned))
    wins = sum(t > b for _, b, t in outcomes)
    losses = sum(t < b for _, b, t in outcomes)
    ties_pass = sum(b == t == 1 for _, b, t in outcomes)
    ties_fail = sum(b == t == 0 for _, b, t in outcomes)
    low, high, _ = _interval([(k, t - b) for k, b, t in outcomes], False)
    discordant = wins + losses
    p_value = (
        min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(wins, losses) + 1)) / (1 << discordant))
        if outcomes
        else None
    )
    return {
        "seed": seed,
        "fresh_seed": fresh_seed,
        "metric": metric,
        "compatible": not reasons and bool(pairs),
        "incompatibility_reasons": reasons,
        "paired_episodes": len(outcomes),
        "tuned_wins": wins,
        "tuned_losses": losses,
        "ties_pass": ties_pass,
        "ties_fail": ties_fail,
        "ties": ties_pass + ties_fail,
        "base_unmatched": unmatched["base"],
        "tuned_unmatched": unmatched["tuned"],
        "delta": (wins - losses) / len(outcomes) if outcomes else None,
        "delta_ci_low": low,
        "delta_ci_high": high,
        "delta_ci_method": "paired_task_cluster_bootstrap_95",
        "mcnemar_exact_p": p_value,
    }


def write_comparison_exports(run_dirs: list[Path], output_dir: Path) -> None:
    """Write intervals and paired results from public runs; reject duplicate runs and episodes."""
    runs = [_load_run(Path(p)) for p in run_dirs]
    roles = {"base": [], "tuned": []}
    lookup = defaultdict(dict)
    for run in sorted(runs, key=lambda r: (r["summary"]["seed"], r["role"])):
        seed, role = run["summary"]["seed"], run["role"]
        if role in lookup[seed]:
            raise ValueError("Duplicate role and seed")
        lookup[seed][role] = run
        roles[role].append(run)
    for role_runs in roles.values():
        signatures = {
            json.dumps(
                {
                    **{
                        k: r["summary"][k]
                        for k in (*PAIR_SETTINGS, "model", "adapter")
                        if k not in ("fresh_seed", "dataset_tag", "dataset_sha256")
                    },
                    "headline": r["summary"]["judged_subset"]["headline"],
                },
                sort_keys=True,
            )
            for r in role_runs
        }
        if len(signatures) > 1:
            raise ValueError("Cannot aggregate runs with different evaluation settings")
    exports = {
        f"aggregate-{role}.json": {m: _aggregate(role_runs, m) for m in METRICS} for role, role_runs in roles.items()
    }
    paired = []
    complete = []
    for seed, pair in sorted(lookup.items()):
        reasons = _pair_reasons(pair)
        fresh_seed = next(iter(pair.values()))["summary"].get("fresh_seed")
        for metric in METRICS:
            paired.append(_paired_row(seed, fresh_seed, metric, [pair], reasons))
        if not reasons and all(r["summary"]["judged_subset"]["status"] == "complete" for r in pair.values()):
            complete.append(pair)
    for metric in METRICS:
        row = _paired_row("pooled", None, metric, complete, [] if complete else ["no complete compatible pairs"])
        row["complete_seeds_pooled"] = len(complete)
        paired.append(row)
    exports["paired_comparison.json"] = paired
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in exports.items():
        (output_dir / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
