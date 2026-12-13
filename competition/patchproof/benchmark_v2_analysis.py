"""The pre-registered benchmark v2 comparison (competition/BENCHMARK-V2-DECLARATION.md): BF16 base against the shipped
merged model, paired by (seed, task) on identical fresh items.

    python -m competition.patchproof.benchmark_v2_analysis --base <base session>/eval_sweep \
        --merged <merged session>/eval_sweep --output benchmark-v2-result.json

Each arm folder holds ``seed-<S>/`` for the three declared seeds (the launcher's eval_sweep layout); its parent holds
the session's ``session.json``, which must name the declared launch commit, archive, arm and model revision. The
primary test is pooled ExploitFix@1, merged against base, an exact two-sided sign test over paired items with ties
dropped, at alpha 0.05. PQ-Ready@1 is reported separately. crypto_ecb and pq_dsa_ecdsa draw every fresh item from one
fixed pool of six skeletons (audit #37), so they get no item-level p-value: their comparison is the skeleton-clustered
view. Any cell or session that is missing, not complete or not comparable makes the whole result INCOMPLETE, with no
test reported.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from competition.patchproof.eval_statistics import _load_run
from competition.patchproof.fresh_statistics import BASE_MODEL, SFT_MODEL, sign_test
from competition.patchproof.overlap_report import skeleton_hash

SEEDS = (20270211, 20270212, 20270213)
# The declared items of each seed (public_exports.dataset_sha256 over task_id and vulnerable source), from a CPU build of
# the launch commit's own build_fresh_subset before any model ran: 152 items, none dropped, retried or replaced.
DATASET_SHA256 = {
    20270211: "dc7c7a926720be618635f1bfef9fee199a98aaed735cc9d688dab5dccf6a7315",
    20270212: "dbc1f62e5775fbcd9bfe1d92596bb7a7190251bd00af14e8dbfe64ae9451868d",
    20270213: "85ca1e09344e2e30bc46d6717b458cf0eb0a48b497dd1ff122bfac11835619c4",
}
ALPHA = 0.05
CONTRACT_SHA256 = "9ac183acd7ba1d6e58e9835602eb6f3f9607d57cb8f12e5855626449c062199b"
ARMS = {"base": (BASE_MODEL, "base"), "merged": (SFT_MODEL, "tuned")}
# The declared launch: the code commit each session ran and its source archive (the $0 dry-run plans), and the pinned
# revision of each arm's model. The dataset digest covers only task_id and vulnerable source, so this pins the rest of
# the items (hidden tests, reference fixes, prompts) through the code that built them.
LAUNCH_SHA = "68906fa5786eac929eff0e3b6a634e200c5822a3"
ARCHIVE_SHA256 = "ccb7b10a48f800d411dc8f0da5f44461b67b5d27de96775f1114b3066a2f9fb8"
REVISIONS = {"base": "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e", "merged": "3efb2bd29265f4ad6fa6a1e0579c102397f5aa20"}
CLUSTERED_FAMILIES = ("crypto_ecb", "pq_dsa_ecdsa")


def _cell_problems(run: dict, arm: str, seed: int) -> list[str]:
    summary = run["summary"]
    model, role = ARMS[arm]
    expected = {
        "seed": seed,
        "fresh_seed": seed,
        "benchmark_version": 2,
        "dataset_sha256": DATASET_SHA256[seed],
        "model": model,
        "adapter": None,
        "contract_sha256": CONTRACT_SHA256,
        "num_samples": 1,
        "generation_errors": 0,
        "deadline_cut_rate": 0,
        "sandbox_fault_rate": 0,
    }
    problems = [
        f"{key} is {summary.get(key)!r}, expected {value!r}"
        for key, value in expected.items()
        if summary.get(key) != value
    ]
    if run["role"] != role:
        problems.append(f"role is {run['role']!r}, expected {role!r}")
    if summary.get("tokenizer_source") == "uncapped":
        problems.append("uncapped run")
    subset = summary["judged_subset"]
    if not subset.get("headline") or subset.get("status") != "complete":
        problems.append(f"judged status {subset.get('status')!r}")
    if sorted(episode["id"] for episode in run["episodes"]) != sorted(run["tasks"]) or any(
        episode["sample_index"] != 0 for episode in run["episodes"]
    ):
        problems.append("episodes are not exactly one per item")
    return problems


def _session_problems(folder: Path, arm: str) -> list[str]:
    try:
        session = json.loads((folder.parent / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return [f"{arm} session: {type(error).__name__}: {error}"]
    expected = {
        "source_sha": LAUNCH_SHA,
        "benchmark_v2": {
            "arm": arm,
            "model": ARMS[arm][0],
            "revision": REVISIONS[arm],
            "seeds": list(SEEDS),
            "archive_sha256": ARCHIVE_SHA256,
            "contract_sha256": CONTRACT_SHA256,
        },
    }
    return [
        f"{arm} session: {key} is {session.get(key)!r}, expected {value!r}"
        for key, value in expected.items()
        if session.get(key) != value
    ]


def _load_cell(folder: Path, arm: str, seed: int) -> tuple[dict | None, list[str]]:
    try:
        run = _load_run(folder / f"seed-{seed}")
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, [f"{arm} seed {seed}: {type(error).__name__}: {error}"]
    return run, [f"{arm} seed {seed}: {problem}" for problem in _cell_problems(run, arm, seed)]


def _score(episode: dict) -> int:
    return int(episode["info"]["pq_ready" if episode["info"]["metric"] == "pq" else "exploitfix"])


def _paired(pairs: list[tuple[int, int]]) -> dict:
    wins = sum(merged > base for base, merged in pairs)
    losses = sum(merged < base for base, merged in pairs)
    return {
        "items": len(pairs),
        "base": sum(base for base, _ in pairs),
        "merged": sum(merged for _, merged in pairs),
        "wins": wins,
        "losses": losses,
        "ties": len(pairs) - wins - losses,
    }


def _tested(pairs: list[tuple[int, int]]) -> dict:
    row = _paired(pairs)
    row["p_value"] = sign_test(row["wins"], row["losses"])
    return row


def _outcome(row: dict) -> str:
    if row["p_value"] >= ALPHA:
        return "no significant difference"
    return "merged higher" if row["wins"] > row["losses"] else "base higher"


def analyze(base_folder: Path, merged_folder: Path) -> dict:
    problems = _session_problems(base_folder, "base") + _session_problems(merged_folder, "merged")
    cells = {}  # every cell that loaded, with its observed counts, so an INCOMPLETE result still shows them
    items = []  # (seed, task, base score, merged score)
    for seed in SEEDS:
        base, base_problems = _load_cell(base_folder, "base", seed)
        merged, merged_problems = _load_cell(merged_folder, "merged", seed)
        problems += base_problems + merged_problems
        for arm, run in (("base", base), ("merged", merged)):
            if run is not None:
                cells[f"{arm}/seed-{seed}"] = {
                    "items": len(run["tasks"]),
                    "episodes": len(run["episodes"]),
                    "solved": sum(_score(episode) for episode in run["episodes"]),
                    "status": run["summary"]["judged_subset"].get("status"),
                }
        if base is None or merged is None:
            continue
        if (
            base["summary"]["dataset_sha256"] != merged["summary"]["dataset_sha256"]
            or base["tasks"] != merged["tasks"]
        ):
            problems.append(f"seed {seed}: the arms scored different items")
            continue
        base_scores = {episode["id"]: _score(episode) for episode in base["episodes"]}
        merged_scores = {episode["id"]: _score(episode) for episode in merged["episodes"]}
        for task_id, task in sorted(base["tasks"].items()):
            items.append((seed, task, base_scores.get(task_id, 0), merged_scores.get(task_id, 0)))
    complete = not problems
    exploit = [(b, m) for _, task, b, m in items if task["metric"] == "exploitfix"]
    pq = [(b, m) for _, task, b, m in items if task["metric"] == "pq"]
    result: dict = {
        "status": "COMPLETE" if complete else "INCOMPLETE",
        "problems": problems,
        "seeds": list(SEEDS),
        "cells": cells,
        "alpha": ALPHA,
        "rule": "exact two-sided sign test on paired (seed, task) items, ties dropped; published whatever the outcome",
    }
    if complete:
        primary = _tested(exploit)
        primary.update(metric="ExploitFix@1", outcome=_outcome(primary))
        secondary = _tested(pq)
        secondary.update(metric="PQ-Ready@1", outcome=_outcome(secondary))
        sensitivity = _tested([(b, m) for _, task, b, m in items if task["family"] not in CLUSTERED_FAMILIES])
        sensitivity["metric"] = "ExploitFix@1 without crypto_ecb (declared sensitivity, not the primary test)"
        result.update(primary=primary, pq_ready=secondary, without_clustered_families=sensitivity)
    else:
        result.update(primary=None, pq_ready=None, without_clustered_families=None)
    result["per_seed"] = {
        str(seed): {
            "exploitfix": _paired([(b, m) for s, task, b, m in items if s == seed and task["metric"] == "exploitfix"]),
            "pq_ready": _paired([(b, m) for s, task, b, m in items if s == seed and task["metric"] == "pq"]),
        }
        for seed in SEEDS
        if any(s == seed for s, *_ in items)
    }
    families: dict[str, list] = defaultdict(list)
    for _, task, b, m in items:
        families[task["family"]].append((task, b, m))
    result["per_family"] = {}
    result["skeleton_clustered"] = {}
    for family, rows in sorted(families.items()):
        pairs = [(b, m) for _, b, m in rows]
        if family in CLUSTERED_FAMILIES or not complete:
            entry = _paired(pairs)
            entry["p_value"] = None
            if family in CLUSTERED_FAMILIES:
                entry["note"] = "no item-level p-value: every seed draws the same fixed skeleton pool"
        else:
            entry = _tested(pairs)
        result["per_family"][family] = entry
        clusters: dict[str, list] = defaultdict(list)
        for task, b, m in rows:
            clusters[skeleton_hash(task["vulnerable_source"])].append((b, m))
        table = [{"skeleton": digest[:12], **_paired(cluster)} for digest, cluster in sorted(clusters.items())]
        view = {
            "skeletons": len(table),
            "rows": table,
            "skeletons_merged_higher": sum(row["merged"] > row["base"] for row in table),
            "skeletons_base_higher": sum(row["merged"] < row["base"] for row in table),
            "skeletons_tied": sum(row["merged"] == row["base"] for row in table),
        }
        view["skeleton_sign_p"] = (
            sign_test(view["skeletons_merged_higher"], view["skeletons_base_higher"]) if complete else None
        )
        result["skeleton_clustered"][family] = view
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, required=True, help="The base session's eval_sweep folder")
    parser.add_argument("--merged", type=Path, required=True, help="The merged session's eval_sweep folder")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = analyze(args.base, args.merged)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    primary = result["primary"]
    if primary is None:
        print("INCOMPLETE: " + "; ".join(result["problems"]))
        return 2
    print(
        f"ExploitFix@1 base {primary['base']}/{primary['items']} vs merged {primary['merged']}/{primary['items']}: "
        f"{primary['wins']}/{primary['losses']}/{primary['ties']} (wins/losses/ties), p = {primary['p_value']:.4g}, "
        f"{primary['outcome']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
