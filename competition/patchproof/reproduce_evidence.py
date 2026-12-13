"""Verify public benchmark v2 evidence without running a model."""

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download

from competition.patchproof.benchmark_v2_analysis import (
    ALPHA,
    ARMS,
    CLUSTERED_FAMILIES,
    CONTRACT_SHA256,
    DATASET_SHA256,
    SEEDS,
    _cell_problems,
)
from competition.patchproof.datasets import MANIFEST_PATH, load_dataset_manifest
from competition.patchproof.eval_patchproof import EVAL_CONTRACT, JUDGED_ITEMS_PER_FAMILY, contract_sha256
from competition.patchproof.eval_patchproof import main as evaluate
from competition.patchproof.eval_statistics import _load_run
from competition.patchproof.fresh_statistics import sign_test
from competition.patchproof.split import sealed_family_plan

RECEIPTS = Path(__file__).resolve().with_name("receipts")
PUBLIC_REPOS = {"gudman1/patchproof-train-tasks", "gudman1/patchproof-eval-tasks"}
# Normalized digest from competition/BENCHMARK-V2-DECLARATION.md.
MANIFEST_SHA256 = "ad9829c27037a5642a02665726fcd84de413e138e18c15e8c5a564a462c26109"
SFT_REPO = "gudman1/patchproof-sft-v2"
SFT_REVISION = "53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf"
# The SFT release has its own checksum table in data/README.md.
SFT_HASHES = {
    "README.md": "be8ff6650a941d6ad2b28d5cf3bd368c9340aa0a01e302bb98881404c1681da2",
    "sft.jsonl": "a2112b012ab1b2e90aea08bcd8bdb3b139c23d2ba127848d58b8831e3f114c84",
    "replay.jsonl": "055bce538bb25b9a3d5344c96df3ead5fa138d7163fc4fd8d9b72c1ca5d0959d",
    "tasks.jsonl": "a1a6b0b6e565006a9b8317a7150dcbcaadb624565654a9d772a81c6a8a200e66",
    "mmlu-aux-provenance.json": "ea8b386636301fc279d5377fc1da9f34207f6f1a40524859b05f34c687e51d2b",
    "sft600-replay-split.json": "bed79c2d5fcf238a97466412d5bf596b06f67ea81f821461ffbd0b6a84b52c69",
}
COUNTS = ("items", "base", "merged", "wins", "losses", "ties")
ORIGINAL_REPLAY_SHA256 = "dcc75d690b920195182b0c1065226c0a3221d3220c941de61ea3e467a5eab97f"
CONTROL_REPLAY_SHA256 = "14e48a1a87062f7a001658cab7fe6b0c2bc6eb4bb39d86ff3984475bc67e510b"
METRICS = {"exploitfix": ("primary", "ExploitFix@1"), "pq": ("pq_ready", "PQ-Ready@1")}
FAMILY_METRICS = {family: "pq" if family == "pq_dsa_ecdsa" else "exploitfix" for family in sealed_family_plan()}
FAMILY_ITEMS = {family: min(spec["count"], JUDGED_ITEMS_PER_FAMILY) for family, spec in sealed_family_plan().items()}
JUDGED_ITEMS = sum(FAMILY_ITEMS.values())
POOLED_ITEMS = {
    metric: len(SEEDS) * sum(count for family, count in FAMILY_ITEMS.items() if FAMILY_METRICS[family] == metric)
    for metric in METRICS
}


def require(condition, label):
    if not condition:
        raise ValueError(f"{label} did not match the recorded evidence")


def sum_counts(rows):
    rows = list(rows)
    return {key: sum(row[key] for row in rows) for key in COUNTS}


def check_counts(expected, row, label):
    require(expected == {key: row[key] for key in COUNTS}, label)


def check_paired(row, label):
    require(all(type(row[key]) is int and row[key] >= 0 for key in COUNTS), label)
    items, base, merged, wins, losses, ties = (row[key] for key in COUNTS)
    require(
        wins + losses + ties == items
        and merged - base == wins - losses
        and 0 <= base - losses == merged - wins <= ties,
        label,
    )


def check_p(row, label):
    p = sign_test(row["wins"], row["losses"])
    require(p == row["p_value"], label)
    return p


def check_rate(row, label):
    episodes, solved = row["episodes"], row["solved"]
    require(
        type(episodes) is int
        and type(solved) is int
        and episodes > 0
        and 0 <= solved <= episodes
        and row["rate"] == solved / episodes,
        label,
    )


def verify_results(receipts):
    require(contract_sha256(EVAL_CONTRACT) == CONTRACT_SHA256, "checkout evaluation contract")
    result = json.loads((receipts / "benchmark-v2-result.json").read_text(encoding="utf-8"))
    require(
        result["status"] == "COMPLETE"
        and result["problems"] == []
        and result["benchmark_version"] == 2
        and result["seeds"] == list(SEEDS)
        and result["alpha"] == ALPHA,
        "benchmark v2 declaration",
    )
    cells = {}
    for seed in SEEDS:
        for arm, (model, role) in ARMS.items():
            path = receipts / "benchmark-v2-runs" / f"seed{seed}-{arm}-c32.json"
            cell = json.loads(path.read_text(encoding="utf-8"))
            expected = {
                "seed": seed,
                "fresh_seed": seed,
                "benchmark_version": 2,
                "num_samples": 1,
                "contract_sha256": CONTRACT_SHA256,
                "dataset_sha256": DATASET_SHA256[seed],
                "model": model,
                "role": role,
                "adapter": None,
                "generation_errors": 0,
                "unbucketed_episodes": 0,
                "tokenizer_source": "cache",
                "subset_per_family": JUDGED_ITEMS_PER_FAMILY,
                "max_turns": 20,
                "dataset_tag": f"fresh{seed}",
                "training_config_name": EVAL_CONTRACT.name,
                "env_type": "patchproof",
            }
            require(all(cell[key] == value for key, value in expected.items()), path.name)
            require(set(cell["by_family"]) == set(FAMILY_ITEMS) and set(cell["by_metric"]) == set(METRICS), path.name)
            for family, row in cell["by_family"].items():
                require(row["episodes"] == FAMILY_ITEMS[family] and row["metric"] == FAMILY_METRICS[family], path.name)
                check_rate(row, f"{path.name} {family} rate")
            items = sum(row["episodes"] for row in cell["by_family"].values())
            solved = sum(row["solved"] for row in cell["by_family"].values())
            subset = cell["judged_subset"]
            require(
                subset["headline"]
                and subset["status"] == "complete"
                and subset["items_planned"] == subset["items_scored"] == cell["num_examples"] == items
                and subset["items_skipped"] == 0,
                path.name,
            )
            require(
                result["cells"][f"{arm}/seed-{seed}"]
                == {"items": items, "episodes": items, "solved": solved, "status": "complete"},
                path.name,
            )
            cells[seed, arm] = cell

    families = result["per_family"]
    require(set(families) == set(result["skeleton_clustered"]) == set(FAMILY_ITEMS), "skeleton families")
    output = [f"Benchmark v2: {len(cells)} complete cells"]
    family_p = []
    for family, recorded in sorted(families.items()):
        by_arm = {arm: [cells[seed, arm]["by_family"][family] for seed in SEEDS] for arm in ARMS}
        view = result["skeleton_clustered"][family]
        for row in view["rows"]:
            check_paired(row, f"{family} skeleton")
            digest = row["skeleton"]
            require(
                row["items"] > 0 and isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{12}", digest) is not None,
                f"{family} skeleton digest",
            )
        counts = sum_counts(view["rows"])
        check_counts(counts, recorded, family)
        for arm, rows in by_arm.items():
            require(sum(r["episodes"] for r in rows) == counts["items"], family)
            require(sum(r["solved"] for r in rows) == counts[arm], family)
        merged_higher = sum(r["merged"] > r["base"] for r in view["rows"])
        base_higher = sum(r["base"] > r["merged"] for r in view["rows"])
        skeletons = len({r["skeleton"] for r in view["rows"]})
        require(
            skeletons == len(view["rows"]) == view["skeletons"]
            and merged_higher == view["skeletons_merged_higher"]
            and base_higher == view["skeletons_base_higher"]
            and skeletons - merged_higher - base_higher == view["skeletons_tied"],
            f"{family} skeleton census",
        )
        skeleton_p = sign_test(merged_higher, base_higher)
        require(skeleton_p == view["skeleton_sign_p"], f"{family} skeleton p")
        item_p = "omitted"
        if family in CLUSTERED_FAMILIES:
            require(recorded["p_value"] is None, f"{family} item p")
        else:
            item_p = check_p(recorded, f"{family} item p")
        family_p.append(
            f"{family}: {counts['base']}/{counts['items']} -> {counts['merged']}/{counts['items']}, "
            f"skeletons={skeletons}, item p={item_p}, skeleton p={skeleton_p}"
        )

    for metric, (label, display) in METRICS.items():
        metric_key = "pq_ready" if metric == "pq" else metric
        counts = sum_counts(families[f] for f in families if FAMILY_METRICS[f] == metric)
        per_seed = []
        for seed in SEEDS:
            row = result["per_seed"][str(seed)][metric_key]
            check_paired(row, f"{seed} {metric}")
            per_seed.append(row)
            for arm in ARMS:
                cell = cells[seed, arm]
                metric_row = cell["by_metric"][metric]
                check_rate(metric_row, f"{seed} {metric} rate")
                require(
                    metric_row["generation_errors"] == 0
                    and cell[f"{metric_key}@1"] == metric_row["rate"]
                    and cell["pq_episodes" if metric == "pq" else "exploitfix_episodes"] == metric_row["episodes"],
                    f"{seed} {metric} summary",
                )
                family_rows = [f for f in cell["by_family"].values() if f["metric"] == metric]
                require(
                    sum(f["episodes"] for f in family_rows) == metric_row["episodes"] == row["items"],
                    f"{seed} {metric}",
                )
                require(sum(f["solved"] for f in family_rows) == metric_row["solved"] == row[arm], f"{seed} {metric}")
        require(sum_counts(per_seed) == counts, f"{metric} paired totals")
        recorded = result[label]
        require(recorded["metric"] == display, f"{label} metric")
        check_counts(counts, recorded, label)
        p = check_p(recorded, label)
        outcome = (
            "no significant difference"
            if p >= ALPHA
            else ("merged higher" if counts["wins"] > counts["losses"] else "base higher")
        )
        require(outcome == recorded["outcome"], f"{label} outcome")
        output.append(
            f"{display}: {counts['base']}/{counts['items']} -> {counts['merged']}/{counts['items']}, "
            f"{counts['wins']}/{counts['losses']}/{counts['ties']} wins/losses/ties, p={p}"
        )
    sensitivity = result["without_clustered_families"]
    counts = sum_counts(
        row
        for family, row in families.items()
        if FAMILY_METRICS[family] == "exploitfix" and family not in CLUSTERED_FAMILIES
    )
    check_counts(counts, sensitivity, "repair sensitivity")
    output.append(
        f"Repair excluding ECB: {counts['base']}/{counts['items']} -> {counts['merged']}/{counts['items']}, "
        f"p={check_p(sensitivity, 'repair sensitivity')}"
    )
    ecb = result["skeleton_clustered"]["crypto_ecb"]["rows"]
    output += family_p
    output.append(
        f"ECB: {sum(row['merged'] - row['base'] for row in ecb):+d} net passes, "
        f"{sum(row['merged'] for row in ecb)} merged passes on {sum(row['merged'] > 0 for row in ecb)} skeleton"
    )
    return output


def check_cells(run_dirs):
    """Check raw judge-cell output directories against the declared v2 validity rules before any pooling."""
    cells = {}
    problems = []
    for folder in run_dirs:
        try:
            run = _load_run(folder)
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"{folder}: {type(error).__name__}: {error}")
            continue
        summary = run["summary"]
        arm = next((name for name, (model, _) in ARMS.items() if summary["model"] == model), None)
        seed = summary["seed"]
        if arm is None or seed not in SEEDS:
            problems.append(f"{folder}: model {summary['model']!r} at seed {seed!r} is not a declared cell")
            continue
        if (arm, seed) in cells:
            problems.append(f"{folder}: second {arm} run for seed {seed}")
            continue
        found = _cell_problems(run, arm, seed)
        if len(run["tasks"]) != JUDGED_ITEMS or len(run["episodes"]) != JUDGED_ITEMS:
            found.append(
                f"{len(run['tasks'])} items and {len(run['episodes'])} episodes, expected {JUDGED_ITEMS} of each"
            )
        problems += [f"{folder}: {problem}" for problem in found]
        cells[arm, seed] = run
    for seed in SEEDS:
        if (
            ("base", seed) in cells
            and ("merged", seed) in cells
            and cells["base", seed]["tasks"] != cells["merged", seed]["tasks"]
        ):
            problems.append(f"seed {seed}: base and merged items differ")
    return cells, problems


def aggregate_cells(run_dirs, output_dir):
    cells, problems = check_cells(run_dirs)
    problems += [f"missing {arm} seed {seed}" for seed in SEEDS for arm in ARMS if (arm, seed) not in cells]
    if problems:
        raise ValueError("judge cells failed validation: " + "; ".join(problems))
    evaluate(["--aggregate", *map(str, run_dirs), "--output_dir", str(output_dir)])
    rows = json.loads((output_dir / "paired_comparison.json").read_text(encoding="utf-8"))
    output = []
    for metric, (_, display) in METRICS.items():
        row = next(row for row in rows if row["seed"] == "pooled" and row["metric"] == metric)
        items = POOLED_ITEMS[metric]
        require(
            row["compatible"]
            and row["complete_seeds_pooled"] == len(SEEDS)
            and row["paired_episodes"] == items
            and row["base_unmatched"] == row["tuned_unmatched"] == 0,
            f"pooled {display}",
        )
        wins, losses = row["tuned_wins"], row["tuned_losses"]
        output.append(
            f"{display}: {row['ties_pass'] + losses}/{items} -> {row['ties_pass'] + wins}/{items}, "
            f"{wins}/{losses}/{row['ties']} wins/losses/ties, p={row['mcnemar_exact_p']}"
        )
    return output


def download_checked(repo, name, revision, digest, *, size=None, rows=None):
    try:
        path = Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision, token=False))
    except Exception:
        raise ValueError(f"Anonymous download unavailable for {repo}/{name} at {revision}") from None
    with path.open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == digest, f"{name} SHA-256")
    if size is not None:
        require(path.stat().st_size == size, f"{name} byte size")
    if rows is not None:
        with path.open("rb") as handle:
            require(sum(bool(line.strip()) for line in handle) == rows, f"{name} row count")
    return path


def download_task(entry):
    name, record = entry
    return download_checked(
        record["repo_id"],
        name,
        record["revision"],
        record["sha256"],
        size=record["size_bytes"],
        rows=record["rows"],
    )


def download_sft(entry):
    name, digest = entry
    return download_checked(SFT_REPO, name, SFT_REVISION, digest)


def release_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_declared_manifest():
    require(contract_sha256(MANIFEST_PATH) == MANIFEST_SHA256, "checkout dataset manifest")
    return load_dataset_manifest()


def verify_datasets():
    manifest = [item for item in load_declared_manifest().items() if item[1]["repo_id"] in PUBLIC_REPOS]
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = dict(zip((name for name, _ in manifest), pool.map(download_task, manifest), strict=True))
        sft = dict(zip(SFT_HASHES, pool.map(download_sft, SFT_HASHES.items()), strict=True))
    train = release_rows(sft["sft.jsonl"])
    replay = release_rows(sft["replay.jsonl"])
    tasks_used = len({row["task_id"] for row in train})
    withheld = sum("withheld" in row for row in replay)
    require((len(train), tasks_used, len(replay), withheld) == (1521, 283, 1714, 208), "SFT600 release census")
    print(f"Public archives: {len(tasks)} task files match SHA-256, byte size and row count in datasets.json")
    print(f"SFT v2: {len(sft)} release files match SHA-256")
    print(
        f"SFT600 inputs: {len(train)} teacher turns on {tasks_used} tasks, {len(replay) - withheld} full replay rows and {withheld} pointers"
    )


def verify_training_inputs(folder, variant):
    with (folder / "train_v2.jsonl").open("rb") as handle:
        require(hashlib.file_digest(handle, "sha256").hexdigest() == SFT_HASHES["sft.jsonl"], "training SFT SHA-256")
    replay_path = folder / "replay_v2.jsonl"
    if variant == "original":
        with replay_path.open("rb") as handle:
            require(
                hashlib.file_digest(handle, "sha256").hexdigest() == ORIGINAL_REPLAY_SHA256, "original replay SHA-256"
            )
    else:
        digest = hashlib.sha256()
        for row in release_rows(replay_path):
            canonical = json.dumps(row, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            digest.update((canonical + "\n").encode())
        require(digest.hexdigest() == CONTROL_REPLAY_SHA256, "public control replay SHA-256")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-inputs", choices=("original", "control"), help="Check the staged training files.")
    parser.add_argument("--check", nargs="+", type=Path, metavar="RUN_DIR", help="Check raw judge-cell directories.")
    parser.add_argument("--aggregate", nargs="+", type=Path, metavar="RUN_DIR", help="Check and pool six judge cells.")
    parser.add_argument("--output-dir", type=Path, help="Empty directory for the --aggregate bundle.")
    args = parser.parse_args(argv)
    if args.aggregate and not args.output_dir:
        parser.error("--aggregate needs --output-dir")
    try:
        if args.check:
            problems = check_cells(args.check)[1]
            if problems:
                raise ValueError("judge cells failed validation: " + "; ".join(problems))
            print(f"{len(args.check)} judge cells pass the benchmark v2 validity checks.")
            return
        if args.aggregate:
            for line in aggregate_cells(args.aggregate, args.output_dir):
                print(line)
            print(f"Paired bundle: {args.output_dir}")
            return
        if args.training_inputs:
            verify_training_inputs(Path("patchproof-sft"), args.training_inputs)
            print("Training input checksums match.")
            return
        for line in verify_results(RECEIPTS):
            print(line)
        verify_datasets()
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Verification failed: {error}\n")
    print("PASS")


if __name__ == "__main__":
    main()
