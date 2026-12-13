"""Generate, validate and split the PatchProof task set.

    python competition/patchproof/generate.py --output generated [--sample]

Validation runs every hidden test in fresh candidate processes and keeps a
task only when the exploits behave as required on both the vulnerable source
and the reference fix. Outputs land in a gitignored folder: tasks per split,
training/eval dataset rows and the manifest. The advisory split is not generated:
its tasks are read from ``<output>/advisory/advisory.jsonl`` (written by
``advisory/pipeline.py`` and ``advisory/rekey.py``); without that file the advisory
task and dataset files are left as they are.
"""

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path

from competition.patchproof.generator import build_templates, to_task, validate_task
from competition.patchproof.overlap_report import compare_fresh, load_task_rows, screen_fresh
from competition.patchproof.split import (
    build_and_split,
    counts,
    default_family_plan,
    distinct_skeletons,
    sealed_family_plan,
    variety_shortfalls,
    write_manifest,
)
from competition.patchproof.tasks import SPLITS, check_task, dataset_row, load_tasks, write_dataset, write_tasks

PUBLISHED_SEALED = Path(__file__).resolve().parent / "data" / "sealed.jsonl"

SAMPLE_PLAN = {
    "sql_injection": {"count": 1},
    "crypto_weak_hash": {"count": 1},
    "crypto_ecb": {"count": 1},
    "pq_kem_rsa": {"count": 1},
    "pq_dsa_ecdsa": {"count": 1},
    "template_injection": {"count": 1},
    "regex_dos": {"count": 1},
    "crypto_padding_oracle": {"count": 1},
}


def parse_specs(value: str | None) -> list[tuple[str, str]]:
    specs = []
    for entry in (value or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(f"--llm entries are <service>:<model>, got {entry!r}")
        specs.append(tuple(entry.split(":", 1)))
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "generated"),
        help="Output directory (gitignored).",
    )
    parser.add_argument("--seed", type=int, default=20261205, help="Deterministic template seed.")
    parser.add_argument("--jobs", type=int, default=8, help="Parallel validation workers.")
    parser.add_argument(
        "--backend",
        default="bubblewrap",
        choices=["unsafe-local", "bubblewrap"],
        help="Where hidden tests run candidate code (K6 #23: bubblewrap unless you ask for the host). "
        "unsafe-local runs the template's own reference code on the host and is refused with --llm.",
    )
    parser.add_argument("--sample", action="store_true", help="Build the small sample plan instead of the full plan.")
    parser.add_argument(
        "--llm",
        action="append",
        default=[],
        help="Optional diversifier as <service>:<model> (repeatable). Validation still decides what is kept.",
    )
    parser.add_argument("--llm-calls", type=int, default=None, help="Cap per diversifier API calls.")
    parser.add_argument(
        "--rewrite-source",
        action="store_true",
        help="Let the diversifier also rewrite the service source (internal names, comments, safe "
        "restructuring) while the validator still decides what is kept; interface signatures, secrets "
        "and behavior must be preserved by the model.",
    )
    parser.add_argument(
        "--skip-validation", action="store_true", help="DANGEROUS: emit tasks without validating them."
    )
    return parser.parse_args()


def validate_all(tasks: list[dict], jobs: int, backend: str) -> tuple[list[dict], dict]:
    kept: list[dict] = []
    failures: dict[str, list[str]] = {}
    # Worker processes, not threads: the trusted hidden checks run in the grading process and the crypto checks do
    # real CPU work there, which a thread pool serialises on the GIL (40 judged tasks: 11.7 s vs 533 s at 32 jobs).
    # ``spawn`` because the eval process may already run client threads, which ``fork`` must not copy.
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=jobs, mp_context=context) as pool:
        futures = {pool.submit(validate_task, task, backend): task for task in tasks}
        for future in concurrent.futures.as_completed(futures):
            task = futures[future]
            detail = future.result()
            if detail["valid"]:
                kept.append(task)
            else:
                failures[task["task_id"]] = detail["errors"] or [
                    f"hidden_on_vulnerable: {detail['hidden_on_vulnerable']}, "
                    f"hidden_on_fix: {detail['hidden_on_fix']}, "
                    f"functional: {detail['functional_on_vulnerable']}/{detail['functional_on_fix']}"
                ]
    kept.sort(key=lambda task: task["task_id"])
    summary = {
        "validated": len(tasks),
        "kept": len(kept),
        "dropped": len(tasks) - len(kept),
        "yield": round(len(kept) / len(tasks), 4) if tasks else 0.0,
        "dropped_tasks": failures,
    }
    return kept, summary


def interleave_by_family(tasks: list[dict]) -> list[dict]:
    """Round-robin ``tasks`` across their families so that any prefix is balanced
    across families (e.g. every Nth-of-a-family comes before the next variant of any
    family). The eval caps work with ``--num_examples`` over the head of the dataset,
    so a family-stratified order keeps a truncated prefix representative instead of
    consisting of a single family's variants.
    """
    by_family: dict[str, list[dict]] = {}
    family_order: list[str] = []
    for task in tasks:
        family = task["family"]
        if family not in by_family:
            by_family[family] = []
            family_order.append(family)
        by_family[family].append(task)
    interleaved: list[dict] = []
    positions = {family: 0 for family in family_order}
    while True:
        appended = False
        for family in family_order:
            variants = by_family[family]
            if positions[family] < len(variants):
                interleaved.append(variants[positions[family]])
                positions[family] += 1
                appended = True
        if not appended:
            return interleaved


FRESH_EXTRA = 12  # further variants tried, per family, when a fresh one repeats a published task


def fresh_sealed_tasks(
    seed: int,
    published: list[dict],
    *,
    per_family: int | None = None,
    spare: int = 0,
    benchmark: int = 1,
) -> tuple[list[dict], dict]:
    """The fresh sealed tasks of ``seed``, with every one that repeats a published task replaced (K6 #47).

    ``per_family`` None builds the full plan of every sealed family; otherwise ``per_family + spare`` variants of
    each. A variant whose source or prompt is a published one, or whose n-gram Jaccard with a published task reaches
    the near-duplicate bar, is skipped and the next variant index takes its place, so the seed still yields the
    wanted number of tasks. The skipped ones are returned (``replaced``) for the summary. Only a family with too few
    clean variants left raises, since no seed can then be judged fairly. ``benchmark`` is the item-set version
    (``generator.BENCHMARK_VERSIONS``); 1 regenerates every published receipt's items byte for byte.
    """
    tasks: list[dict] = []
    replaced: list[dict] = []
    for family, spec in sealed_family_plan().items():
        needed = spec["count"] if per_family is None else min(spec["count"], per_family)
        wanted = needed + spare
        templates = build_templates([family], wanted + FRESH_EXTRA, seed, benchmark=benchmark)
        candidates = [to_task(template, index, "sealed") for index, template in enumerate(templates)]
        # Screen the wanted variants first; the extra ones only when one of them has to be replaced.
        dirty = screen_fresh(published, candidates[:wanted]) if published else {}
        if dirty and published:
            dirty |= screen_fresh(published, candidates[wanted:])
        clean = [task for task in candidates if task["task_id"] not in dirty]
        if len(clean) < needed:
            raise ValueError(
                f"fresh seed {seed}: only {len(clean)} of {len(candidates)} {family} variants are clear of the "
                f"published set, {needed} are needed; pick another --seed"
            )
        kept = clean[:wanted]
        last = max(task["task_id"] for task in kept)
        replaced += [
            {"task_id": task_id, "family": family, "reason": reason}
            for task_id, reason in sorted(dirty.items())
            if task_id < last
        ]
        tasks += kept
    return tasks, {"replaced": replaced}


def build_fresh_sealed_dataset(
    seed: int,
    output_dir: str | Path,
    *,
    jobs: int = 8,
    backend: str = "unsafe-local",
    published: str | Path | None = None,
    benchmark: int = 1,
) -> dict:
    """Regenerate the sealed families from the templates alone with ``seed``, validate
    them in fresh candidate processes (no LLM), and write their task and
    dataset files under ``output_dir``. Returns the dataset path and a summary.

    This is the contamination rerun path behind ``eval_patchproof.py --fresh_seed``:
    the published sealed set is replaced by an equally valid, deterministic set drawn
    from the single seed, so a model cannot have memorized it. A regenerated variant that repeats a ``published``
    sealed source or prompt, or nearly duplicates one, is replaced by the next variant of its family (it never
    aborts the run); the replacements are listed in the summary. Offline use requires the published set locally
    or in the Hugging Face cache.
    """
    output = Path(output_dir)
    published_path = Path(published) if published is not None else PUBLISHED_SEALED
    published_tasks = load_task_rows(published_path)
    tasks, screened = fresh_sealed_tasks(seed, published_tasks, benchmark=benchmark)
    overlap = compare_fresh(published_tasks, tasks)
    kept, validation = validate_all(tasks, jobs, backend)
    tasks_dir = output / "fresh" / "tasks"
    datasets_dir = output / "fresh" / "datasets"
    sealed_order = interleave_by_family(kept)
    write_tasks(sealed_order, tasks_dir / "sealed.jsonl")
    write_dataset([dataset_row(task) for task in sealed_order], datasets_dir / "sealed.jsonl")
    write_manifest(str(output / "fresh" / "manifest.json"), {"sealed": kept}, validation, seed)
    return {
        "dataset": str(datasets_dir / "sealed.jsonl"),
        "planned": len(tasks),
        "validation": validation,
        "counts": counts({"sealed": kept})["sealed"],
        "overlap": overlap,
        "replaced": screened["replaced"],
    }


def main() -> None:
    args = parse_args()
    if args.llm and args.backend != "bubblewrap" and not args.skip_validation:
        raise SystemExit("LLM-written sources are validated under --backend bubblewrap only (K6 #23).")
    plan = SAMPLE_PLAN if args.sample else default_family_plan()
    llm_specs = parse_specs(",".join(args.llm))
    diversify = None
    if llm_specs:
        from competition.patchproof.diversify import apply_all, build_diversifiers

        diversifiers = build_diversifiers(llm_specs, calls=args.llm_calls, rewrite_source=args.rewrite_source)

        def diversify(templates, family):
            return apply_all(diversifiers, templates, family)

    tasks_by_split = build_and_split(plan, seed=args.seed, diversify=diversify)
    all_tasks = [task for tasks in tasks_by_split.values() for task in tasks]
    for task in all_tasks:
        check_task(task)

    validation: dict = {"validated": 0, "kept": 0, "dropped": 0, "yield": 0.0}
    if not args.skip_validation:
        kept, validation = validate_all(all_tasks, args.jobs, args.backend)
        kept_ids = {task["task_id"] for task in kept}
        tasks_by_split = {
            split: [task for task in tasks if task["task_id"] in kept_ids] for split, tasks in tasks_by_split.items()
        }
    output = Path(args.output)
    advisory_master = output / "advisory" / "advisory.jsonl"
    if advisory_master.is_file():
        tasks_by_split["advisory"] = load_tasks(advisory_master)
        for task in tasks_by_split["advisory"]:
            check_task(task)
    else:
        print(f"No {advisory_master}: leaving the advisory task and dataset files untouched")
    print(json.dumps({"plan": counts(tasks_by_split), "validation": validation}, indent=2, sort_keys=True))
    shortfalls = {} if args.sample else variety_shortfalls(tasks_by_split)
    print(json.dumps({"distinct_skeletons": distinct_skeletons(tasks_by_split)}, indent=2, sort_keys=True))

    output.mkdir(parents=True, exist_ok=True)
    tasks_dir = output / "tasks"
    datasets_dir = output / "datasets"
    for split in SPLITS:
        if split == "advisory" and not advisory_master.is_file():
            continue
        tasks = tasks_by_split.get(split, [])
        ordered = interleave_by_family(tasks) if split == "sealed" else tasks
        write_tasks(ordered, tasks_dir / f"{split}.jsonl")
        write_dataset([dataset_row(task) for task in ordered], datasets_dir / f"{split}.jsonl")
    write_manifest(output / "manifest.json", tasks_by_split, validation, args.seed)
    if llm_specs:
        models = sorted({record for diversifier in build_diversifiers(llm_specs) for record in [diversifier.record]})
        (output / "generator_models.txt").write_text("\n".join(models) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}/ (tasks/, datasets/, manifest.json)")
    if shortfalls:
        raise SystemExit(f"fewer than 5 distinct skeletons: {shortfalls}")


if __name__ == "__main__":
    main()
