"""Family-level split plan for generated tasks.

The split is decided per family, never per task: sealed families never appear
in train, so no sealed task is an in-family near-neighbour of a train task.
Three vulnerability classes appear ONLY in the sealed split (unseen classes),
and the post-cutoff advisory split holds the ``advisory_<class>`` families rebuilt
from real advisories (``advisory/``), never generated from the templates.
"""

import json

from competition.patchproof.generator import ALL_CLASSES, EXPLOITFIX_CLASSES, PQ_CLASSES
from competition.patchproof.generator import to_task as build_task
from competition.patchproof.overlap_report import distinct_problems
from competition.patchproof.tasks import SPLITS

# The classes a trained policy never sees anywhere in train. Chosen (7 Dec) from the base model's measured
# headroom: every sealed family leaves the base model room to improve, so a gain on them is measurable.
UNSEEN_CLASSES = ("insecure_deserialization", "path_traversal", "ssrf")
# Whole families held out of train while their category (classical crypto, PQ migration) trains.
HELD_OUT_FAMILIES = ("crypto_ecb", "pq_dsa_ecdsa")
# Post-cutoff advisory families are named advisory_<class> (advisory/pipeline.py).
ADVISORY_PREFIX = "advisory_"


def default_family_plan() -> dict[str, dict[str, int]]:
    """Variant counts per family: train families fill ExploitFix@1 to 300+;
    sealed families (3 unseen classes + 1 held-out exploit family + 1 held-out
    PQ family) target ~150 tasks. PQ train families stay a small side set."""
    plan: dict[str, dict[str, int]] = {}
    for family in EXPLOITFIX_CLASSES:
        plan[family] = {"count": 35}
    for family in PQ_CLASSES:
        plan[family] = {"count": 15}
    plan["pq_dsa_ecdsa"]["count"] = 12
    return plan


def sealed_family_plan(plan: dict[str, dict[str, int]] | None = None) -> dict[str, dict[str, int]]:
    """The sealed families and their variant counts: the unseen classes and the
    held-out families, which ``--fresh_seed`` regenerates from the templates alone
    (no LLM, no network) so a contamination rerun scores genuinely fresh items."""
    plan = plan or default_family_plan()
    return {family: spec for family, spec in plan.items() if split_for_family(family, plan) == "sealed"}


def split_for_family(family: str, plan: dict[str, dict[str, int]] | None = None) -> str:
    if family in UNSEEN_CLASSES or family in HELD_OUT_FAMILIES:
        return "sealed"
    if family.startswith(ADVISORY_PREFIX):
        return "advisory"
    if family not in ALL_CLASSES:
        raise ValueError(f"unknown task family: {family!r}")
    return "train"


def build_and_split(
    plan: dict[str, dict[str, int]] | None = None,
    *,
    seed: int = 20261205,
    diversify=None,
) -> dict[str, list[dict]]:
    """Build every template, run optional diversification, assign family-level splits."""
    from competition.patchproof.generator import build_templates

    plan = plan or default_family_plan()
    tasks: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for family, spec in plan.items():
        count = spec["count"]
        split = split_for_family(family, plan)
        # Reserved layouts exist for the contamination rerun (sealed) and for a train family that may be swapped into
        # the sealed set (crypto_rsa_e3). Train generation at a fresh seed must never draw a reserved layout, or that
        # swap candidate is spoiled; sealed families draw them whenever the seed is fresh.
        templates = build_templates([family], count, seed, use_reserved=(split == "sealed"))
        # Diversification is train-only: sealed families stay template-only so a
        # fresh seed regenerates them deterministically, LLM-free.
        if diversify is not None and split == "train":
            templates = diversify(templates, family)
        for index, template in enumerate(templates):
            tasks[split].append(build_task(template, index, split))
    return tasks


def counts(tasks_by_split: dict[str, list[dict]]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for split, tasks in tasks_by_split.items():
        per_family: dict[str, int] = {}
        for task in tasks:
            per_family[task["family"]] = per_family.get(task["family"], 0) + 1
        summary[split] = {"total": len(tasks), **dict(sorted(per_family.items()))}
    return summary


# Every family must hide at least this many structurally different services in train and in sealed (K1).
MIN_SKELETONS = 5


def distinct_skeletons(tasks_by_split: dict[str, list[dict]]) -> dict[str, dict[str, int]]:
    """Distinct structural skeletons per family in each split (``overlap_report.distinct_problems``)."""
    return {
        split: distinct_problems(tasks)["families"]
        for split, tasks in tasks_by_split.items()
        if tasks and split != "advisory"
    }


def variety_shortfalls(tasks_by_split: dict[str, list[dict]], minimum: int = MIN_SKELETONS) -> dict[str, int]:
    """Families of train and sealed with fewer than ``minimum`` distinct skeletons (empty when varied enough)."""
    return {
        f"{split}/{family}": count
        for split, families in distinct_skeletons(tasks_by_split).items()
        for family, count in families.items()
        if count < minimum
    }


def write_manifest(path: str, tasks_by_split: dict[str, list[dict]], validation: dict, seed: int) -> None:
    manifest = {
        "schema": 1,
        "seed": seed,
        "canary": "patchproof-9c41e7f2-canary",
        "split_rule": "family-level; sealed = unseen classes + held-out families; "
        "advisory = advisory_<class> families rebuilt from post-cutoff advisories",
        "unseen_classes": list(UNSEEN_CLASSES),
        "held_out_families": list(HELD_OUT_FAMILIES),
        "advisory_families": sorted({task["family"] for task in tasks_by_split.get("advisory", [])}),
        "counts": counts(tasks_by_split),
        "distinct_skeletons": distinct_skeletons(tasks_by_split),
        "generator_models": {},
        "validation": validation,
        "class_names": dict(sorted(ALL_CLASSES.items())),
    }
    for tasks in tasks_by_split.values():
        for task in tasks:
            for model in task["generator_models"]:
                manifest["generator_models"][model] = manifest["generator_models"].get(model, 0) + 1
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
