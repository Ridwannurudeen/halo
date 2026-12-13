"""Report aggregate overlap for pinned SFT600 inputs and declared benchmark v2 tasks."""

import hashlib
import sys
from collections import Counter

from competition.patchproof.benchmark_v2_analysis import DATASET_SHA256, SEEDS
from competition.patchproof.eval_patchproof import FRESH_SPARE_PER_FAMILY, JUDGED_ITEMS_PER_FAMILY
from competition.patchproof.generate import PUBLISHED_SEALED, fresh_sealed_tasks
from competition.patchproof.overlap_report import (
    NEAR_DUPLICATE_JACCARD,
    _body,
    _jaccard,
    _ngrams,
    _normalized_hash,
    load_task_rows,
    skeleton_hash,
)
from competition.patchproof.public_exports import dataset_sha256
from competition.patchproof.reproduce_evidence import (
    SFT_HASHES,
    download_sft,
    download_task,
    load_declared_manifest,
    release_rows,
    require,
)
from competition.patchproof.split import sealed_family_plan
from competition.patchproof.tasks import task_prompt


def source_hash(task):
    return hashlib.sha256(task["vulnerable_source"].encode()).hexdigest()


def source_overlaps(reference, candidate):
    matches = {}
    for label, digest in (
        ("source SHA-256", source_hash),
        ("normalized AST SHA-256", lambda task: _normalized_hash(task["vulnerable_source"])),
        ("skeleton SHA-256", lambda task: skeleton_hash(task["vulnerable_source"])),
    ):
        hashes = {digest(task) for task in reference}
        matches[label] = sum(digest(task) in hashes for task in candidate)
    return matches


def text_overlaps(reference, candidate):
    texts = set(reference)
    grams = [_ngrams(text) for text in texts]
    similarities = [
        max((_jaccard(candidate_grams, other) for other in grams), default=0.0)
        for candidate_grams in map(_ngrams, candidate)
    ]
    return (
        sum(text in texts for text in candidate),
        sum(s >= NEAR_DUPLICATE_JACCARD for s in similarities),
        max(similarities, default=0.0),
    )


def select_train(sft, catalog):
    used = {row["task_id"] for row in sft}
    chosen = [task for task in catalog if task["task_id"] in used]
    require(len(chosen) == len(used) == len({task["task_id"] for task in chosen}), "SFT task coverage")
    return chosen


def audit(sealed, train, teacher, replay):
    tasks = []
    for seed in SEEDS:
        generated, screening = fresh_sealed_tasks(
            seed, sealed, per_family=JUDGED_ITEMS_PER_FAMILY, spare=FRESH_SPARE_PER_FAMILY, benchmark=2
        )
        chosen = []
        for family, spec in sealed_family_plan().items():
            members = sorted((t for t in generated if t["family"] == family), key=lambda t: t["task_id"])
            chosen.extend(members[: min(spec["count"], JUDGED_ITEMS_PER_FAMILY)])
        require(dataset_sha256(chosen) == DATASET_SHA256[seed], f"declared seed {seed} item digest")
        print(
            f"Seed {seed}: {len(chosen)} items match the declared digest, {len(screening['replaced'])} screened replacements"
        )
        tasks.extend(chosen)

    print(f"Teacher task catalog used: {len(train)} tasks in {len({t['family'] for t in train})} families")
    for label, reference in (("SFT repair tasks", train), ("sealed reference", sealed)):
        print(f"V2 vs {label}: {source_overlaps(reference, tasks)}")
        exact, near, maximum = text_overlaps([_body(t) for t in reference], [_body(t) for t in tasks])
        print(f"V2 vs {label} code and tests: exact={exact}, near={near}, maximum={maximum:.6f}")

    prompts = [task_prompt(task) for task in tasks]
    for label, rows in (("teacher", teacher), ("complete replay", replay)):
        inputs = {message["content"] for row in rows for message in row["messages"] if message["role"] == "user"}
        exact, near, maximum = text_overlaps(inputs, prompts)
        print(f"V2 vs {label} user messages: exact={exact}, near={near}, maximum={maximum:.6f}")

    for family, items in sorted(Counter(t["family"] for t in tasks).items()):
        members = [t for t in tasks if t["family"] == family]
        unique_sources = len({source_hash(t) for t in members})
        unique_skeletons = len({skeleton_hash(t["vulnerable_source"]) for t in members})
        print(f"V2 {family}: {items} items, {unique_sources} source hashes, {unique_skeletons} skeletons")


def main():
    manifest = load_declared_manifest()
    sealed_entry = f"competition/patchproof/data/{PUBLISHED_SEALED.name}"
    sealed = load_task_rows(download_task((sealed_entry, manifest[sealed_entry])))
    release = {
        name: release_rows(download_sft((name, SFT_HASHES[name])))
        for name in ("sft.jsonl", "tasks.jsonl", "replay.jsonl")
    }
    teacher = release["sft.jsonl"]
    replay = [row for row in release["replay.jsonl"] if "withheld" not in row]
    audit(sealed, select_train(teacher, release["tasks.jsonl"]), teacher, replay)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(f"Audit failed: {error}")
