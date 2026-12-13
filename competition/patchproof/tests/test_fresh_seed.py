"""Fresh-seed regeneration and the train-only diversification split rule."""

import json

import pytest

import competition.patchproof.generate as generate_module
from competition.patchproof.split import build_and_split, sealed_family_plan
from competition.patchproof.tasks import load_tasks

pytestmark = pytest.mark.cpu

SEALED_FAMILIES = {"insecure_deserialization", "path_traversal", "ssrf", "crypto_ecb", "pq_dsa_ecdsa"}


def test_sealed_family_plan_names_only_sealed_families():
    plan = sealed_family_plan()
    assert set(plan) == SEALED_FAMILIES
    # Counts match the published sealed split: 35 x4 + 12 = 152.
    assert sum(spec["count"] for spec in plan.values()) == 152


def test_fresh_seed_is_deterministic_and_llm_free(monkeypatch, tmp_path, local_published_dataset):
    # A tiny sealed plan keeps the CPU test fast; the real plan is the same code path.
    # template_injection varies its secrets with the seed, so the same seed reproduces and a
    # different seed yields genuinely different items (unlike fully static families such as regex_dos).
    monkeypatch.setattr(generate_module, "sealed_family_plan", lambda: {"template_injection": {"count": 2}})
    first = generate_module.build_fresh_sealed_dataset(1234, tmp_path, jobs=2)
    second = generate_module.build_fresh_sealed_dataset(1234, tmp_path, jobs=2)
    assert first["validation"]["kept"] == 2
    assert first["counts"]["total"] == 2
    # The full task file (fresh/tasks/sealed.jsonl) carries split; the dataset file is the eval input.
    tasks = load_tasks(tmp_path / "fresh" / "tasks" / "sealed.jsonl")
    assert len(tasks) == 2
    assert all(task["split"] == "sealed" for task in tasks)
    # Same seed -> byte-identical tasks; a different seed -> different source (task ids stay family+index).
    same = load_tasks(second["dataset"].replace("datasets", "tasks"))
    assert [t["vulnerable_source"] for t in tasks] == [t["vulnerable_source"] for t in same]
    other = load_tasks(
        generate_module.build_fresh_sealed_dataset(5678, tmp_path, jobs=2)["dataset"].replace("datasets", "tasks")
    )
    assert [t["vulnerable_source"] for t in other] != [t["vulnerable_source"] for t in tasks]
    # The dataset file the eval reads has the expected columns and no hidden answer.
    with open(first["dataset"], encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    assert len(rows) == 2
    assert {"prompt", "task", "task_id", "family", "metric"} <= set(rows[0])


def test_diversify_is_train_only(monkeypatch):
    calls = []

    def fake_diversify(templates, family):
        calls.append(family)
        return templates

    # A plan mixing a train and a sealed family; only the train family is diversified.
    plan = {"sql_injection": {"count": 1}, "ssrf": {"count": 1}}
    tasks_by_split = build_and_split(plan, seed=1, diversify=fake_diversify)
    assert calls == ["sql_injection"]
    assert {task["family"] for task in tasks_by_split["train"]} == {"sql_injection"}
    assert {task["family"] for task in tasks_by_split["sealed"]} == {"ssrf"}


def test_sealed_families_vary_source_across_seeds():
    from competition.patchproof.generator import build_templates

    for family in sorted(SEALED_FAMILIES):
        alpha = build_templates([family], 1, seed=20261205)[0].vulnerable_source
        beta = build_templates([family], 1, seed=987654)[0].vulnerable_source
        assert alpha != beta, family


def test_sealed_family_variants_are_distinct_within_a_seed():
    from competition.patchproof.generator import build_templates

    for family in sorted(SEALED_FAMILIES):
        templates = build_templates([family], 12, seed=20261205)
        sources = [template.vulnerable_source for template in templates]
        assert len(set(sources)) == len(sources), family


def test_interleave_by_family_balances_any_prefix():
    # 3 families with 3, 1, 2 variants: a rounded prefix must never be one family's.
    tasks = []
    for i in range(3):
        tasks.append({"family": "a", "task_id": f"a-{i}"})
    tasks.append({"family": "b", "task_id": "b-0"})
    for i in range(2):
        tasks.append({"family": "c", "task_id": f"c-{i}"})

    ordered = generate_module.interleave_by_family(tasks)

    assert {t["task_id"] for t in ordered} == {t["task_id"] for t in tasks}
    assert len(ordered) == len(tasks)
    # Round-robin: the first three span three distinct families.
    assert {t["family"] for t in ordered[:3]} == {"a", "b", "c"}
    # The first (num_families=3) slots are the first variant of each family, not a-0, a-1, a-2.
    assert ordered[0]["task_id"] == "a-0"
    assert ordered[1]["family"] == "b"
    assert ordered[2]["family"] == "c"


def _sealed_tasks(seed: int) -> list[dict]:
    from competition.patchproof.generator import build_templates, to_task

    return [
        to_task(template, index, "sealed")
        for family, spec in sealed_family_plan().items()
        for index, template in enumerate(build_templates([family], spec["count"], seed))
    ]


def test_fresh_seed_changes_every_sealed_task():
    # Findings #15/#23: every one of the 152 sealed tasks (and its prompt) must differ under a new seed,
    # and no two sealed tasks of one seed may be byte-identical.
    from competition.patchproof.tasks import task_prompt

    published, fresh = _sealed_tasks(20261205), _sealed_tasks(20261206)
    assert len(published) == len(fresh) == 152
    assert all(a["vulnerable_source"] != b["vulnerable_source"] for a, b in zip(published, fresh, strict=False))
    assert not {task_prompt(t) for t in published} & {task_prompt(t) for t in fresh}
    assert not {t["vulnerable_source"] for t in published} & {t["vulnerable_source"] for t in fresh}
    for tasks in (published, fresh):
        assert len({t["vulnerable_source"] for t in tasks}) == 152
        assert len({t["reference_fix"] for t in tasks}) == 152


def test_fresh_seed_replaces_a_variant_that_repeats_a_published_task(monkeypatch, tmp_path):
    """K6 #47: a seed whose variants repeat the published set is not refused; each repeat is replaced by the next
    variant of its family and listed in the summary."""
    from competition.patchproof.tasks import dataset_row, write_dataset

    monkeypatch.setattr(generate_module, "sealed_family_plan", lambda: {"template_injection": {"count": 2}})
    published = tmp_path / "published.jsonl"
    published.write_text("", encoding="utf-8")
    first = generate_module.build_fresh_sealed_dataset(1234, tmp_path / "a", jobs=2, published=published)
    assert first["overlap"]["clean"] and first["replaced"] == []
    rows = [dataset_row(task) for task in load_tasks(tmp_path / "a" / "fresh" / "tasks" / "sealed.jsonl")]
    write_dataset(rows, published)
    again = generate_module.build_fresh_sealed_dataset(1234, tmp_path / "b", jobs=2, published=published)
    assert again["overlap"]["clean"] and again["counts"]["total"] == 2
    assert [item["task_id"] for item in again["replaced"]] == [
        "patchproof-template_injection-000",
        "patchproof-template_injection-001",
    ]
    assert generate_module.build_fresh_sealed_dataset(1235, tmp_path / "c", jobs=2, published=published)["overlap"][
        "clean"
    ]
