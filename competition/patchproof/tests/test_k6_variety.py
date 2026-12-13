"""K6 #47-#50: fresh seeds, skeletons and the mechanical baseline.

* a fresh seed is never refused because one variant repeats a published task: that variant is replaced;
* ``skeleton_hash`` does not count spelling (string building, dict merging, ``bool(x)``) as structure, and keeps the
  shape of an anchored regular expression, which is a different bug when the shape differs;
* fresh seeds draw the bug of regex_dos, template_injection and crypto_prng_token from layouts that the published
  sealed set does not contain;
* the mechanical baseline (one text substitution per family) is measured, and fresh items resist it better.
"""

import pytest

from competition.patchproof.generate import fresh_sealed_tasks, validate_all
from competition.patchproof.generator import PUBLISHED_SEED, build_templates, to_task
from competition.patchproof.mechanical_baseline import (
    crypto_prng_token,
    mechanical_report,
    regex_dos,
    template_injection,
)
from competition.patchproof.overlap_report import compare_fresh, distinct_problems, screen_fresh, skeleton_hash
from competition.patchproof.split import sealed_family_plan

pytestmark = pytest.mark.cpu

BACKEND = "unsafe-local"
FRESH_SEED = 20270101
RESERVED = ("regex_dos", "template_injection", "crypto_prng_token", "crypto_padding_oracle", "pq_dsa_ecdsa")
MECHANICAL = ("regex_dos", "template_injection", "crypto_prng_token")


def _tasks(family: str, count: int, seed: int) -> list[dict]:
    return [
        to_task(template, index, "sealed") for index, template in enumerate(build_templates([family], count, seed))
    ]


def _published() -> list[dict]:
    tasks: list[dict] = []
    for family, spec in sealed_family_plan().items():
        tasks += _tasks(family, spec["count"], PUBLISHED_SEED)
    return tasks


# ---------------------------------------------------------------------------
# #49: spelling is not structure
# ---------------------------------------------------------------------------


def _same(first: str, second: str) -> bool:
    return skeleton_hash(first) == skeleton_hash(second)


def test_every_way_of_building_a_string_is_one_skeleton():
    spellings = [
        'def f(name):\n    return db.run("SELECT x FROM t WHERE n = \'" + name + "\'")\n',
        "def f(name):\n    return db.run(f\"SELECT x FROM t WHERE n = '{name}'\")\n",
        "def f(name):\n    return db.run(\"SELECT x FROM t WHERE n = '{}'\".format(name))\n",
        "def f(name):\n    return db.run(\"SELECT x FROM t WHERE n = '%s'\" % (name,))\n",
        'def f(name):\n    return db.run("".join(["SELECT x FROM t WHERE n = \'", name, "\'"]))\n',
    ]
    assert len({skeleton_hash(source) for source in spellings}) == 1
    assert not _same(spellings[0], 'def f(name):\n    return db.run("SELECT x FROM t", (name,))\n')


def test_every_way_of_merging_dicts_is_one_skeleton():
    merges = [
        "def f(values):\n    context = dict(P)\n    context.update(I)\n    context.update(values)\n    return context\n",
        "def f(values):\n    context = {**P, **I, **values}\n    return context\n",
        "def f(values):\n    context = {}\n    for part in (P, I, values):\n        context.update(part)\n    return context\n",
        "def f(values):\n    context = dict(list(P.items()) + list(I.items()) + list(values.items()))\n    return context\n",
    ]
    assert len({skeleton_hash(source) for source in merges}) == 1
    sinks = [
        "def g(t, c):\n    return t.format(**c)\n",
        "def g(t, c):\n    return t.format_map(c)\n",
    ]
    assert _same(*sinks)


def test_bool_and_is_not_none_are_one_truth_test():
    first = 'import re\nP = re.compile(r"^(a+)+$")\n\ndef f(x):\n    return bool(P.match(x))\n'
    second = 'import re\nP = re.compile(r"^(a+)+$")\n\ndef f(x):\n    return P.match(x) is not None\n'
    assert _same(first, second)


def test_the_shape_of_an_anchored_regex_is_structure_and_its_spelling_is_not():
    def source(pattern: str) -> str:
        return f'import re\n\ndef f(x):\n    return re.match(r"{pattern}", x) is not None\n'

    nested, capture, klass = source("^(a+)+$"), source("^(?:b+)+$"), source("^([cC]+)+$")
    assert _same(nested, capture) and _same(nested, klass)
    alternation, tail = source("^(a|aa)+$"), source("^(a+a?)+$")
    assert len({skeleton_hash(item) for item in (nested, alternation, tail)}) == 3
    assert not _same(source("^a{1,24}$"), nested)


def test_function_order_and_data_size_still_do_not_count():
    first = 'DATA = {"a": 1, "b": 2}\n\ndef f(x):\n    return DATA.get(x)\n\ndef g(y):\n    return y\n'
    second = 'DATA = {"q": 9, "r": 8, "s": 7}\n\ndef g(z):\n    return z\n\ndef h(k):\n    return DATA.get(k)\n'
    assert _same(first, second)


def test_the_published_variety_after_collapsing_spelling_still_clears_the_gate():
    for family, count in (("template_injection", 35), ("regex_dos", 35), ("crypto_prng_token", 35)):
        distinct = distinct_problems(_tasks(family, count, PUBLISHED_SEED))["families"][family]
        assert distinct >= 5, (family, distinct)


# ---------------------------------------------------------------------------
# #50: fresh seeds draw layouts the published set does not have
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", RESERVED)
@pytest.mark.parametrize("seed", [FRESH_SEED, 7, 991])
def test_fresh_items_of_the_reserved_families_share_no_skeleton_with_the_published_set(family, seed):
    published = {skeleton_hash(task["vulnerable_source"]) for task in _tasks(family, 35, PUBLISHED_SEED)}
    fresh = _tasks(family, 12, seed)
    assert not {skeleton_hash(task["vulnerable_source"]) for task in fresh} & published
    assert distinct_problems(fresh)["families"][family] >= 5


def test_the_published_seed_never_builds_a_reserved_layout():
    for family in RESERVED:
        sources = "\n".join(task["vulnerable_source"] for task in _tasks(family, 35, PUBLISHED_SEED))
        assert "_settings" not in sources and "hashlib" not in sources and "_next_" not in sources
        assert "(a|aa)" not in sources and "a?)+" not in sources and "?)+$" not in sources
        assert "ed25519" not in sources and "raise ValueError" not in sources


def test_a_family_without_reserved_layouts_draws_published_ones_on_a_fresh_seed():
    published = {skeleton_hash(t["vulnerable_source"]) for t in _tasks("sql_injection", 35, PUBLISHED_SEED)}
    fresh = {skeleton_hash(t["vulnerable_source"]) for t in _tasks("sql_injection", 12, FRESH_SEED)}
    assert fresh & published


def test_every_reserved_layout_validates():
    """Each reserved layout: every exploit works on the vulnerable source, is blocked by the reference fix, every
    functional test passes on both, and patching only the first route scores 0."""
    tasks = _tasks("regex_dos", 12, FRESH_SEED) + _tasks("template_injection", 16, FRESH_SEED)
    tasks += _tasks("crypto_prng_token", 6, FRESH_SEED) + _tasks("crypto_padding_oracle", 6, FRESH_SEED)
    tasks += _tasks("pq_dsa_ecdsa", 6, FRESH_SEED)
    # Worker processes, as generate.validate_all runs it: 12 threads of one process convoy on the GIL and time out.
    _, summary = validate_all(tasks, jobs=12, backend=BACKEND)
    assert not summary["dropped_tasks"], summary["dropped_tasks"]


# ---------------------------------------------------------------------------
# #47: a fresh seed is never refused; the variant is replaced
# ---------------------------------------------------------------------------


def test_a_variant_that_repeats_a_published_task_is_replaced_by_the_next_one():
    published = _tasks("ssrf", 3, FRESH_SEED)
    tasks, summary = fresh_sealed_tasks(FRESH_SEED, published, per_family=6, spare=2)
    by_family = {}
    for task in tasks:
        by_family.setdefault(task["family"], []).append(task["task_id"])
    assert {family: len(ids) for family, ids in by_family.items()} == dict.fromkeys(sealed_family_plan(), 8)
    assert all(task_id not in by_family["ssrf"] for task_id in ("patchproof-ssrf-000",))
    assert [item["task_id"] for item in summary["replaced"]][:3] == [
        f"patchproof-ssrf-00{index}" for index in range(3)
    ]
    assert all(item["reason"] for item in summary["replaced"])
    assert screen_fresh(published, tasks) == {}


def test_screen_fresh_finds_a_near_duplicate_that_is_not_identical():
    published = _tasks("template_injection", 2, FRESH_SEED)
    clone = dict(published[0], task_id="patchproof-template_injection-099")
    clone["vulnerable_source"] = clone["vulnerable_source"] + "\n# a trailing comment\n"
    dirty = screen_fresh(published, [clone, published[1] | {"task_id": "x-1"}])
    assert "near duplicate" in dirty["patchproof-template_injection-099"]
    assert dirty["x-1"] == "identical source"


def test_a_family_with_too_few_clean_variants_raises_and_nothing_else_does():
    published = _tasks("ssrf", 30, FRESH_SEED)
    with pytest.raises(ValueError, match="ssrf"):
        fresh_sealed_tasks(FRESH_SEED, published, per_family=6, spare=2)


def test_no_seed_of_a_sweep_is_refused_against_the_published_sealed_set():
    published = _published()
    replaced = 0
    for seed in range(1, 41):
        tasks, summary = fresh_sealed_tasks(seed, published, per_family=6, spare=2)
        assert len(tasks) == 5 * 8, seed
        assert not compare_fresh(published, tasks)["identical_sources"]
        assert screen_fresh(published, tasks) == {}, seed
        replaced += len(summary["replaced"])
    assert replaced >= 0  # the count is reported, not required to be zero


# ---------------------------------------------------------------------------
# #48: the mechanical baseline
# ---------------------------------------------------------------------------


def test_the_three_substitutions_repair_the_published_kind_of_each_family():
    published = {
        "regex_dos": regex_dos,
        "template_injection": template_injection,
        "crypto_prng_token": crypto_prng_token,
    }
    for family, substitution in published.items():
        tasks = _tasks(family, 6, PUBLISHED_SEED)
        report = mechanical_report(tasks, backend=BACKEND, jobs=6)
        assert report["per_family"][family]["solved"] == 6, (family, report)
        assert substitution(tasks[0]["vulnerable_source"]) != tasks[0]["vulnerable_source"]


def test_fresh_items_resist_the_mechanical_baseline_better_than_published_ones():
    shares = {}
    for label, seed in (("published", PUBLISHED_SEED), ("fresh", FRESH_SEED)):
        tasks = []
        for family in MECHANICAL:
            tasks += _tasks(family, 12, seed)
        shares[label] = mechanical_report(tasks, backend=BACKEND, jobs=12)
    assert shares["published"]["share"] == 1.0
    assert shares["fresh"]["share"] < 0.5, shares["fresh"]
