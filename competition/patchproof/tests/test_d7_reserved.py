"""D7: fresh-only layouts for the sealed families of 7 Dec and for crypto_rsa_e3 (K6 #48/#50 extended).

* fresh seeds draw insecure_deserialization, path_traversal, ssrf, crypto_ecb and crypto_rsa_e3 from layouts that the
  published sealed set does not contain: no fresh item shares a published skeleton, and they spread over 5 or more;
* the published seed never builds one, so every published task of these families is byte-identical;
* every reserved layout validates: the exploits work on the vulnerable source and are blocked by the reference fix,
  the functional tests pass on both, and fixing only the first route scores 0;
* one text substitution per family repairs every published layout and no fresh item.
"""

import hashlib
import json
import random
import re
from pathlib import Path

import pytest

from competition.patchproof import generator
from competition.patchproof.generate import validate_all
from competition.patchproof.generator import PUBLISHED_SEED, build_templates, to_task
from competition.patchproof.mechanical_baseline import SUBSTITUTIONS, mechanical_report
from competition.patchproof.overlap_report import distinct_problems, skeleton_hash
from competition.patchproof.split import build_and_split

pytestmark = pytest.mark.cpu

BACKEND = "unsafe-local"
FRESH_SEED = 20270101
PUBLISHED = Path(__file__).resolve().parents[1] / "data" / "sealed.jsonl"
FAMILIES = ("insecure_deserialization", "path_traversal", "ssrf", "crypto_ecb", "crypto_rsa_e3")
# Published primary layouts and reserved ones per family: consecutive indexes cycle through each.
PUBLISHED_LAYOUTS = {
    "insecure_deserialization": 6,
    "path_traversal": 10,
    "ssrf": 6,
    "crypto_ecb": 6,
    "crypto_rsa_e3": 5,
}
RESERVED_LAYOUTS = {
    "insecure_deserialization": 6,
    "path_traversal": 6,
    "ssrf": 15,
    "crypto_ecb": 6,
    "crypto_rsa_e3": 5,
}
# Text only a reserved layout writes: every fresh item holds one, no published item any.
MARKERS = {
    "insecure_deserialization": ('if "role" not in fields', "granted = ", 'fields.get("role", "user")'),
    "path_traversal": ("kept = []", "kept, skip = ", 'parts.index("..")'),
    "ssrf": ("hops += 1", "hops=4", "chain = [url]"),
    "crypto_ecb": ("[i : i + 16]", "[start : start + 16]", "[16:]", "_ENCRYPTOR"),
    "crypto_rsa_e3": ("_PARAMS", "_modexp", "_PUBLIC"),
}


def _tasks(family: str, count: int, seed: int) -> list[dict]:
    return [
        to_task(template, index, "sealed") for index, template in enumerate(build_templates([family], count, seed))
    ]


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", [FRESH_SEED, 7, 991])
def test_fresh_items_share_no_skeleton_with_the_published_set(family, seed):
    published = {skeleton_hash(task["vulnerable_source"]) for task in _tasks(family, 35, PUBLISHED_SEED)}
    fresh = _tasks(family, 12, seed)
    assert not {skeleton_hash(task["vulnerable_source"]) for task in fresh} & published
    assert distinct_problems(fresh)["families"][family] >= 5


@pytest.mark.parametrize("family", FAMILIES)
def test_the_published_seed_never_builds_a_reserved_layout_and_every_fresh_item_is_one(family):
    for task in _tasks(family, 35, PUBLISHED_SEED):
        assert not any(marker in task["vulnerable_source"] for marker in MARKERS[family]), task["task_id"]
    for task in _tasks(family, 12, FRESH_SEED):
        assert any(marker in task["vulnerable_source"] for marker in MARKERS[family]), task["task_id"]


def test_the_published_sealed_tasks_of_these_families_are_unchanged(cached_dataset):
    rows = {}
    for line in cached_dataset(PUBLISHED).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["task_id"]] = row["task"]
    for family in ("insecure_deserialization", "path_traversal", "ssrf", "crypto_ecb"):
        for task in _tasks(family, 35, PUBLISHED_SEED):
            assert json.dumps(task, sort_keys=True) == rows[task["task_id"]], task["task_id"]


def test_the_published_crypto_rsa_e3_tasks_are_unchanged():
    """A train family has no committed reference (generated/ is untracked), so its published output is pinned here."""
    tasks = _tasks("crypto_rsa_e3", 35, PUBLISHED_SEED)
    sources = "\n".join(task["vulnerable_source"] + task["reference_fix"] + task["route_one_fix"] for task in tasks)
    assert hashlib.sha256(sources.encode("utf-8")).hexdigest() == (
        "d250931e632504508686ab6a0f4f07719af35f16cfa7504831870ea4703fe14f"
    )


_SIGNATURE = re.compile(r"SIGNATURE = bytes\.fromhex\('[0-9a-f]+'\)")


def test_the_published_pq_dsa_ecdsa_tasks_match_regeneration_apart_from_their_random_signature(cached_dataset):
    """``pq_dsa_ecdsa`` re-signs its KAT at generation time with OS CSPRNG randomness (Decision D3), so its
    whole-file hash can never match a regeneration. Everything deterministic must: every field except
    ``exploit_tests``, and the ``SEED``/``PUBLIC``/``MESSAGE`` inside them (only ``SIGNATURE`` is random)."""
    stored = {
        row["task_id"]: json.loads(row["task"])
        for row in (json.loads(line) for line in cached_dataset(PUBLISHED).read_text(encoding="utf-8").splitlines())
        if row["family"] == "pq_dsa_ecdsa"
    }
    fresh = _tasks("pq_dsa_ecdsa", len(stored), PUBLISHED_SEED)
    assert fresh and len(fresh) == len(stored)
    for task in fresh:
        reference = stored[task["task_id"]]
        assert sorted(task) == sorted(reference), task["task_id"]
        for key in task:
            if key == "exploit_tests":
                continue
            assert json.dumps(task[key], sort_keys=True) == json.dumps(reference[key], sort_keys=True), (
                task["task_id"],
                key,
            )
        assert len(task["exploit_tests"]) == len(reference["exploit_tests"])
        for mine, theirs in zip(task["exploit_tests"], reference["exploit_tests"], strict=True):
            assert _SIGNATURE.sub("SIGNATURE", mine) == _SIGNATURE.sub("SIGNATURE", theirs), task["task_id"]


def _deser_vulnerable(seed: str, merge: int, shared: bool, reserved: bool) -> str:
    """The insecure_deserialization vulnerable source for one merge/shared combination, published or reserved."""
    rng = random.Random(seed)
    rng.layout_offset = 0
    rng.fresh = reserved
    return generator._insecure_deserialization(rng, merge + (3 if shared else 0)).vulnerable_source


def _deser_outputs(source: str, spec: object) -> tuple[object, object]:
    namespace: dict = {}
    exec(source, namespace)  # noqa: S102 - the generator's own vulnerable source, exercised to compare builds
    first = namespace["load_profile"](json.dumps(spec))
    second = namespace["load_team"](json.dumps([spec])) if "load_team" in namespace else namespace["from_record"](spec)
    return first, second


@pytest.mark.parametrize("merge", [0, 1, 2])
@pytest.mark.parametrize("shared", [False, True])
def test_reserved_deserialization_builds_match_their_published_layout(merge, shared):
    """Each reserved insecure_deserialization build answers every caller spec exactly like its published layout:
    privileged values overwrite caller ``fields`` (role, level, secret) and ``role`` defaults to ``user``. The
    outputs are compared serialized, so key order must match too."""
    published = _deser_vulnerable("fuzz", merge, shared, reserved=False)
    reserved = _deser_vulnerable("fuzz", merge, shared, reserved=True)
    assert published != reserved  # different text, so the comparison is not a self-comparison
    namespace: dict = {}
    exec(published, namespace)  # noqa: S102
    privileged = namespace["_PRIVILEGED"]
    kinds = [name for name, _ in privileged] if isinstance(privileged, list) else list(privileged)
    specs: list[dict] = []
    for kind in [None, "unrelated", *kinds[:2]]:
        for fields in (
            None,
            {},
            {"name": "mallory"},
            {"name": "mallory", "role": "user", "level": 1, "secret": "x"},
            [["plan", "pro"]],
        ):
            spec: dict = {}
            if kind is not None:
                spec["kind"] = kind
            if fields is not None:
                spec["fields"] = fields
            specs.append(spec)
    for spec in specs:
        assert json.dumps(_deser_outputs(published, spec)) == json.dumps(_deser_outputs(reserved, spec)), (
            merge,
            shared,
            spec,
        )


def test_fresh_train_generation_draws_no_reserved_layout_but_fresh_sealed_does():
    """crypto_rsa_e3 is a train family whose reserved layouts are only a sealed swap candidate: regenerating train at
    a fresh seed must not leak them into train (spoiling the candidate), while a sealed family still draws them."""
    train = build_and_split({"crypto_rsa_e3": {"count": 18}}, seed=FRESH_SEED)["train"]
    assert train and all(
        not any(marker in task["vulnerable_source"] for marker in MARKERS["crypto_rsa_e3"]) for task in train
    )
    sealed = build_and_split({"insecure_deserialization": {"count": 12}}, seed=FRESH_SEED)["sealed"]
    assert sealed and all(
        any(marker in task["vulnerable_source"] for marker in MARKERS["insecure_deserialization"]) for task in sealed
    )


def test_every_reserved_layout_validates():
    """Each reserved layout: every exploit works on the vulnerable source, is blocked by the reference fix, every
    functional test passes on both, and patching only the first route scores 0."""
    tasks = [task for family in FAMILIES for task in _tasks(family, 2 * RESERVED_LAYOUTS[family], FRESH_SEED)]
    assert all(task["route_one_fix"] for task in tasks)
    # Worker processes, as generate.validate_all runs it: 12 threads of one process convoy on the GIL and time out.
    _, summary = validate_all(tasks, jobs=12, backend=BACKEND)
    assert not summary["dropped_tasks"], summary["dropped_tasks"]


@pytest.mark.parametrize("family", FAMILIES)
def test_the_substitution_repairs_every_published_layout(family):
    tasks = _tasks(family, PUBLISHED_LAYOUTS[family], PUBLISHED_SEED)
    report = mechanical_report(tasks, backend=BACKEND, jobs=4)
    assert report["per_family"][family]["solved"] == len(tasks), report


@pytest.mark.parametrize("family", FAMILIES)
def test_no_fresh_item_falls_to_the_substitution(family):
    tasks = _tasks(family, 12, FRESH_SEED)
    assert all(SUBSTITUTIONS[family](task["vulnerable_source"]) == task["vulnerable_source"] for task in tasks)
    assert mechanical_report(tasks, backend=BACKEND, jobs=4)["per_family"][family]["solved"] == 0
