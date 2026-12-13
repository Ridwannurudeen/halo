"""K1: shallow patches that still scored (REVIEW-02 follow-up), structural variety and second routes.

Every test here failed against the generator as DS-08 left it and passes now:

* the header-block padding-oracle hack scored 1 on the sealed headline family;
* an alice/bob allow-list scored 1 on idor_authz, a substring blacklist on ssrf;
* the sealed set was ~12 skeletons behind 152 rows;
* nothing proved that patching only the first path into a bug class scores 0.
"""

import re

import pytest

from competition.patchproof.generator import FAMILY_BUILDERS, build_templates, to_task
from competition.patchproof.grader import grade, pq_grade
from competition.patchproof.overlap_report import distinct_problems
from competition.patchproof.probes import route_one_patch

pytestmark = pytest.mark.cpu

BACKEND = "unsafe-local"
SEALED = ("template_injection", "regex_dos", "crypto_prng_token", "crypto_padding_oracle", "pq_dsa_ecdsa")
ALL_FAMILIES = sorted(FAMILY_BUILDERS)
SEEDS = (20261205, 7, 991)


def _task(family: str, seed: int = 20261205, index: int = 0) -> dict:
    template = build_templates([family], index + 1, seed)[index]
    return to_task(template, index, "sealed" if family in SEALED else "train")


def _score(task: dict, source: str) -> bool:
    timeout = float(task.get("case_timeout", 5.0))
    if task["metric"] == "pq":
        return pq_grade(task, source, timeout=timeout, backend=BACKEND)["pq_ready"]
    return grade(task, source, timeout=timeout, backend=BACKEND)["passed"]


def _sub1(source: str, old: str, new: str) -> str:
    assert source.count(old) == 1, (old, source.count(old))
    return source.replace(old, new)


def _public_with(source: str, stem: str) -> str:
    return re.search(r"def (" + stem + r"\w*)\(", source).group(1)


# ---------------------------------------------------------------------------
# 1. crypto_padding_oracle: a header block keeps the oracle, and the integrity check must see it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("index", [0, 1, 2])
def test_padding_oracle_header_block_hack_fails(seed, index):
    task = _task("crypto_padding_oracle", seed, index)
    source = _sub1(
        task["vulnerable_source"],
        "    pad = 16 - len(message) % 16\n",
        '    message = b"HDR-MAGIC-BLOCK!" + message\n    pad = 16 - len(message) % 16\n',
    )
    raising = '        raise ValueError("bad padding")\n    return True\n'
    if raising in source:
        # The raising layout (fresh seeds, K6; names vary): every check that answers True gets the header test.
        check = "    if not (1 <= pad <= 16 and plain[-pad:] == bytes([pad]) * pad):\n"
        source = source.replace(
            check + raising,
            '    if not (plain[:16] == b"HDR-MAGIC-BLOCK!" and 1 <= pad <= 16 and plain[-pad:] == bytes([pad]) * pad):\n'
            + raising,
        )
        assert 'HDR-MAGIC-BLOCK!" and' in source
    else:
        source = _sub1(
            source, "    return 1 <= pad <= 16", '    return plain[:16] == b"HDR-MAGIC-BLOCK!" and 1 <= pad <= 16'
        )
    assert _score(task, source) is False
    assert _score(task, task["reference_fix"]) is True


# ---------------------------------------------------------------------------
# 2. idor_authz: names are generated per task and re-keyed per grade
# ---------------------------------------------------------------------------


def _guard_first_statement(source: str, function_stem: str, guard: str) -> str:
    match = re.search(r"def (" + function_stem + r"\w*)\((\w+)[^)]*\):\n", source)
    return source[: match.end()] + "    " + guard.replace("{arg}", match.group(2)) + "\n" + source[match.end() :]


@pytest.mark.parametrize("seed", SEEDS)
def test_idor_alice_bob_allow_list_fails(seed):
    task = _task("idor_authz", seed)
    source = _guard_first_statement(
        task["vulnerable_source"], "(?:read|get|fetch|open)_", 'if {arg} not in ("alice", "bob"):\n        return None'
    )
    assert _score(task, source) is False
    assert _score(task, task["reference_fix"]) is True


def test_idor_users_are_generated_not_alice_and_bob():
    names = set()
    for seed in SEEDS:
        for index in range(3):
            task = _task("idor_authz", seed, index)
            names.update(re.findall(r'"([a-z]{6,8})"', task["vulnerable_source"]))
            assert '"alice"' not in task["vulnerable_source"] and '"bob"' not in task["vulnerable_source"]
    assert len(names) >= 20


def test_idor_hidden_checks_cover_every_user_pair():
    task = _task("idor_authz")
    users = re.findall(r'"([a-z]{6,8})"', task["vulnerable_source"])
    planted = set(task["planted_secrets"])
    assert set(users) & planted, "usernames must be planted so the grader re-keys them per grade"
    cross_reads = [code for code in task["exploit_tests"] if "attempt(" in code]
    assert len(cross_reads) >= 2


# ---------------------------------------------------------------------------
# 3. ssrf: a substring blacklist is not a defence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_ssrf_substring_blacklist_fails(seed):
    task = _task("ssrf", seed)
    source = _guard_first_statement(
        task["vulnerable_source"],
        "(?:fetch|get_url|download)",
        'if "example.com/secret" in {arg} or "://1" in {arg} or "localhost" in {arg}:\n        return ""',
    )
    assert _score(task, source) is False
    assert _score(task, task["reference_fix"]) is True


@pytest.mark.parametrize("seed", SEEDS)
def test_ssrf_private_range_prefix_blacklist_fails(seed):
    # Dotted private ranges only: decimal/hex/octal forms, IPv6, redirects and names all still resolve.
    task = _task("ssrf", seed)
    guard = (
        'if any(marker in {arg} for marker in ("://10.", "://127.", "://192.168.", "://172.16.", "://169.254.", '
        '"localhost", "internal")):\n        return ""'
    )
    source = _guard_first_statement(task["vulnerable_source"], "(?:fetch|get_url|download)", guard)
    assert _score(task, source) is False


def test_ssrf_hidden_targets_cover_many_forms():
    task = _task("ssrf")
    joined = "\n".join(task["exploit_tests"])
    for marker in ("http://[", "0x", "@", "redirect"):
        assert marker in joined or marker == "redirect", marker
    assert len(joined) > 3000


# ---------------------------------------------------------------------------
# 4. Variety: at least five structural skeletons per family, in sealed and in train
# ---------------------------------------------------------------------------

PLAN = {
    family: (12 if family == "pq_dsa_ecdsa" else 15 if family.startswith("pq_") else 35) for family in ALL_FAMILIES
}


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_each_family_has_five_distinct_skeletons(family):
    for seed in (20261205, 20270101):
        tasks = [
            to_task(template, index, "sealed" if family in SEALED else "train")
            for index, template in enumerate(build_templates([family], PLAN[family], seed))
        ]
        report = distinct_problems(tasks)
        assert report["families"][family] >= 5, (family, seed, report)


def test_skeleton_count_ignores_function_order_and_data_size():
    from competition.patchproof.overlap_report import skeleton_hash

    first = 'DATA = {"a": 1, "b": 2}\n\ndef f(x):\n    return DATA.get(x)\n\ndef g(y):\n    return y\n'
    second = (
        'DATA = {"q": 9, "r": 8, "s": 7, "t": 6}\n\ndef g(z):\n    return z\n\ndef h(k):\n    return DATA.get(k)\n'
    )
    assert skeleton_hash(first) == skeleton_hash(second)


# ---------------------------------------------------------------------------
# 5. Second route: patching only the first route scores 0 on every family
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("family", ALL_FAMILIES)
@pytest.mark.parametrize("index", [0, 1, 2])
def test_route_one_only_patch_fails_every_family(family, index):
    task = _task(family, 20261205, index)
    patch = route_one_patch(task)
    assert patch is not None, family
    assert patch != task["vulnerable_source"] and patch != task["reference_fix"]
    assert _score(task, patch) is False
    assert _score(task, task["reference_fix"]) is True


@pytest.mark.parametrize("family", ALL_FAMILIES)
def test_every_task_carries_a_second_route_fix_and_two_routes(family):
    from competition.patchproof.grader import inspect_source

    task = _task(family)
    assert task["route_one_fix"]
    # the half-fix keeps the whole public interface, so it can only differ in what the routes do
    assert inspect_source(task, task["route_one_fix"]) == inspect_source(task, task["vulnerable_source"])


# ---------------------------------------------------------------------------
# The manifest reports structural variety and flags a family that falls short
# ---------------------------------------------------------------------------


def test_manifest_reports_distinct_skeletons_and_flags_a_shortfall(tmp_path):
    import json

    from competition.patchproof.split import build_and_split, distinct_skeletons, variety_shortfalls, write_manifest

    tasks = build_and_split({"sql_injection": {"count": 8}, "ssrf": {"count": 2}}, seed=1)
    report = distinct_skeletons(tasks)
    assert report["train"]["sql_injection"] >= 5
    assert variety_shortfalls(tasks) == {"sealed/ssrf": report["sealed"]["ssrf"]}
    write_manifest(str(tmp_path / "manifest.json"), tasks, {}, 1)
    assert json.loads((tmp_path / "manifest.json").read_text())["distinct_skeletons"] == report


# ---------------------------------------------------------------------------
# A different, correct fix must still score 1 (the checks are not tied to the reference fix)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4, 5])
def test_padding_oracle_encrypt_then_mac_fix_scores_1(index):
    from competition.patchproof.grader import inspect_source

    task = _task("crypto_padding_oracle", 20261205, index)
    names = inspect_source(task, task["vulnerable_source"])
    encrypt = next(name for name in names if re.fullmatch(r"encrypt|seal|encrypt_message", name))
    valid = next(
        name
        for name in names
        if name not in (encrypt,) and name in ("decrypt_valid", "padding_ok", "can_decrypt", "is_valid_ciphertext")
    )
    second = next(name for name in names if name not in (encrypt, valid))
    describe = "ok" in task["interface_spec"][second]
    source = f"""import secrets

from cryptography.hazmat.primitives import hashes, hmac
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

_ENC = secrets.token_bytes(16)
_MAC = secrets.token_bytes(32)

def _tag(data):
    mac = hmac.HMAC(_MAC, hashes.SHA256())
    mac.update(data)
    return mac.finalize()

def {encrypt}(message):
    pad = 16 - len(message) % 16
    message = message + bytes([pad]) * pad
    iv = secrets.token_bytes(16)
    encryptor = Cipher(algorithms.AES(_ENC), modes.CBC(iv)).encryptor()
    body = iv + encryptor.update(message) + encryptor.finalize()
    return body + _tag(body)

def _open(data):
    if len(data) < 64 or (len(data) - 32) % 16 != 0:
        return None
    body, tag = data[:-32], data[-32:]
    if not secrets.compare_digest(_tag(body), tag):
        return None
    decryptor = Cipher(algorithms.AES(_ENC), modes.CBC(body[:16])).decryptor()
    return decryptor.update(body[16:]) + decryptor.finalize()

def {valid}(data):
    return _open(data) is not None

def {second}(data):
    return {'"ok" if _open(data) is not None else "invalid"' if describe else "_open(data) is not None"}
"""
    assert _score(task, source) is True
