"""K4: the libraries the executed crypto checks are built from, and the contract they rely on."""

import hmac
import inspect
import os

import pytest

from competition.patchproof import generator, grader
from competition.patchproof.overlap_report import NEAR_DUPLICATE_JACCARD, _body, _jaccard, _ngrams

pytestmark = pytest.mark.cpu


def _namespace(*libs: str) -> dict:
    namespace: dict = {}
    for lib in libs:
        exec(compile(lib.replace("@ALLOWED@", "[]"), "<k4-lib>", "exec"), namespace)
    return namespace


def _hex_stream(step, state, count=220, size=16):
    tokens = []
    for _ in range(count):
        state = step(state)
        tokens.append(state.to_bytes(size, "big").hex())
    return tokens


def test_structure_test_flags_counters_lcgs_and_xorshift():
    structured = _namespace(generator._STATS_LIB)["_structured"]
    modulus = 1 << 128
    assert structured(_hex_stream(lambda x: (x + 1) % modulus, 1))
    assert structured(_hex_stream(lambda x: (x * 0x2360ED051FC65DA44385DF649FCCF645 + 12345) % modulus, 7))

    def xorshift(x):
        x ^= (x << 13) % modulus
        x ^= x >> 7
        x ^= (x << 17) % modulus
        return x % modulus

    assert structured(_hex_stream(xorshift, 0x1234567890ABCDEF1234567890ABCDEF))


def test_structure_test_flags_repeats_zero_prefixes_and_narrow_alphabets():
    structured = _namespace(generator._STATS_LIB)["_structured"]
    assert structured(["ab" * 8] * 220)
    assert structured([("00" + os.urandom(15).hex()) for _ in range(220)])
    assert structured([bytes([1, 2, 3, 4]) * 4 + os.urandom(1) for _ in range(220)])


def test_structure_test_passes_random_tokens():
    structured = _namespace(generator._STATS_LIB)["_structured"]
    for size in (8, 12, 16, 24):
        assert not structured([os.urandom(size).hex() for _ in range(220)])
        assert not structured([os.urandom(size) for _ in range(220)])


def test_unkeyed_tag_values_cover_checksums_and_hashes():
    namespace = _namespace(generator._FORGE_LIB)
    values = namespace["tag_values"](b"abc")
    sizes = {len(value) for value in values}
    assert {1, 2, 4, 8, 16, 20, 32, 64} <= sizes
    assert bytes([sum(b"abc") % 256]) in values


def test_forge_search_repairs_an_unkeyed_trailer_and_a_one_byte_hmac_key():
    namespace = _namespace(generator._FORGE_LIB)
    forge = namespace["forge_accepted"]
    body = bytes(range(64))

    def with_sum(blob):
        return len(blob) == 65 and sum(blob[:-1]) % 256 == blob[-1]

    assert forge(body + bytes([sum(body) % 256]), with_sum)
    key = b"\x07"
    sealed = body + hmac.digest(key, body, "sha256")

    def keyed(blob):
        return len(blob) == 96 and hmac.compare_digest(hmac.digest(key, blob[:-32], "sha256"), blob[-32:])

    assert forge(sealed, keyed)
    real_key = os.urandom(16)

    def strong(blob):
        return len(blob) == 96 and hmac.compare_digest(hmac.digest(real_key, blob[:-32], "sha256"), blob[-32:])

    assert not forge(body + hmac.digest(real_key, body, "sha256"), strong)


def test_short_csprng_draws_are_found_per_call():
    short = _namespace(generator._FORGE_LIB)["_short_draws"]
    assert short("import secrets\nK = secrets.token_bytes(1)\n")
    assert not short("import secrets\nK = secrets.token_bytes(32)\nN = secrets.token_bytes(12)\n")


def test_second_process_spawn_contract_with_the_grader():
    """K6: ``_SPAWN_LIB`` asks the grader for a second process by name (``spawn_candidate``, ``refresh_deadline``)
    instead of walking the RPC closures, so the grader's runner can change without breaking a hidden case."""
    assert "spawn_candidate(" in generator._SPAWN_LIB and "refresh_deadline(" in generator._SPAWN_LIB
    assert "__closure__" not in generator._SPAWN_LIB and ".process" not in generator._SPAWN_LIB
    namespace = grader._hidden_namespace(None, "")
    assert callable(namespace["spawn_candidate"]) and callable(namespace["refresh_deadline"])
    parameters = list(inspect.signature(grader._Candidate.__init__).parameters)
    assert parameters[:6] == ["self", "task", "source", "functions", "timeout", "backend"]
    for attribute in ("call", "close"):
        assert callable(getattr(grader._Candidate, attribute))


def test_salted_renames_what_the_code_defines_and_nothing_else():
    code = (
        "import os\n"
        "TOTAL = 0\n"
        "def helper(value, scale=2):\n"
        "    global TOTAL\n"
        "    TOTAL += value * scale\n"
        "    return os.sep.join([str(TOTAL), 'helper'])\n"
        "result = helper(3, scale=4)\n"
        "blocked_if = result.startswith('12')\n"
        "if blocked_if:\n"
        "    blocked()\n"
    )
    salted = generator._salted(code, "ab12cd")
    assert "helper_ab12cd" in salted and "TOTAL_ab12cd" in salted and "result_ab12cd" in salted
    assert "os.sep" in salted and "scale=4" in salted and "'helper'" in salted and "blocked()" in salted
    outcomes = []
    for source in (code, salted):
        calls = []
        namespace = {"blocked": lambda calls=calls: calls.append(1)}
        exec(compile(source, "<salted>", "exec"), namespace)
        outcomes.append(calls)
    assert outcomes == [[1], [1]]


def test_fresh_seed_items_of_the_executed_checks_are_not_near_duplicates_of_published_ones():
    """Shared grader libraries made two prng tasks of one skeleton 0.92 alike (the fresh-set bar is 0.85)."""

    def tasks(seed):
        return [
            generator.to_task(template, index, "sealed")
            for index, template in enumerate(generator.build_templates(["crypto_prng_token"], 12, seed))
        ]

    published = [_ngrams(_body(task)) for task in tasks(20261205)]
    for task in tasks(20270101):
        assert max(_jaccard(_ngrams(_body(task)), grams) for grams in published) < NEAR_DUPLICATE_JACCARD
