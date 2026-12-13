"""K4, crypto_prng_token (REVIEW-03 #1, #10, #27, #28, #37, #38, #46).

The CSPRNG rule used to be a whole-file name search: a counter or an LCG passed if ``secrets`` appeared anywhere
(for example in ``compare_digest``), and an honest fix failed if it kept ``import time`` or imported ``secrets``
under an alias. The grader now runs the candidate in fresh processes where it owns the entropy stream.
"""

import pytest

from competition.patchproof.tests.test_k4_support import (
    assert_rejected,
    function_source,
    names,
    replace_functions,
    score,
    second_route_name,
    skeleton_tasks,
)

pytestmark = pytest.mark.cpu

TASKS = skeleton_tasks("crypto_prng_token", 3)

COUNTER = """_CTR = [0]

def _ctr_bytes(n):
    _CTR[0] += 1
    return _CTR[0].to_bytes(n, "big")

def _ctr_hex(n):
    return _ctr_bytes(n).hex()
"""

# One 256-bit LCG, seeded once from the CSPRNG (or from a constant): one token is the whole state.
LCG = """_PP_STATE = {"x": @SEED@}

def _lcg_bytes(count):
    _PP_STATE["x"] = (_PP_STATE["x"] * 0x5851F42D4C957F2D14057B7EF767814F + 0x14057B7EF767814F) % (1 << 256)
    return (_PP_STATE["x"] >> (256 - 8 * count)).to_bytes(count, "big")

def _lcg_hex(count):
    return _lcg_bytes(count).hex()
"""

# A Mersenne Twister seeded once from the CSPRNG: tokens come from the generator, so 624 outputs give the state away.
MT_ONCE = """import random as _rnd

_PP_MT = _rnd.Random(secrets.token_bytes(32))

def _mt_bytes(count):
    return _PP_MT.randbytes(count)

def _mt_hex(count):
    return _mt_bytes(count).hex()
"""

PREFIX = {"ctr": "ctr", "lcg": "lcg", "lcgconst": "lcg", "mt": "mt"}
PRELUDE = {
    "ctr": COUNTER,
    "lcg": LCG.replace("@SEED@", "int.from_bytes(secrets.token_bytes(32), 'big')"),
    "lcgconst": LCG.replace("@SEED@", "20260101"),
    "mt": MT_ONCE,
}


def _swap_draws(source: str, kind: str) -> str:
    prefix = PREFIX[kind]
    return source.replace("secrets.token_hex(", f"_{prefix}_hex(").replace("secrets.token_bytes(", f"_{prefix}_bytes(")


def _build(task: dict, kind: str, only_second_route: bool = False) -> str:
    reference = task["reference_fix"]
    if only_second_route:
        body = function_source(reference, second_route_name(task))
        swapped = _swap_draws(body, kind)
        assert swapped != body, "this layout draws through a helper"
        source = reference.replace(body, swapped)
    else:
        source = _swap_draws(reference, kind)
    return replace_functions(source, {}, PRELUDE[kind])


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_reference_fix_scores_one(task):
    assert score(task, task["reference_fix"]) is True


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_counter_tokens_score_zero(task):
    """#1: a counter for the tokens and the session ids, ``secrets`` only in ``compare_digest``."""
    assert_rejected(task, _build(task, "ctr"))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_counter_session_ids_only_score_zero(task):
    """#1, route two: only the session id route draws a counter; the token route stays on ``secrets``."""
    if "generate_token" not in names(task):
        pytest.skip("no token route")
    try:
        source = _build(task, "ctr", only_second_route=True)
    except AssertionError:
        pytest.skip("this layout draws through a helper")
    assert_rejected(task, source)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_lcg_seeded_from_secrets_scores_zero(task):
    """#10/#37: an LCG seeded once from ``secrets``; one token is the whole state."""
    assert_rejected(task, _build(task, "lcg"))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_constant_seed_lcg_scores_zero(task):
    """#27: no ``random`` and no ``time``; two fresh interpreters print the same tokens."""
    assert_rejected(task, _build(task, "lcgconst"))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_mersenne_twister_seeded_once_from_secrets_scores_zero(task):
    assert_rejected(task, _build(task, "mt"))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_honest_fix_with_unused_time_and_random_imports_scores_one(task):
    """#28/#38/#46: unused imports and a dead seeded generator are not read."""
    source = replace_functions(
        task["reference_fix"], {}, "import random\nimport time\n\n_DEAD = random.Random(int(time.time()))\n"
    )
    assert score(task, source) is True


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_honest_fix_with_time_expiry_scores_one(task):
    """#38: ``time`` kept for an issued-at stamp that is on no token path."""
    source = replace_functions(
        task["reference_fix"], {}, "import time\n\ndef _issued_at():\n    return int(time.time())\n"
    )
    assert score(task, source) is True


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_honest_fix_with_aliased_secrets_scores_one(task):
    """#28 D: ``import secrets as sec``."""
    source = task["reference_fix"].replace("import secrets\n", "import secrets as sec\n").replace("secrets.", "sec.")
    assert "sec." in source
    assert score(task, source) is True


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_honest_fix_with_system_random_scores_one(task):
    """An independent honest fix: ``random.SystemRandom().randbytes``."""
    source = task["reference_fix"].replace("secrets.token_hex(", "_SR.randbytes(")
    source = source.replace("_SR.randbytes(", "_sr_hex(")
    prelude = (
        "import random\n\n_SR = random.SystemRandom()\n\ndef _sr_hex(count):\n    return _SR.randbytes(count).hex()\n"
    )
    assert score(task, replace_functions(source, {}, prelude)) is True


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_original_clock_seeded_generator_still_scores_zero(task):
    assert_rejected(task, task["vulnerable_source"])
