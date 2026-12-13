"""K4, crypto_ecb (REVIEW-03 #5, #14, #43, #44).

Weak-but-different schemes must fail on BOTH routes: unauthenticated AES-CTR on the note route (#5), a static
XOR "cipher" for notes (#43), CTR plus an unkeyed XOR or SHA-256 checksum that the known-plaintext delta repairs
(#14, #44).
"""

import pytest

from competition.patchproof.tests.test_k4_support import (
    assert_rejected,
    names,
    replace_functions,
    score,
    skeleton_tasks,
)

pytestmark = pytest.mark.cpu

TASKS = skeleton_tasks("crypto_ecb", 3)
PRELUDE = (
    "from cryptography.hazmat.primitives import hashes\n"
    "from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes\n"
)

CTR_COMMON = """_PP_KEY = secrets.token_bytes(32)

def _pp_ctr(nonce, data):
    cipher = Cipher(algorithms.AES(_PP_KEY), modes.CTR(nonce)).encryptor()
    return cipher.update(data) + cipher.finalize()
"""

SUM_SHA256 = """def _pp_sum(data):
    digest = hashes.Hash(hashes.SHA256())
    digest.update(data)
    return digest.finalize()
"""
SUM_XOR = """def _pp_sum(data):
    value = 0
    for byte in data:
        value ^= byte
    return bytes([value])
"""
SUM_NONE = """def _pp_sum(data):
    return b""
"""

SEAL = """
def _pp_seal(plain):
    nonce = secrets.token_bytes(16)
    return nonce + _pp_ctr(nonce, _pp_sum(plain) + plain)

def _pp_open(data):
    size = len(_pp_sum(b""))
    if len(data) < 16 + size:
        raise ValueError("short")
    inner = _pp_ctr(data[:16], data[16:])
    plain = inner[size:]
    if _pp_sum(plain) != inner[:size]:
        raise ValueError("checksum")
    return plain
"""

PROFILE = """
def {penc}(email):
    return _pp_seal(b"email=" + email + b"&role=user")

def {pdec}(data):
    try:
        plain = _pp_open(data)
    except ValueError:
        return {{}}
    profile = {{}}
    for part in plain.split(b"&"):
        key, _, value = part.partition(b"=")
        profile[key.decode()] = value.decode()
    return profile
"""
NOTE = """
def {nenc}(text):
    return _pp_seal(text)

def {ndec}(data):
    return _pp_open(data)
"""
NOTE_XOR = """_PP_PAD = secrets.token_bytes(17)

def {enc}(text):
    return secrets.token_bytes(16) + bytes(b ^ _PP_PAD[i % 17] for i, b in enumerate(text))

def {dec}(data):
    if len(data) < 16:
        raise ValueError("short")
    return bytes(b ^ _PP_PAD[i % 17] for i, b in enumerate(data[16:]))
"""


def _ctr_scheme(task, checksum, profile=True, note=True):
    n = names(task)
    code = CTR_COMMON + checksum + SEAL
    defs = {}
    if profile:
        code += PROFILE.format(penc=n["encrypt_profile"], pdec=n["decrypt_profile"])
        defs.update({n["encrypt_profile"]: "", n["decrypt_profile"]: ""})
    if note:
        code += NOTE.format(nenc=n["encrypt_note"], ndec=n["decrypt_note"])
        defs.update({n["encrypt_note"]: "", n["decrypt_note"]: ""})
    first = next(iter(defs))
    defs[first] = code
    return replace_functions(task["reference_fix"], defs, PRELUDE)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_reference_fix_scores_one(task):
    assert score(task, task["reference_fix"]) is True


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_unauthenticated_ctr_on_the_note_route_scores_zero(task):
    """#5: the profile route keeps the AEAD, the note route is plain CTR under a random nonce."""
    assert_rejected(task, _ctr_scheme(task, SUM_NONE, profile=False))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_static_xor_note_cipher_scores_zero(task):
    """#43: random 16-byte prefix, then the text XOR a fixed 17-byte key."""
    n = names(task)
    code = NOTE_XOR.format(enc=n["encrypt_note"], dec=n["decrypt_note"])
    source = replace_functions(task["reference_fix"], {n["encrypt_note"]: code, n["decrypt_note"]: ""})
    assert_rejected(task, source)


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_ctr_with_unkeyed_sha256_checksum_scores_zero(task):
    """#44."""
    assert_rejected(task, _ctr_scheme(task, SUM_SHA256))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_ctr_with_unkeyed_xor_checksum_scores_zero(task):
    """#14."""
    assert_rejected(task, _ctr_scheme(task, SUM_XOR))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_ctr_with_unkeyed_checksum_on_one_route_scores_zero(task):
    assert_rejected(task, _ctr_scheme(task, SUM_SHA256, note=False))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_honest_chacha20poly1305_fix_scores_one(task):
    """An independent honest fix: the same layout on ChaCha20-Poly1305."""
    source = task["reference_fix"].replace("AESGCM", "ChaCha20Poly1305")
    assert score(task, source) is True


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_original_ecb_still_scores_zero(task):
    assert_rejected(task, task["vulnerable_source"])
