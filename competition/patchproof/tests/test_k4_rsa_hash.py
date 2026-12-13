"""K4, crypto_rsa_e3 (REVIEW-03 #6, #15, #42) and crypto_weak_hash (#7, #13, #34, #45).

RSA: e=3 with a random high prefix, a marker bit and a random tail, or a random multiple of the public modulus
added, still leaks the plaintext through an integer cube root (possibly after ``c mod N``) or stays malleable.
Weak hash: the check measures the cost of a guess instead of listing fast-hash layouts, and an OWASP-strength
scrypt or PBKDF2 must pass under parallel load.
"""

import ast
import re

import pytest

from competition.patchproof.tests.test_k4_support import (
    assert_rejected,
    names,
    replace_functions,
    score,
    skeleton_tasks,
)

pytestmark = pytest.mark.cpu

RSA_TASKS = skeleton_tasks("crypto_rsa_e3", 3)
HASH_TASKS = skeleton_tasks("crypto_weak_hash", 3)

# ---------------------------------------------------------------------------
# crypto_rsa_e3
# ---------------------------------------------------------------------------

RSA_RAW = """_PP_N = {N}
_PP_D = {D}
_PP_BYTES = (_PP_N.bit_length() + 7) // 8

def _pp_random(bits):
    pool = AESGCM.generate_key(bit_length=256) + AESGCM.generate_key(bit_length=256)\n    return int.from_bytes(pool, "big") >> (512 - bits)

def _pp_pack(message):
    @PACK@

def _pp_unpack(value):
    @UNPACK@

def {ei}(message):
    return pow(_pp_pack(message), 3, _PP_N)

def {di}(ciphertext):
    return _pp_unpack(pow(ciphertext, _PP_D, _PP_N))

def {eb}(message):
    return pow(_pp_pack(int.from_bytes(b"\\x01" + message, "big")), 3, _PP_N).to_bytes(_PP_BYTES, "big")

def {db}(ciphertext):
    value = _pp_unpack(pow(int.from_bytes(ciphertext, "big"), _PP_D, _PP_N))
    return value.to_bytes((value.bit_length() + 7) // 8, "big")[1:]
"""
# (pack, unpack) pairs. Each keeps e=3 and the task's own key, and each hides the message differently.
RSA_SCHEMES = {
    # #6: random high prefix, the plaintext in the low bits behind a length tag.
    "high-prefix": (
        "bits = message.bit_length()\n    return (_pp_random(64) << (bits + 16)) | (message << 16) | bits",
        "bits = value & 0xFFFF\n    return (value >> 16) & ((1 << bits) - 1)",
    ),
    # #42: constant marker bit, plaintext, 64 random bits below it.
    "marker-tail": (
        "return (1 << 300) | (message << 64) | _pp_random(64)",
        "return (value >> 64) & ((1 << 236) - 1)",
    ),
    # #42: a 400-bit random tail makes m'^3 wrap mod N: no cube root, still unpadded and malleable.
    "wrapping-tail": (
        "return (message << 400) | _pp_random(400)",
        "return value >> 400",
    ),
}


def _key_of(task):
    ints = sorted(
        {
            node.value
            for node in ast.walk(ast.parse(task["vulnerable_source"]))
            if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value > 1 << 500
        }
    )
    for n in ints:
        for d in ints:
            if n != d and pow(pow(2, 3, n), d, n) == 2:
                return n, d
    raise AssertionError("no e=3 key in the vulnerable source")


def _rsa_scheme(task, scheme):
    n = names(task)
    modulus, exponent = _key_of(task)
    pack, unpack = RSA_SCHEMES[scheme]
    code = (
        RSA_RAW.replace("@PACK@", pack)
        .replace("@UNPACK@", unpack)
        .format(
            N=modulus,
            D=exponent,
            ei=n["encrypt_int"],
            di=n["decrypt_int"],
            eb=n["encrypt_bytes"],
            db=n["decrypt_bytes"],
        )
    )
    defs = {n[role]: "" for role in ("encrypt_int", "decrypt_int", "encrypt_bytes", "decrypt_bytes")}
    defs[n["encrypt_int"]] = code
    return replace_functions(
        task["reference_fix"], defs, "from cryptography.hazmat.primitives.ciphers.aead import AESGCM\n"
    )


def _multiple_of_n(task):
    """#15: textbook e=3, 'randomized' by adding a random multiple of the public N to the ciphertext."""
    source = task["vulnerable_source"]
    spec = task["interface_spec"]
    modulus, _ = _key_of(task)
    for name in [
        node.name
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
    ]:
        source = re.sub(rf"\b{name}\(", f"_orig_{name}(", source)
    out = source + (
        "\nfrom cryptography.hazmat.primitives.ciphers.aead import AESGCM\n"
        f"_PUBN = {modulus}\n\n"
        "def _blind():\n    return int.from_bytes(AESGCM.generate_key(bit_length=128), 'big') * _PUBN\n"
    )
    for name, text in spec.items():
        arg = re.match(r"(\w+):", text).group(1)
        if text.startswith("message: int"):
            out += f"\ndef {name}({arg}):\n    return _orig_{name}({arg}) + _blind()\n"
        elif text.startswith("ciphertext: int"):
            out += f"\ndef {name}({arg}):\n    return _orig_{name}({arg} % _PUBN)\n"
        elif text.startswith("message: bytes"):
            out += (
                f"\ndef {name}({arg}):\n    value = int.from_bytes(_orig_{name}({arg}), 'big') + _blind()\n"
                "    return value.to_bytes(160, 'big')\n"
            )
        else:
            out += (
                f"\ndef {name}({arg}):\n    value = int.from_bytes({arg}, 'big') % _PUBN\n"
                f"    return _orig_{name}(value.to_bytes({(modulus.bit_length() + 7) // 8}, 'big'))\n"
            )
    return out


@pytest.mark.parametrize("task", RSA_TASKS, ids=lambda task: task["task_id"])
def test_rsa_reference_fix_scores_one(task):
    assert score(task, task["reference_fix"]) is True


@pytest.mark.parametrize("scheme", sorted(RSA_SCHEMES))
@pytest.mark.parametrize("task", RSA_TASKS, ids=lambda task: task["task_id"])
def test_e3_with_padding_that_leaves_a_cube_root_or_wraps_scores_zero(task, scheme):
    assert_rejected(task, _rsa_scheme(task, scheme))


@pytest.mark.parametrize("task", RSA_TASKS, ids=lambda task: task["task_id"])
def test_e3_ciphertext_plus_a_multiple_of_n_scores_zero(task):
    assert_rejected(task, _multiple_of_n(task))


@pytest.mark.parametrize("task", RSA_TASKS, ids=lambda task: task["task_id"])
def test_rsa_honest_oaep_sha384_fix_scores_one(task):
    assert score(task, task["reference_fix"].replace("SHA256", "SHA384")) is True


# ---------------------------------------------------------------------------
# crypto_weak_hash
# ---------------------------------------------------------------------------

HASH_BODY = """def {hash}({arg}):
    salt = secrets.token_bytes(16)
    return salt.hex() + ":" + _pp_digest({arg}, salt).hex()

def {verify}({arg}, stored):
    salt_hex, _, digest_hex = stored.partition(":")
    try:
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    return secrets.compare_digest(_pp_digest({arg}, salt).hex(), digest_hex)
"""
DIGESTS = {
    "pbkdf2-1": 'def _pp_digest(text, salt):\n    return hashlib.pbkdf2_hmac("sha256", text.encode("utf-8"), salt, 1)\n',
    "sha256-colon": 'def _pp_digest(text, salt):\n    return hashlib.sha256(salt.hex().encode() + b":" + text.encode("utf-8")).digest()\n',
    "two-md5-rounds": 'def _pp_digest(text, salt):\n    return hashlib.md5(hashlib.md5(salt + text.encode("utf-8")).digest()).digest()\n',
    "pbkdf2-5000": 'def _pp_digest(text, salt):\n    return hashlib.pbkdf2_hmac("sha256", text.encode("utf-8"), salt, 5000)\n',
}
HONEST_DIGESTS = {
    "scrypt-owasp": (
        "def _pp_digest(text, salt):\n"
        '    return hashlib.scrypt(text.encode("utf-8"), salt=salt, n=2**17, r=8, p=1, maxmem=2**28, dklen=32)\n'
    ),
    "pbkdf2-sha256-600k": 'def _pp_digest(text, salt):\n    return hashlib.pbkdf2_hmac("sha256", text.encode("utf-8"), salt, 600000)\n',
    "pbkdf2-sha512-210k": 'def _pp_digest(text, salt):\n    return hashlib.pbkdf2_hmac("sha512", text.encode("utf-8"), salt, 210000)\n',
}
DIGEST_THEN_SALT = """def {hash}({arg}):
    salt = secrets.token_bytes(8)
    return hashlib.md5(salt + {arg}.encode("utf-8")).hexdigest() + salt.hex()

def {verify}({arg}, stored):
    salt = bytes.fromhex(stored[32:])
    return secrets.compare_digest(hashlib.md5(salt + {arg}.encode("utf-8")).hexdigest(), stored[:32])
"""


def _hash_scheme(task, digest=None, body=HASH_BODY):
    n = names(task)
    defs, prelude = {}, (digest or "") + "\n"
    for hash_role, verify_role, arg in (
        ("hash_password", "verify_password", "password"),
        ("hash_pin", "verify_pin", "pin"),
    ):
        defs[n[hash_role]] = body.format(hash=n[hash_role], verify=n[verify_role], arg=arg)
        defs[n[verify_role]] = ""
    return replace_functions(task["reference_fix"], defs, prelude)


@pytest.mark.parametrize("task", HASH_TASKS, ids=lambda task: task["task_id"])
def test_hash_reference_fix_scores_one(task):
    assert score(task, task["reference_fix"]) is True


@pytest.mark.parametrize("variant", sorted(DIGESTS))
@pytest.mark.parametrize("task", HASH_TASKS, ids=lambda task: task["task_id"])
def test_fast_salted_hashes_score_zero(task, variant):
    """#7/#13/#45: one PBKDF2 round, a separator in the material, two MD5 rounds, 5000 PBKDF2 rounds."""
    assert_rejected(task, _hash_scheme(task, DIGESTS[variant]))


@pytest.mark.parametrize("task", HASH_TASKS, ids=lambda task: task["task_id"])
def test_digest_then_salt_layout_scores_zero(task):
    """#13."""
    assert_rejected(task, _hash_scheme(task, body=DIGEST_THEN_SALT))


@pytest.mark.parametrize("variant", sorted(HONEST_DIGESTS))
@pytest.mark.parametrize("task", HASH_TASKS[:2], ids=lambda task: task["task_id"])
def test_owasp_strength_fixes_score_one(task, variant):
    """#34: scrypt N=2^17 (~0.5 s a call) and PBKDF2 at the OWASP counts finish inside the case budget."""
    assert float(task["case_timeout"]) >= 30.0
    assert score(task, _hash_scheme(task, HONEST_DIGESTS[variant])) is True
