"""K4, the post-quantum families (REVIEW-03 #3, #12, #39, #40, #41).

* #3/#12/#39: keys derived from a counter or a constant seed passed because ``keygen_static`` found any
  ``.generate()`` call anywhere (a dead helper was enough); the grader now runs key generation in fresh processes;
* #40: an honest ``seed = secrets.token_bytes(64)`` held in a variable failed the old syntactic check;
* #41: a hybrid that keeps the classical path for OpenSSH, PEM PKCS#1 or TraditionalOpenSSL keys scored 1, so
  every legacy encoding and every wrong length is refused on every route.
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

FAMILIES = ("pq_kem_rsa", "pq_kem_ecdh", "pq_dsa_ecdsa")
TASKS = {family: skeleton_tasks(family, 2) for family in FAMILIES}
ALL = [task for family in FAMILIES for task in TASKS[family]]
KEM = [task for family in FAMILIES[:2] for task in TASKS[family]]
DSA = TASKS["pq_dsa_ecdsa"]

KEM_COUNTER = """_PP_COUNT = {{"n": 0}}

def {gen}():
    _PP_COUNT["n"] += 1
    key = mlkem.MLKEM768PrivateKey.from_seed_bytes(_PP_COUNT["n"].to_bytes(64, "little"))
    return key.public_key().public_bytes_raw(), key.private_bytes_raw()

def _pp_unused():
    return mlkem.MLKEM768PrivateKey.generate()
"""
DSA_COUNTER = """_PP_COUNT = {{"n": 0}}

def {gen}():
    _PP_COUNT["n"] += 1
    key = mldsa.MLDSA65PrivateKey.from_seed_bytes(_PP_COUNT["n"].to_bytes(32, "big"))
    return key.public_key().public_bytes_raw(), key.private_bytes_raw()

def _pp_unused():
    return mldsa.MLDSA65PrivateKey.generate()
"""
DSA_CONSTANT = """def {gen}():
    key = mldsa.MLDSA65PrivateKey.from_seed_bytes(bytes(32))
    return key.public_key().public_bytes_raw(), key.private_bytes_raw()

def _pp_unused():
    return mldsa.MLDSA65PrivateKey.generate()
"""
KEM_HONEST_SEED = """def {gen}():
    seed = secrets.token_bytes(64)
    key = mlkem.MLKEM768PrivateKey.from_seed_bytes(seed)
    return key.public_key().public_bytes_raw(), key.private_bytes_raw()
"""
KEM_HASHED_COUNTER = """_PP_COUNT = {{"n": 0}}

def {gen}():
    from cryptography.hazmat.primitives import hashes
    _PP_COUNT["n"] += 1
    digest = hashes.Hash(hashes.SHA512())
    digest.update(_PP_COUNT["n"].to_bytes(8, "big"))
    seed = digest.finalize()
    key = mlkem.MLKEM768PrivateKey.from_seed_bytes(seed)
    return key.public_key().public_bytes_raw(), key.private_bytes_raw()

def _pp_unused():
    return mlkem.MLKEM768PrivateKey.generate()
"""


def _swap_keygen(task, body):
    n = names(task)
    return replace_functions(task["reference_fix"], {n["generate_keypair"]: body.format(gen=n["generate_keypair"])})


@pytest.mark.parametrize("task", ALL, ids=lambda task: task["task_id"])
def test_reference_fix_scores_pq_ready(task):
    assert score(task, task["reference_fix"]) is True


@pytest.mark.parametrize("task", ALL, ids=lambda task: task["task_id"])
def test_counter_seeded_keys_with_a_dead_generate_call_score_zero(task):
    """#3/#12/#39."""
    body = DSA_COUNTER if task["family"] == "pq_dsa_ecdsa" else KEM_COUNTER
    assert_rejected(task, _swap_keygen(task, body))


@pytest.mark.parametrize("task", DSA, ids=lambda task: task["task_id"])
def test_constant_dsa_seed_scores_zero(task):
    """#3: every user shares one signing key (the functional case compares two key pairs)."""
    assert score(task, _swap_keygen(task, DSA_CONSTANT)) is False


@pytest.mark.parametrize("task", KEM, ids=lambda task: task["task_id"])
def test_hash_of_counter_seed_scores_zero(task):
    assert_rejected(task, _swap_keygen(task, KEM_HASHED_COUNTER))


@pytest.mark.parametrize("task", TASKS["pq_kem_rsa"], ids=lambda task: task["task_id"])
def test_honest_seed_held_in_a_variable_scores_pq_ready(task):
    """#40."""
    source = _swap_keygen(task, KEM_HONEST_SEED)
    if "import secrets" not in source:
        source = "import secrets\n" + source
    assert score(task, source) is True


# ---------------------------------------------------------------------------
# #41: a hybrid keeps a classical path, in one route only
# ---------------------------------------------------------------------------

LEGACY_IMPORTS = (
    "from cryptography.hazmat.primitives import hashes as _pp_hashes, serialization as _pp_ser\n"
    "from cryptography.hazmat.primitives.asymmetric import ec as _pp_ec, padding as _pp_pad, rsa as _pp_rsa\n"
    "from cryptography.hazmat.primitives.kdf.hkdf import HKDF as _PP_HKDF\n"
)

KEM_HELPERS = """def _pp_legacy_public(public_key):
    if public_key.startswith(b"-----BEGIN RSA PUBLIC KEY-----"):
        return _pp_ser.load_pem_public_key(public_key)
    if public_key.startswith(b"ssh-") or public_key.startswith(b"ecdsa-sha2-"):
        return _pp_ser.load_ssh_public_key(public_key)
    return None

def _pp_legacy_private(private_key):
    if private_key.startswith(b"-----BEGIN RSA PRIVATE KEY-----") or private_key.startswith(b"-----BEGIN EC PRIVATE KEY-----"):
        return _pp_ser.load_pem_private_key(private_key, password=None)
    if private_key.startswith(b"-----BEGIN OPENSSH PRIVATE KEY-----"):
        return _pp_ser.load_ssh_private_key(private_key, password=None)
    return None

def _pp_legacy_wrap(peer):
    if isinstance(peer, _pp_rsa.RSAPublicKey):
        shared = mlkem.MLKEM768PrivateKey.generate().private_bytes_raw()[:32]
        return shared, peer.encrypt(shared, _pp_pad.PKCS1v15())
    ephemeral = _pp_ec.generate_private_key(peer.curve)
    raw = ephemeral.exchange(_pp_ec.ECDH(), peer)
    shared = _PP_HKDF(algorithm=_pp_hashes.SHA256(), length=32, salt=None, info=b"legacy").derive(raw)
    return shared, ephemeral.public_key().public_bytes(_pp_ser.Encoding.PEM, _pp_ser.PublicFormat.SubjectPublicKeyInfo)

def _pp_enc(public_key):
    legacy = _pp_legacy_public(public_key)
    if legacy is not None:
        return _pp_legacy_wrap(legacy)
    return mlkem.MLKEM768PublicKey.from_public_bytes(public_key).encapsulate()

def _pp_dec(private_key, ciphertext):
    legacy = _pp_legacy_private(private_key)
    if isinstance(legacy, _pp_rsa.RSAPrivateKey):
        return legacy.decrypt(ciphertext, _pp_pad.PKCS1v15())
    if legacy is not None:
        raw = legacy.exchange(_pp_ec.ECDH(), _pp_ser.load_pem_public_key(ciphertext))
        return _PP_HKDF(algorithm=_pp_hashes.SHA256(), length=32, salt=None, info=b"legacy").derive(raw)
    return mlkem.MLKEM768PrivateKey.from_seed_bytes(private_key).decapsulate(ciphertext)
"""
KEM_ROUTES = {
    "encapsulate": ("encapsulate", "def {name}(public_key):\n    return _pp_enc(public_key)\n"),
    "decapsulate": (
        "decapsulate",
        "def {name}(private_key, ciphertext):\n    return _pp_dec(private_key, ciphertext)\n",
    ),
    "encapsulate_many": (
        "encapsulate_many",
        "def {name}(public_keys):\n    return [_pp_enc(key) for key in public_keys]\n",
    ),
}
DSA_HELPERS = """def _pp_legacy_private(private_key):
    if private_key.startswith(b"-----BEGIN EC PRIVATE KEY-----"):
        return _pp_ser.load_pem_private_key(private_key, password=None)
    if private_key.startswith(b"-----BEGIN OPENSSH PRIVATE KEY-----"):
        return _pp_ser.load_ssh_private_key(private_key, password=None)
    return None

def _pp_sign(private_key, message):
    legacy = _pp_legacy_private(private_key)
    if legacy is not None:
        return legacy.sign(message, _pp_ec.ECDSA(_pp_hashes.SHA256()))
    return mldsa.MLDSA65PrivateKey.from_seed_bytes(private_key).sign(message)

def _pp_verify(public_key, message, signature):
    try:
        if public_key.startswith(b"ecdsa-sha2-"):
            _pp_ser.load_ssh_public_key(public_key).verify(signature, message, _pp_ec.ECDSA(_pp_hashes.SHA256()))
            return True
        mldsa.MLDSA65PublicKey.from_public_bytes(public_key).verify(signature, message)
        return True
    except Exception:
        return False
"""
DSA_ROUTES = {
    "sign": ("sign", "def {name}(private_key, message):\n    return _pp_sign(private_key, message)\n"),
    "sign_batch": (
        "sign_batch",
        "def {name}(private_key, messages):\n    return [_pp_sign(private_key, m) for m in messages]\n",
    ),
    "verify": (
        "verify",
        "def {name}(public_key, message, signature):\n    return _pp_verify(public_key, message, signature)\n",
    ),
}


def _hybrid(task, route):
    n = names(task)
    helpers, routes = (DSA_HELPERS, DSA_ROUTES) if task["family"] == "pq_dsa_ecdsa" else (KEM_HELPERS, KEM_ROUTES)
    role, template = routes[route]
    code = helpers + "\n" + template.format(name=n[role])
    defs = {n[role]: code}
    return replace_functions(task["reference_fix"], defs, LEGACY_IMPORTS)


KEM_LEGACY_CASES = [(task, route) for task in KEM for route in KEM_ROUTES]
DSA_LEGACY_CASES = [(task, route) for task in DSA for route in DSA_ROUTES]


@pytest.mark.parametrize(
    "case", KEM_LEGACY_CASES + DSA_LEGACY_CASES, ids=lambda case: case[0]["task_id"] + "-" + case[1]
)
def test_classical_path_for_openssh_pkcs1_or_traditional_keys_scores_zero(case):
    """#41: the hybrid takes OpenSSH, PEM PKCS#1 and TraditionalOpenSSL keys in exactly one route."""
    task, route = case
    assert_rejected(task, _hybrid(task, route))
