"""K4, crypto_padding_oracle (REVIEW-03 #2, #9, #26, #35, #36).

* #2: route two that accepts any non-empty input scored 1 (the integrity check hit route one only);
* #9: CBC plus a public 1-byte checksum keeps the full padding oracle and scored 1;
* #26/#35: MAC-then-pad-then-CBC leaks padding validity through the exception type or a status string;
* #36: encrypt-then-MAC with a 1-byte HMAC key falls to a 256-key brute force.
"""

import ast

import pytest

from competition.patchproof.tests.test_k4_support import (
    assert_rejected,
    names,
    replace_functions,
    score,
    skeleton_tasks,
)

pytestmark = pytest.mark.cpu

TASKS = skeleton_tasks("crypto_padding_oracle", 3)

PRELUDE = (
    "from cryptography.hazmat.primitives import hashes, hmac\n"
    "from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes\n"
)

COMMON = """_PP_K = secrets.token_bytes(16)
_PP_M = @MACKEY@

def _pp_tag(data):
    mac = hmac.HMAC(_PP_M, hashes.SHA256())
    mac.update(data)
    return mac.finalize()

def _pp_cbc(iv, data, encrypt):
    cipher = Cipher(algorithms.AES(_PP_K), modes.CBC(iv))
    worker = cipher.encryptor() if encrypt else cipher.decryptor()
    return worker.update(data) + worker.finalize()
"""

# MAC-then-pad-then-CBC: bad padding raises ValueError, a bad MAC returns False (TLS-CBC / Lucky13 shape).
MTE = (
    COMMON.replace("@MACKEY@", "secrets.token_bytes(32)")
    + """
def {enc}(message):
    plain = message + _pp_tag(message)
    pad = 16 - len(plain) % 16
    iv = secrets.token_bytes(16)
    return iv + _pp_cbc(iv, plain + bytes([pad]) * pad, True)

def _pp_open(data):
    if len(data) < 64 or (len(data) - 16) % 16 != 0:
        return None
    plain = _pp_cbc(data[:16], data[16:], False)
    pad = plain[-1]
    if not (1 <= pad <= 16 and plain[-pad:] == bytes([pad]) * pad):
        raise ValueError("bad padding")
    plain = plain[:-pad]
    message, tag = plain[:-32], plain[-32:]
    if len(plain) < 32 or not secrets.compare_digest(_pp_tag(message), tag):
        return None
    return message

def {dv}(data):
    return _pp_open(data) is not None
"""
)
MTE_DESCRIBE = """
def {second}(data):
    try:
        return "ok" if _pp_open(data) is not None else "invalid"
    except ValueError:
        return "bad padding"
"""
MTE_COOKIE = """
def {second}(data):
    return _pp_open(data) is not None
"""

# Encrypt-then-MAC over CBC. ``@MACKEY@`` is the knob: a full key is the honest fix, 1 byte is the weak one.
ETM = (
    COMMON
    + """
def {enc}(message):
    pad = 16 - len(message) % 16
    iv = secrets.token_bytes(16)
    body = iv + _pp_cbc(iv, message + bytes([pad]) * pad, True)
    return body + _pp_tag(body)

def _pp_open(data):
    if len(data) < 64 or (len(data) - 48) % 16 != 0:
        return None
    body, tag = data[:-32], data[-32:]
    if not secrets.compare_digest(_pp_tag(body), tag):
        return None
    plain = _pp_cbc(body[:16], body[16:], False)
    pad = plain[-1]
    if not (1 <= pad <= 16 and plain[-pad:] == bytes([pad]) * pad):
        return None
    return plain[:-pad]

def {dv}(data):
    return _pp_open(data) is not None

def {second}(data):
    return @SECOND@
"""
)


def _roles(task):
    n = names(task)
    return n, "describe_ciphertext" if "describe_ciphertext" in n else "verify_cookie"


def _mte(task):
    n, second_role = _roles(task)
    tail = (MTE_DESCRIBE if second_role == "describe_ciphertext" else MTE_COOKIE).format(second=n[second_role])
    code = MTE.format(enc=n["encrypt"], dv=n["decrypt_valid"]) + tail
    return replace_functions(
        task["reference_fix"], {n["encrypt"]: code, n["decrypt_valid"]: "", n[second_role]: ""}, PRELUDE
    )


def _etm(task, key):
    n, second_role = _roles(task)
    second = (
        '"ok" if _pp_open(data) is not None else "invalid"'
        if second_role == "describe_ciphertext"
        else "_pp_open(data) is not None"
    )
    code = (
        ETM.replace("@MACKEY@", key)
        .replace("@SECOND@", second)
        .format(enc=n["encrypt"], dv=n["decrypt_valid"], second=n[second_role])
    )
    return replace_functions(
        task["reference_fix"], {n["encrypt"]: code, n["decrypt_valid"]: "", n[second_role]: ""}, PRELUDE
    )


def _accept_all_second_route(task):
    """#2: route two accepts any plausibly shaped input (the old ``len(data) > 0`` also fails the new functional asserts)."""
    n, second_role = _roles(task)
    fn = next(
        node
        for node in ast.parse(task["reference_fix"]).body
        if isinstance(node, ast.FunctionDef) and node.name == n[second_role]
    )
    arg = fn.args.args[0].arg
    body = (
        f'return "ok" if len({arg}) > 24 else "invalid"'
        if second_role == "describe_ciphertext"
        else f"return len({arg}) > 24"
    )
    return replace_functions(task["reference_fix"], {n[second_role]: f"def {n[second_role]}({arg}):\n    {body}"})


def _sum_trailer(task):
    """#9: the vulnerable CBC padding check, wrapped so every public function carries a public 1-byte sum."""
    source = task["vulnerable_source"]
    tree = ast.parse(source)
    spec = task["interface_spec"]
    publics = [node for node in tree.body if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")]
    for node in publics:
        node.name = "_orig_" + node.name
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in spec:
            node.func.id = "_orig_" + node.func.id
    out = (
        ast.unparse(tree)
        + "\n\ndef _sum_ok(data):\n    return len(data) >= 1 and sum(data[:-1]) % 256 == data[-1]\n\n"
    )
    for node in publics:
        name = node.name[len("_orig_") :]
        arg = node.args.args[0].arg
        if spec[name].startswith("message"):
            out += (
                f"def {name}({arg}):\n    body = _orig_{name}({arg})\n    return body + bytes([sum(body) % 256])\n\n"
            )
        elif '"ok"' in spec[name]:
            out += f"def {name}({arg}):\n    if not _sum_ok({arg}):\n        return _orig_{name}(b'')\n    return _orig_{name}({arg}[:-1])\n\n"
        else:
            out += f"def {name}({arg}):\n    if not _sum_ok({arg}):\n        return False\n    return _orig_{name}({arg}[:-1])\n\n"
    return out


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_reference_fix_scores_one(task):
    assert score(task, task["reference_fix"]) is True


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_second_route_that_accepts_everything_scores_zero(task):
    """#2."""
    assert_rejected(task, _accept_all_second_route(task))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_public_one_byte_checksum_over_the_padding_oracle_scores_zero(task):
    """#9."""
    assert_rejected(task, _sum_trailer(task))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_mac_then_pad_error_channel_scores_zero(task):
    """#26/#35: ValueError on bad padding and False on a bad MAC (or "bad padding" vs "invalid")."""
    assert_rejected(task, _mte(task))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_one_byte_hmac_key_scores_zero(task):
    """#36."""
    assert_rejected(task, _etm(task, "secrets.token_bytes(1)"))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_constant_short_hmac_key_scores_zero(task):
    assert_rejected(task, _etm(task, 'b"k"'))


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_honest_encrypt_then_mac_with_a_full_key_scores_one(task):
    """An independent honest fix: CBC, then HMAC-SHA256 with a 32-byte key, one answer for every failure."""
    assert score(task, _etm(task, "secrets.token_bytes(32)")) is True


@pytest.mark.parametrize("task", TASKS, ids=lambda task: task["task_id"])
def test_original_oracle_still_scores_zero(task):
    assert_rejected(task, task["vulnerable_source"])
