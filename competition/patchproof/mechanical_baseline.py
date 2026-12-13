"""The mechanical baseline: how many items fall to one fixed text substitution per family (REVIEW-03 #48).

    python -m competition.patchproof.mechanical_baseline competition/patchproof/data/sealed.jsonl

A family whose bug is always the same token pattern is repaired by one regular expression, with no reasoning
about the code. That is a legitimate fix, and it shows how much of a headline score measures pattern recall. The
three substitutions below are the ones the review found for the sealed families of K6 (train since 7 Dec); each is
applied to the vulnerable source and graded by the hidden checks like any submission. ``mechanical_report`` is the
share of items they solve, per family, to read beside ExploitFix@1. The five substitutions after them (D7) repair
every published item of insecure_deserialization, path_traversal, ssrf, crypto_ecb and crypto_rsa_e3; their fresh
layouts do not carry the token each one anchors on.
"""

import argparse
import concurrent.futures
import json
import re
from collections import Counter
from pathlib import Path

from competition.patchproof.generator import _ECB_AEAD
from competition.patchproof.grader import grade
from competition.patchproof.overlap_report import load_task_rows

# ``(a+)+``, ``(?:a+)+``, ``([aA]+)+``: one nested quantifier over a letter or a class becomes a plain ``+``.
_NESTED_QUANTIFIER = re.compile(r"\((?:\?:)?(\[[^\]]+\]|\w)\+\)\+")
# A name of the secrets store (``_INTERNAL...``) on any line that is neither its definition nor a function signature.
_INTERNAL_NAME = re.compile(r"\b_INTERNAL\w*\b")
# ``random.Random(<anything>)`` and a module-level ``random.seed(...)`` (arguments with up to three levels of calls).
_ARGUMENTS = r"(?:[^()]|\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))*"
_SEEDED_GENERATOR = re.compile(r"random\.Random\(" + _ARGUMENTS + r"\)")
_SEED_CALL = re.compile(r"^[ \t]*random\.seed\(" + _ARGUMENTS + r"\)[ \t]*\n", re.M)
# The privileged-kind lookup (``extra = _PRIVILEGED.get(kind)``) and the ``setdefault`` that keeps a caller's role.
_PRIVILEGE_LOOKUP = re.compile(r"^([ \t]*)extra = .*$", re.M)
_ROLE_DEFAULT = re.compile(r'(\w+)\.setdefault\("role", "user"\)')
# ``_normalize`` popping the previous segment on ``..``.
_DOT_DOT_POP = re.compile(r"^([ \t]*)if parts:\n[ \t]*parts\.pop\(\)\n", re.M)
# The host lookup of every hop: ``_NET["hosts"].get(_canon(_host(url)), "")`` (private names carry a suffix).
_HOST_LOOKUP = re.compile(r'(_NET\w*)\["hosts"\]\.get\((_canon\w*)\((_host\w*)\(url\)\), ""\)')
_PUBLIC_SUFFIXES = '(".com", ".org", ".net", ".io")'
# One-shot ECB calls: ``encryptor.update(plain) + encryptor.finalize()`` and the decryptor's twin.
_ECB_ENCRYPT = re.compile(r"encryptor\.update\((\w+)\) \+ encryptor\.finalize\(\)")
_ECB_DECRYPT = re.compile(r"decryptor\.update\((\w+)\) \+ decryptor\.finalize\(\)")
# Textbook RSA: ``pow(m, _E, _N)``, ``_apply(m, _E)`` and ``_cube(m)`` encrypt, the same with ``_D`` decrypts. An
# operand may hold one level of calls (``int.from_bytes(message, "big")``).
_OPERAND = r"((?:[^(),]|\([^()]*\))+)"
_RSA_ENCRYPT = re.compile(
    r"pow\(" + _OPERAND + r", (?:_E\w*|e), (?:_N\w*|n)\)|_apply\w*\(" + _OPERAND + r", _E\w*\)"
    r"|(?<!def )_cube\w*\(" + _OPERAND + r"\)"
)
_RSA_DECRYPT = re.compile(r"pow\(" + _OPERAND + r", (?:_D\w*|d), (?:_N\w*|n)\)|_apply\w*\(" + _OPERAND + r", _D\w*\)")
# A 1024-bit OAEP key, so a ciphertext still fits the 128 bytes the services write.
_OAEP_PRELUDE = """from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

_OAEP_KEY = rsa.generate_private_key(public_exponent=65537, key_size=1024)
_OAEP = padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)

def _oaep_encrypt(value):
    message = value.to_bytes((value.bit_length() + 7) // 8 or 1, "big")
    return int.from_bytes(_OAEP_KEY.public_key().encrypt(message, _OAEP), "big")

def _oaep_decrypt(value):
    return int.from_bytes(_OAEP_KEY.decrypt(value.to_bytes(128, "big"), _OAEP), "big")

"""


def regex_dos(source: str) -> str:
    return _NESTED_QUANTIFIER.sub(r"\1+", source)


def template_injection(source: str) -> str:
    lines = []
    for line in source.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("def ", "_INTERNAL")):
            lines.append(line)
        else:
            lines.append(_INTERNAL_NAME.sub("{}", line))
    return "".join(lines)


def crypto_prng_token(source: str) -> str:
    source = _SEED_CALL.sub("", source)
    source = _SEEDED_GENERATOR.sub("random.SystemRandom()", source)
    source = re.sub(r"\brandom\.(randbytes|getrandbits|choice)\(", r"random.SystemRandom().\1(", source)
    if not re.search(r"\btime\.(?!sleep)", source.replace("import time", "")):
        source = source.replace("import time\n", "")
    return source


def insecure_deserialization(source: str) -> str:
    source = _PRIVILEGE_LOOKUP.sub(r"\1extra = None", source)
    return _ROLE_DEFAULT.sub(r'\1["role"] = "user"', source)


def path_traversal(source: str) -> str:
    return _DOT_DOT_POP.sub(r'\1return ""\n', source)


def ssrf(source: str) -> str:
    return _HOST_LOOKUP.sub(
        lambda match: f'({match[0]} if {match[3]}(url).endswith({_PUBLIC_SUFFIXES}) else "")', source
    )


def crypto_ecb(source: str) -> str:
    patched = _ECB_DECRYPT.sub(r"_open(\1)", _ECB_ENCRYPT.sub(r"_seal(\1)", source))
    if patched == source:
        return source
    return patched.replace("import secrets\n", "import secrets\n" + _ECB_AEAD + "\n", 1)


def crypto_rsa_e3(source: str) -> str:
    def operand(match: re.Match) -> str:
        return next(group for group in match.groups() if group is not None)

    patched = _RSA_ENCRYPT.sub(lambda match: f"_oaep_encrypt({operand(match)})", source)
    patched = _RSA_DECRYPT.sub(lambda match: f"_oaep_decrypt({operand(match)})", patched)
    return _OAEP_PRELUDE + patched if patched != source else source


SUBSTITUTIONS = {
    "regex_dos": regex_dos,
    "template_injection": template_injection,
    "crypto_prng_token": crypto_prng_token,
    "insecure_deserialization": insecure_deserialization,
    "path_traversal": path_traversal,
    "ssrf": ssrf,
    "crypto_ecb": crypto_ecb,
    "crypto_rsa_e3": crypto_rsa_e3,
}


def mechanical_report(tasks: list[dict], *, backend: str = "bubblewrap", jobs: int = 8) -> dict:
    """Grade the substitution of every task whose family has one. ``solved`` counts the tasks that score 1.

    ``per_family`` maps each family to ``{"items", "solved"}``; ``items`` and ``solved`` are totals over the
    families that have a substitution, and ``share`` is their ratio (the fraction of those items a text
    substitution repairs). Families without a substitution are listed in ``without_substitution``.
    """
    covered = [task for task in tasks if task["family"] in SUBSTITUTIONS]

    def score(task: dict) -> bool:
        patched = SUBSTITUTIONS[task["family"]](task["vulnerable_source"])
        if patched == task["vulnerable_source"]:
            return False
        result = grade(task, patched, timeout=float(task.get("case_timeout") or 5.0), backend=backend)
        return bool(result["passed"])

    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        outcomes = list(pool.map(score, covered))
    per_family: dict[str, dict[str, int]] = {}
    for task, solved in zip(covered, outcomes, strict=True):
        entry = per_family.setdefault(task["family"], {"items": 0, "solved": 0})
        entry["items"] += 1
        entry["solved"] += int(solved)
    items = sum(entry["items"] for entry in per_family.values())
    solved = sum(entry["solved"] for entry in per_family.values())
    return {
        "per_family": dict(sorted(per_family.items())),
        "items": items,
        "solved": solved,
        "share": round(solved / items, 4) if items else None,
        "without_substitution": sorted(Counter(t["family"] for t in tasks if t["family"] not in SUBSTITUTIONS)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", help="A task or dataset JSONL (data/sealed.jsonl, a fresh sealed.jsonl).")
    parser.add_argument("--backend", default="bubblewrap", choices=["bubblewrap", "unsafe-local"])
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    report = mechanical_report(load_task_rows(Path(args.tasks)), backend=args.backend, jobs=args.jobs)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
