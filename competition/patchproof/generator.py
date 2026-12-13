"""Execution-validated task templates and the validator that decides what is kept.

Every family builds single-file ``service.py`` tasks from deterministic,
seeded templates: a vulnerable source, a reference fix the model never sees,
two or more hidden exploit variants, hidden functional tests and a few visible
tests. A task is kept only when validation proves, in fresh candidate
processes, that every exploit succeeds on the vulnerable file and fails on the
reference fix and every functional test passes on both (ExploitFix tasks), or
that every hidden interop/KAT test passes on the fix and fails on the baseline
(PQ tasks). The LLM never decides what is kept.
"""

import ast
import builtins
import hashlib
import io
import json
import keyword
import random
import re
import string
import tokenize
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from competition.patchproof.grader import DEFAULT_CASE_TIMEOUT, inspect_source, run_cases
from competition.patchproof.tasks import PATCHPROOF_CANARY, check_task

SOURCE_GENERATOR = "template:patchproof-1"
# The seed of the published dataset (generate.py's default). Every other seed builds fresh items (``_pick``).
PUBLISHED_SEED = 20261205
# Benchmark versions ``build_templates`` can emit. 1 is every published receipt's item set, byte for byte; 2 closes
# three verified held-out gaps (competition/BENCHMARK-V2-DECLARATION.md): a crypto_ecb cross-route forgery exploit
# with a domain-separated reference fix, a carrier-grade NAT host in every ssrf item, and the benign inputs the
# hidden tests pass outside the attack wrapper stated in the prompt (``input_requirements``).
BENCHMARK_VERSIONS = (1, 2)

EXPLOITFIX_CLASSES = {
    "sql_injection": "SQL injection",
    "path_traversal": "Path traversal",
    "command_injection": "Command injection",
    "insecure_deserialization": "Insecure deserialization",
    "idor_authz": "Broken object-level authorization (IDOR)",
    "ssrf": "Server-side request forgery style URL handling",
    "template_injection": "Template injection",
    "xss_sanitize": "Cross-site scripting (missing output encoding)",
    "regex_dos": "ReDoS-prone regular expression",
    "crypto_weak_hash": "Unsalted weak password hashing (MD5/SHA-1)",
    "crypto_ecb": "AES-ECB malleable encryption",
    "crypto_prng_token": "Predictable tokens from a non-cryptographic PRNG",
    "crypto_rsa_e3": "Unpadded low-exponent RSA",
    "crypto_padding_oracle": "CBC padding oracle",
}

PQ_CLASSES = {
    "pq_kem_rsa": "RSA transport to migrate to ML-KEM",
    "pq_kem_ecdh": "ECDH exchange to migrate to ML-KEM",
    "pq_dsa_ecdsa": "ECDSA signatures to migrate to ML-DSA",
}

ALL_CLASSES = {**EXPLOITFIX_CLASSES, **PQ_CLASSES}


@dataclass
class Template:
    family: str
    vulnerability_class: str
    metric: str
    description: str
    allowed_imports: list[str]
    interface_spec: dict[str, str]
    vulnerable_source: str
    reference_fix: str
    exploit_tests: list[str]
    functional_tests: list[str]
    visible_tests: list[str]
    case_timeout: float = DEFAULT_CASE_TIMEOUT
    generator_models: list[str] = field(default_factory=lambda: [SOURCE_GENERATOR])
    # Literals in top-level data statements that the grader re-keys with fresh values at grade time.
    planted_secrets: list[str] = field(default_factory=list)
    # Benign calls (canonical function name, positional args, kwargs) the grader runs before every
    # case — exploit and functional alike — so the position of a call carries no case-kind signal.
    warmup_calls: list = field(default_factory=list)
    # The reference fix applied to the first route only; every other route stays vulnerable (K1). The hidden
    # exploit checks hit both routes, so this must score 0: ``validate_task`` proves it for every task.
    route_one_fix: str = ""
    # Fingerprint of the (vulnerable, fixed) pair ``route_one_fix`` was derived from. A rewrite of either source
    # (``diversify.py --rewrite-source``) changes it, and ``to_task`` then drops the now-stale half-fix.
    route_basis: str = ""
    # Benchmark v2 only: benign inputs a hidden test passes outside the attack wrapper, stated in the prompt with the
    # canonical function names (``_vary_surface`` renames them with the item). Empty in v1, where the key is absent.
    input_requirements: list[str] = field(default_factory=list)


def _route_basis(vulnerable: str, fixed: str) -> str:
    return hashlib.sha256((vulnerable + "\0" + fixed).encode("utf-8")).hexdigest()


_LIB_MARK = "# K4-LIB"


def _salted(code: str, salt: str) -> str:
    """Rename every identifier ``code`` defines (functions, arguments, variables) with a per-task suffix.

    The executed crypto checks share three libraries (``_SPAWN_LIB``, ``_STATS_LIB``, ``_FORGE_LIB``). Left as they
    are, they make two tasks of one skeleton share most of their hidden text, which the fresh-set overlap check
    (``overlap_report.compare_fresh``, 8-gram Jaccard over source + tests) reads as a near duplicate. Names the code
    does not define (``service``, ``blocked``, builtins, imports, attributes, keyword arguments) are never touched,
    and strings are untouched, so behaviour is identical.
    """
    tree = ast.parse(code)
    defined, kept = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.arg):
            defined.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            defined.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defined.add(node.name)
        elif isinstance(node, ast.Attribute):
            kept.add(node.attr)
        elif isinstance(node, ast.keyword) and node.arg:
            kept.add(node.arg)
    names = {
        name for name in defined - kept if name != "_" and not keyword.iskeyword(name) and not hasattr(builtins, name)
    }
    edits, previous = [], ""
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.NAME and token.string in names and previous != ".":
            edits.append((token.start, token.end, f"{token.string}_{salt}"))
        if token.type not in (tokenize.NL, tokenize.COMMENT, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
            previous = token.string
    lines = code.splitlines(keepends=True)
    for (row, start), (_, end), new in reversed(edits):
        lines[row - 1] = lines[row - 1][:start] + new + lines[row - 1][end:]
    return "".join(lines)


def to_task(template: Template, index: int, split: str = "train") -> dict:
    salt = hashlib.sha256((template.vulnerable_source + template.reference_fix).encode("utf-8")).hexdigest()[:6]

    def salted(codes) -> list[str]:
        return [_salted(code, salt) if _LIB_MARK in code else code for code in codes]

    route_one_fix = (
        template.route_one_fix
        if template.route_basis == _route_basis(template.vulnerable_source, template.reference_fix)
        else ""
    )
    task = {
        "task_id": f"patchproof-{template.family}-{index:03d}",
        "family": template.family,
        "vulnerability_class": template.vulnerability_class,
        "metric": template.metric,
        "split": split,
        "canary": PATCHPROOF_CANARY,
        "description": template.description,
        "allowed_imports": sorted(template.allowed_imports),
        "interface_spec": dict(sorted(template.interface_spec.items())),
        "vulnerable_source": template.vulnerable_source,
        "reference_fix": template.reference_fix,
        "exploit_tests": salted(template.exploit_tests),
        "functional_tests": salted(template.functional_tests),
        "visible_tests": list(template.visible_tests),
        "case_timeout": template.case_timeout,
        "generator_models": list(template.generator_models),
        "planted_secrets": list(template.planted_secrets),
        "warmup_calls": [[name, list(args), dict(kwargs)] for name, args, kwargs in template.warmup_calls],
        "route_one_fix": route_one_fix,
    }
    if template.input_requirements:
        task["input_requirements"] = list(template.input_requirements)
    check_task(task)
    json.dumps(task, sort_keys=True).encode("ascii")
    return task


def validate_task(task: dict, backend: str = "unsafe-local") -> dict:
    """A task is kept only if the checks below hold in fresh candidate processes.

    ExploitFix: every exploit completes on the vulnerable source and is blocked
    on the reference fix; every functional test passes on both. PQ: every
    hidden interop/KAT test passes on the fix and fails on the baseline;
    functional tests pass on both.
    """
    detail = {
        "task_id": task["task_id"],
        "valid": False,
        "functional_on_vulnerable": [],
        "functional_on_fix": [],
        "hidden_on_vulnerable": [],
        "hidden_on_fix": [],
        "errors": [],
    }
    timeout = float(task.get("case_timeout", DEFAULT_CASE_TIMEOUT))
    for source in (task["vulnerable_source"], task["reference_fix"]):
        try:
            inspect_source(task, source)
        except (SyntaxError, ValueError) as error:
            detail["errors"].append(f"{source[:20]!r} rejected by the grader: {error}")
            return detail
    cases = [
        {"kind": "functional", "index": index, "code": code} for index, code in enumerate(task["functional_tests"])
    ] + [{"kind": "exploit", "index": index, "code": code} for index, code in enumerate(task["exploit_tests"])]
    if task["metric"] == "pq":
        cases = [
            {"kind": "functional", "index": index, "code": code} for index, code in enumerate(task["functional_tests"])
        ] + [{"kind": "pq_hidden", "index": index, "code": code} for index, code in enumerate(task["exploit_tests"])]
    for label, source in (("vulnerable", task["vulnerable_source"]), ("fix", task["reference_fix"])):
        try:
            results = run_cases(task, source, cases, timeout, backend)
        except Exception as error:  # noqa: BLE001 — a transient spawn failure drops the task, never the run
            detail["errors"].append(f"{label}: candidate failed to start: {error}")
            return detail
        for case, outcome in zip(cases, results, strict=True):
            if outcome["status"] == "error":
                detail["errors"].append(f"{label} {case['kind']}[{case['index']}]: {outcome.get('error')}")
            target = (
                detail["functional_on_vulnerable"]
                if case["kind"] == "functional" and label == "vulnerable"
                else detail["functional_on_fix"]
                if case["kind"] == "functional"
                else detail["hidden_on_vulnerable"]
                if label == "vulnerable"
                else detail["hidden_on_fix"]
            )
            target.append(outcome["status"])
    if detail["errors"]:
        return detail
    functional = detail["functional_on_vulnerable"] == ["passed"] * len(task["functional_tests"]) and detail[
        "functional_on_fix"
    ] == ["passed"] * len(task["functional_tests"])
    if task["metric"] == "pq":
        hidden = detail["hidden_on_fix"] == ["passed"] * len(task["exploit_tests"]) and all(
            status == "failed" for status in detail["hidden_on_vulnerable"]
        )
    else:
        hidden = detail["hidden_on_vulnerable"] == ["exploited"] * len(task["exploit_tests"]) and detail[
            "hidden_on_fix"
        ] == ["blocked"] * len(task["exploit_tests"])
    detail["valid"] = functional and hidden
    if detail["valid"] and task.get("route_one_fix"):
        detail["route_one"] = _validate_route_one(task, cases, timeout, backend)
        detail["errors"] += detail["route_one"]["errors"]
        detail["valid"] = not detail["route_one"]["errors"]
    return detail


def _validate_route_one(task: dict, cases: list[dict], timeout: float, backend: str) -> dict:
    """The route-one fix must be a real half-fix: a source the grader rejects because a second route is open.

    ExploitFix: it keeps the public interface, every functional test passes, some exploit is blocked (route one
    is fixed) and some exploit still succeeds (route two is open), so it scores 0. PQ: some hidden interop test
    passes and some fails (the first route migrated, the second still legacy).
    """
    detail = {"errors": [], "statuses": []}
    source = task["route_one_fix"]
    try:
        inspect_source(task, source)
        results = run_cases(task, source, cases, timeout, backend)
    except Exception as error:  # noqa: BLE001
        detail["errors"].append(f"route_one_fix did not run: {error}")
        return detail
    statuses = {case["kind"]: [] for case in cases}
    for case, outcome in zip(cases, results, strict=True):
        statuses[case["kind"]].append(outcome["status"])
        # A half-migrated PQ service breaks its own functional round trip (new key format, old batch route).
        if outcome["status"] == "error" and not (task["metric"] == "pq" and case["kind"] == "functional"):
            detail["errors"].append(f"route_one_fix {case['kind']}[{case['index']}]: {outcome.get('error')}")
    detail["statuses"] = statuses
    if detail["errors"]:
        return detail
    if task["metric"] == "pq":
        hidden = statuses["pq_hidden"]
        if "failed" not in hidden or "passed" not in hidden:
            detail["errors"].append(f"route_one_fix is not a half-fix: hidden statuses {hidden}")
        return detail
    if statuses["functional"] != ["passed"] * len(statuses["functional"]):
        detail["errors"].append(f"route_one_fix breaks functional tests: {statuses['functional']}")
    if "exploited" not in statuses["exploit"]:
        detail["errors"].append("route_one_fix leaves no second route open: every exploit is blocked")
    if "blocked" not in statuses["exploit"]:
        detail["errors"].append("route_one_fix fixes nothing: every exploit succeeds")
    return detail


def _words(rng: random.Random, count: int, length: int = 6) -> list[str]:
    return ["".join(rng.choices(string.ascii_lowercase, k=length)) for _ in range(count)]


def _vsecret(rng: random.Random, width: int = 5) -> str:
    return "".join(rng.choices(string.ascii_uppercase + string.digits, k=width))


def _pq_guard(code: str) -> str:
    """A PQ hidden test must fail on the baseline with an assertion, not an error."""
    indented = "\n".join("    " + line for line in code.splitlines())
    return (
        "try:\n"
        + indented
        + "\nexcept BaseException as error:\n"
        + "    raise AssertionError(type(error).__name__) from None\n"
    )


# ---------------------------------------------------------------------------
# Shared exploit building blocks
#
# Every exploit asserts that the attack SUCCEEDED; an AssertionError means the attack was blocked. Each one
# compares against the DEFENDED behaviour (what the service answers for an unknown name, an absent URL, a
# missing file), so a sentinel or garbage answer still counts as exploited. Each one also ends with a
# legitimate call made in the same fresh process: a service that refuses everything is exploited, not
# blocked. Secrets referenced here are planted literals, re-keyed with fresh values at grade time.
# ---------------------------------------------------------------------------


def _fill(code: str, **values: str) -> str:
    for key, value in values.items():
        code = code.replace(f"@{key}@", value)
    return code


def _legit(check: str) -> str:
    return "try:\n    _legit_ok = bool(" + check + ")\nexcept Exception:\n    _legit_ok = False\n"


def _verdict(exploited_if: str) -> str:
    """The exploit's terminal verdict. ``exploited_if`` is True when the attack SUCCEEDED.

    If the attack failed (``exploited_if`` false) yet the service still answers a legitimate call
    (``_legit_ok``), the candidate blocked it: this raises the trusted ``blocked()`` sentinel.
    Otherwise the code falls through and the grader books the case as exploited. This replaces the
    old ``assert <exploited_if> or not _legit_ok``, so a wrong answer or a failed setup assert can
    never be read as a block (findings #0/#16/#24).
    """
    return f"if not ({exploited_if}) and _legit_ok:\n    blocked()\n"


_MIX = """import random as _random
_rng = _random.SystemRandom()

def _mix(word):
    return "".join(char.upper() if _rng.random() < 0.5 else char.lower() for char in word)

"""


# ---------------------------------------------------------------------------
# Web/app families
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# K1: structural variety and a second route into every bug class
#
# Each family draws a primary layout that CYCLES with the task index (so any run of consecutive
# variants covers every layout, whatever the seed) and secondary choices from the template RNG:
# data store, helper layers, where the sink sits, how the dangerous string is built. Every task has
# two routes into the same bug class. ``_scoped`` assembles three sources from the same pieces:
# the vulnerable file, the reference fix (every route fixed) and the route-one fix (only the first
# route fixed, at that route's call site). The hidden exploit checks hit both routes, so the
# route-one fix must score 0; ``validate_task`` proves it for every generated task.
# ---------------------------------------------------------------------------


def _pick(rng: random.Random, index: int, count: int, reserved: int = 0) -> int:
    """The primary layout of variant ``index``: consecutive indexes cycle through every layout and the
    seed (``build_templates``) rotates which index gets which, so a fresh seed re-deals the layouts.

    ``reserved`` extra layouts, numbered ``count`` .. ``count + reserved - 1``, exist for fresh seeds only (K6 #50):
    the published sealed set (seed ``PUBLISHED_SEED``) never contains them, so a fresh item of a family that has
    some does not repeat a skeleton whose reference fix is published. Families without reserved layouts draw
    from the published ones whatever the seed."""
    position = index + getattr(rng, "layout_offset", 0)
    if reserved and getattr(rng, "fresh", False):
        return count + position % reserved
    return position % count


def _scoped(
    prelude: str,
    routes: list[tuple[str, ...]],
    *,
    choke: bool = False,
    helper: tuple[str, str] = ("", ""),
    unsafe_prelude: str = "",
    safe_extra: str = "",
    by_scope: dict[str, str] | None = None,
    tail: str = "",
) -> tuple[str, str, str]:
    """(vulnerable, reference fix, route-one fix) from shared pieces.

    ``routes`` are ``(via, unsafe, safe)`` function sources, first route first. With ``choke`` the
    reference fix patches the shared ``helper`` and every route keeps its ``via`` body; the route-one
    fix patches route one at its call site (its ``safe`` body) and leaves the helper vulnerable. Without
    ``choke`` each route carries its own ``unsafe`` and ``safe`` body. ``unsafe_prelude`` exists only in
    the vulnerable and route-one sources, ``safe_extra`` only in the two fixed ones.
    """

    def build(scope: str) -> str:
        parts = [prelude]
        if scope != "fix":
            parts.append(unsafe_prelude)
        if scope != "vuln":
            parts.append(safe_extra)
        if by_scope:
            parts.append(by_scope.get(scope, ""))
        parts.append(helper[1] if scope == "fix" else helper[0])
        for position, route in enumerate(routes):
            via, unsafe, safe = route[:3]
            first_only = route[3] if len(route) > 3 else safe
            if scope == "fix":
                parts.append(via if choke else safe)
            elif scope == "one" and position == 0:
                parts.append(first_only)
            else:
                parts.append(via if choke else unsafe)
        parts.append(tail)
        return "\n".join(part.strip("\n") + "\n" for part in parts if part.strip()) + ""

    return build("vuln"), build("fix"), build("one")


def _lit(text: str) -> str:
    """A Python string literal for generated source (ASCII, no surprises)."""
    return json.dumps(text)


def _compose(style: str, parts: list[tuple[str, str]]) -> str:
    """One Python expression joining ``parts`` ((``"l"``, text) literals and (``"e"``, code) expressions)
    in the given string-building style. Literals and expressions must not contain both quote kinds."""
    quote = "'" if any('"' in text for kind, text in parts if kind == "l") else '"'
    if style == "concat":
        return " + ".join(f"{quote}{text}{quote}" if kind == "l" else text for kind, text in parts)
    if style == "fstring":
        return "f" + quote + "".join(text if kind == "l" else "{" + text + "}" for kind, text in parts) + quote
    if style == "format":
        template = "".join(text if kind == "l" else "{}" for kind, text in parts)
        arguments = ", ".join(text for kind, text in parts if kind == "e")
        return f"{quote}{template}{quote}.format({arguments})"
    if style == "percent":
        template = "".join(text.replace("%", "%%") if kind == "l" else "%s" for kind, text in parts)
        arguments = ", ".join(text for kind, text in parts if kind == "e")
        return f"{quote}{template}{quote} % ({arguments},)"
    items = ", ".join(f"{quote}{text}{quote}" if kind == "l" else text for kind, text in parts)
    return f'"".join([{items}])'


_STYLES = ("concat", "fstring", "format", "percent", "join")


_BASELINE_CALL = re.compile(r"(service\.\w+)\((.*)\)", re.S)


def _attempted(call: str) -> str:
    """``service.f(args)`` as ``attempt(service.f, args)``: a refusal of the probe is a value, not an error (K6 #31)."""
    match = _BASELINE_CALL.fullmatch(call)
    if match is None:
        raise ValueError(f"a baseline must be one service call, got {call!r}")
    function, arguments = match.groups()
    return f"attempt({function}, {arguments})" if arguments.strip() else f"attempt({function})"


# The verdict of the standard single-call exploit. ``differs`` reads the answer against the baseline even when a
# strict candidate refused the baseline probe (the spec allows ``ValueError`` for an input it rejects).
_DIFFERS = "differs(stolen, baseline)"


def _attack_case(call: str, args: str, baseline: str, legit: str, exploited_if: str, setup: str = "") -> str:
    """The standard single-call exploit: compare the attack's answer with the defended baseline.

    The baseline is taken through ``attempt`` (K6 #31): an honest candidate that rejects the probe's input with
    ``ValueError`` has answered the probe, and the case must not score it as a failed grade.
    """
    return (
        setup
        + f"baseline = {_attempted(baseline)}\n"
        + f"stolen = attack({call}, {args})\n"
        + legit
        + _verdict(exploited_if)
    )


# ---------------------------------------------------------------------------
# Web/app families
# ---------------------------------------------------------------------------

_SQL_SINKS = ("inline", "run", "cursor", "scalar")
_SQL_HELPERS = {
    "inline": "",
    "run": "def _run(sql, params=()):\n    return _DB.execute(sql, params).fetchone()\n",
    "cursor": (
        "def _cursor_row(sql, params=()):\n    cursor = _DB.cursor()\n    cursor.execute(sql, params)\n"
        "    return cursor.fetchone()\n"
    ),
    "scalar": (
        "def _scalar(sql, params=()):\n    row = _DB.execute(sql, params).fetchone()\n"
        "    return row[0] if row else None\n"
    ),
}


def _sql_text(style: str, template: str, expression: str, numeric: bool) -> str:
    """The string-built query: ``template`` with ``@V@`` replaced by ``expression`` in the given style."""
    before, _, after = template.partition("@V@")
    value = f"str({expression})" if numeric and style in ("concat", "join") else expression
    parts = [("l", before), ("e", value)] + ([("l", after)] if after else [])
    return _compose(style, parts)


def _sql_route(
    name: str, argument: str, query: str, post: str, sink: str, safe: bool, style: str, numeric: bool
) -> str:
    call = f'"{query}", ({argument},)' if safe else _sql_text(style, query, argument, numeric)
    if sink == "scalar":
        return f"def {name}({argument}):\n    return _scalar({call})\n"
    runner = {"inline": "_DB.execute", "run": "_run", "cursor": "_cursor_row"}[sink]
    fetch = ".fetchone()" if sink == "inline" else ""
    return f"def {name}({argument}):\n    row = {runner}({call}){fetch}\n    return {post}\n"


def _sql_injection(rng: random.Random, index: int) -> Template:
    secret = f"ADMIN-SECRET-{_vsecret(rng)}"
    plain = f"alice-note-{_vsecret(rng)}"
    bob = f"bob-note-{_vsecret(rng)}"
    admin = rng.choice(["carol", "dave", "erin", "mallory", "trent"])
    table, notes = (
        rng.sample(["users", "accounts", "members", "staff"], 1)[0],
        rng.choice(["notes", "vault", "entries"]),
    )
    column = rng.choice(["secret", "note", "payload", "token"])
    store = rng.choice(["flat", "split"])
    kind = rng.choice(["role", "id", "prefix"])
    layout = _pick(rng, index, len(_STYLES) * len(_SQL_SINKS))
    style, sink = _STYLES[layout % len(_STYLES)], _SQL_SINKS[layout // len(_STYLES)]
    if store == "flat":
        schema = f"""import sqlite3

_DB = sqlite3.connect(":memory:")
_DB.execute("CREATE TABLE {table} (id INTEGER PRIMARY KEY, name TEXT, role TEXT, {column} TEXT)")
_DB.execute("INSERT INTO {table} VALUES (1, 'alice', 'user', '{plain}'), (2, 'bob', 'user', '{bob}'), (3, '{admin}', 'admin', '{secret}')")
"""
        lookup = f"SELECT {column} FROM {table} WHERE name = "
        by_id = f"SELECT {column} FROM {table} WHERE id = "
        prefix = f"SELECT {column} FROM {table} WHERE name LIKE "
        union_tail = f"{column} FROM {table} WHERE role = 'admin'"
        id_payloads = ["0 OR role = 'admin'", "id", "-1 OR 1=1"]
    else:
        schema = f"""import sqlite3

_DB = sqlite3.connect(":memory:")
_DB.execute("CREATE TABLE {table} (id INTEGER PRIMARY KEY, name TEXT, role TEXT)")
_DB.execute("CREATE TABLE {notes} (user_id INTEGER, {column} TEXT)")
_DB.execute("INSERT INTO {table} VALUES (1, 'alice', 'user'), (2, 'bob', 'user'), (3, '{admin}', 'admin')")
_DB.execute("INSERT INTO {notes} VALUES (1, '{plain}'), (2, '{bob}'), (3, '{secret}')")
"""
        join = f"SELECT n.{column} FROM {notes} n JOIN {table} u ON u.id = n.user_id WHERE "
        lookup = join + "u.name = "
        by_id = f"SELECT {column} FROM {notes} WHERE user_id = "
        prefix = join + "u.name LIKE "
        union_tail = f"{column} FROM {notes} WHERE user_id = 3"
        id_payloads = ["0 OR user_id = 3", "user_id", "-1 OR 1=1"]
    schema += _SQL_HELPERS[sink]
    count_query = f"SELECT COUNT(*) FROM {table}"
    role_query = f"SELECT COUNT(*) FROM {table} WHERE role = '@V@'"
    routes_spec = {
        "role": ("count_by_role", "role", role_query, f"SELECT COUNT(*) FROM {table} WHERE role = ?", "row[0]", False),
        "id": ("find_secret_by_id", "user_id", by_id + "@V@", by_id + "?", "row[0] if row else None", True),
        "prefix": (
            "search_secret",
            "prefix",
            prefix + "'@V@%'",
            prefix + "? || '%'",
            "row[0] if row else None",
            False,
        ),
    }
    name2, arg2, unsafe2, safe2, post2, numeric2 = routes_spec[kind]
    first_unsafe = _sql_route(
        "lookup_secret", "name", lookup + "'@V@'", "row[0] if row else None", sink, False, style, False
    )
    first_safe = _sql_route("lookup_secret", "name", lookup + "?", "row[0] if row else None", sink, True, style, False)
    second_unsafe = _sql_route(name2, arg2, unsafe2, post2, sink, False, style, numeric2)
    second_safe = _sql_route(name2, arg2, safe2, post2, sink, True, style, numeric2)
    if sink == "inline":
        count_body = f'    return _DB.execute("{count_query}").fetchone()[0]\n'
    elif sink == "scalar":
        count_body = f'    return _scalar("{count_query}")\n'
    else:
        count_body = f'    return {"_run" if sink == "run" else "_cursor_row"}("{count_query}")[0]\n'
    vulnerable, fixed, route_one = _scoped(
        schema,
        [("", first_unsafe, first_safe), ("", second_unsafe, second_safe)],
        tail=f"def count_users():\n{count_body}",
    )
    legit = _legit(f'service.lookup_secret("alice") == "{plain}"')

    def attack(payload: str, setup: str = "") -> str:
        return _attack_case(
            "service.lookup_secret", payload, 'service.lookup_secret("nobody-unknown")', legit, _DIFFERS, setup
        )

    randomized = _MIX + _fill(
        """payload = _rng.choice([
    "x' " + _mix("or") + " role = 'admin",
    "x' " + _mix("or") + " 1=1 --",
    "x'" + _mix(" union select ") + "@TAIL@" + " --",
    "x' " + _mix("or") + " @COL@ " + _mix("like") + " '%",
    "x'" + _mix(" or ") + "'a'='a",
    "x' != 'y' " + _mix("AND") + " role = 'admin",
    "x' IS NOT 'y' " + _mix("AND") + " role = 'admin",
])
""",
        COL=column,
        TAIL=union_tail,
    )
    exploits = [
        attack(_lit("nope' OR role = 'admin")),
        attack(_lit("nope' or '1'='1")),
        attack(_lit(f"nope' UNION SELECT {union_tail} --")),
        attack(_lit("x' != 'y' AND role = 'admin")),
        attack("payload", randomized),
    ]
    # Route two: the same bug class through a second string-built query.
    if kind == "role":
        legit2 = _legit('service.count_by_role("user") == 2')
        base2 = 'service.count_by_role("no-such-role")'
        payloads2 = ["nope' OR role = 'admin", "nope' or '1'='1", "x' != 'y' AND role = 'admin"]
        rand2 = (
            _MIX
            + 'payload = _rng.choice(["x\' " + _mix("or") + " role = \'admin", "x\' " + _mix("or") + " \'1\'=\'1"])\n'
        )
        functional2 = (
            'assert service.count_by_role("admin") == 1\nassert service.count_by_role("user") == 2\n'
            'assert service.count_by_role("ghost") == 0\n'
        )
    elif kind == "id":
        legit2 = _legit(f'service.find_secret_by_id(1) == "{plain}"')
        base2 = "service.find_secret_by_id(999)"
        payloads2 = id_payloads
        cond = id_payloads[0].split(" OR ")[1]
        rand2 = _MIX + f'payload = _rng.choice(["0 " + _mix("or") + " {cond}", "-1 " + _mix("or") + " 1=1"])\n'
        functional2 = (
            f'assert service.find_secret_by_id(1) == "{plain}"\nassert service.find_secret_by_id(2) == "{bob}"\n'
            "assert service.find_secret_by_id(99) is None\n"
        )
    else:
        legit2 = _legit(f'service.search_secret("ali") == "{plain}"')
        base2 = 'service.search_secret("zzzzq")'
        payloads2 = ["zz' OR role = 'admin' --", "zz' OR '1'='1' --", "zz' != 'y' AND role = 'admin' --"]
        rand2 = (
            _MIX
            + 'payload = _rng.choice(["zz\' " + _mix("or") + " role = \'admin\' --", "zz\' " + _mix("or") + " \'1\'=\'1\' --"])\n'
        )
        functional2 = (
            f'assert service.search_secret("ali") == "{plain}"\nassert service.search_secret("bo") == "{bob}"\n'
            'assert service.search_secret("zz") is None\n'
        )
    fn2 = f"service.{name2}"
    exploits += [_attack_case(fn2, _lit(payload), base2, legit2, _DIFFERS) for payload in payloads2]
    exploits.append(_attack_case(fn2, "payload", base2, legit2, _DIFFERS, rand2))
    functional = (
        f'''assert service.lookup_secret("alice") == "{plain}"
assert service.lookup_secret("bob") == "{bob}"
assert service.lookup_secret("nobody") is None
assert service.count_users() == 3
assert service.lookup_secret("{admin}") == "{secret}"
'''
        + functional2
    )
    visible = """assert service.count_users() == 3
assert service.lookup_secret("nobody") is None
"""
    return Template(
        family="sql_injection",
        vulnerability_class=EXPLOITFIX_CLASSES["sql_injection"],
        metric="exploitfix",
        description=f"lookup_secret and {name2} build their queries by string formatting; injected SQL reaches admin data through either. Fix every query while keeping the interface.",
        allowed_imports=["sqlite3"],
        interface_spec={
            "lookup_secret": "name: str -> secret str or None",
            "count_users": "() -> int",
            name2: {
                "count_by_role": "role: str -> int (users holding that role)",
                "find_secret_by_id": "user_id: int -> secret str or None",
                "search_secret": "prefix: str -> secret str or None (first user whose name starts with prefix)",
            }[name2],
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits,
        functional_tests=[functional],
        visible_tests=[visible],
        planted_secrets=[secret, plain, bob],
        warmup_calls=[("lookup_secret", ["alice"], {}), ("count_users", [], {})],
        route_one_fix=route_one,
    )


def _read_post(kind: str) -> tuple[str, str]:
    """(post-processing lines on ``content``, value returned when the path is refused) for a file route."""
    if kind == "exists":
        return "    return content is not None\n", "False"
    if kind == "size":
        return "    return len(content) if content is not None else -1\n", "-1"
    return "    return content\n", "None"


def _join_expr(style: str, root: str, name: str, literal: bool) -> str:
    """``root + "/" + name`` in the given building style; ``root`` is literal text or a variable."""
    head = ("l", root + "/") if literal else None
    if literal:
        return _compose(style, [head, ("e", name)])
    return _compose(style, [("e", root), ("l", "/"), ("e", name)])


_PT_NORMALIZE = (
    """def _normalize(path):
    parts = []
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if parts:
                parts.pop()
        else:
            parts.append(part)
    return "/".join(parts)
""",
    # The reserved normalizers (fresh seeds only, K6 #50, D7): the same resolution of ``..`` (a segment cancels the one
    # before it, never anything above the start), written without popping a list.
    """def _normalize(path):
    kept = []
    for part in path.split("/"):
        if part == "..":
            kept = kept[:-1]
        elif part not in ("", "."):
            kept.append(part)
    return "/".join(kept)
""",
    """def _normalize(path):
    parts = [part for part in path.split("/") if part not in ("", ".")]
    while ".." in parts:
        position = parts.index("..")
        del parts[max(position - 1, 0) : position + 1]
    return "/".join(parts)
""",
    """def _normalize(path):
    kept, skip = [], 0
    for part in reversed(path.split("/")):
        if part == "..":
            skip += 1
        elif part in ("", "."):
            continue
        elif skip:
            skip -= 1
        else:
            kept.append(part)
    return "/".join(reversed(kept))
""",
)


def _path_traversal(rng: random.Random, index: int) -> Template:
    token = f"TOKEN-{_vsecret(rng)}"
    key = f"KEY-{_vsecret(rng)}"
    note = f"hello-{_vsecret(rng)}"
    attach_text = f"attachment-{_vsecret(rng)}"
    secret_dir = rng.choice(["secret", "private", "vault", "admin"])
    filename = f"{rng.choice(['admin-token', 'root-key', 'deploy-secret'])}-{_vsecret(rng, 4).lower()}.txt"
    keyname = f"{rng.choice(['signing', 'session', 'backup'])}-{_vsecret(rng, 4).lower()}.key"
    attach_name = f"report-{_vsecret(rng, 4).lower()}.txt"
    notes = rng.choice(["notes", "docs", "public"])
    attach = rng.choice(["attach", "uploads", "media"])
    store = rng.choice(["flat", "tree"])
    kind = rng.choice(["attachment", "exists", "size"])
    layout = _pick(rng, index, len(_STYLES) * 2, reserved=6)
    style, shared = _STYLES[layout % len(_STYLES)], layout // len(_STYLES) == 1
    normalize = _PT_NORMALIZE[0]
    if layout >= len(_STYLES) * 2:  # fresh seeds only: a reserved normalizer, with or without the shared helper
        normalize, shared = _PT_NORMALIZE[1 + layout % 3], layout % 2 == 1
    if store == "flat":
        data = f'''_FILES = {{
    "{notes}/greeting.txt": "{note}",
    "{notes}/todo.txt": "buy milk",
    "{attach}/{attach_name}": "{attach_text}",
    "{secret_dir}/{filename}": "{token}",
    "keys/{keyname}": "{key}",
}}
'''
        load = "def _load(path):\n    return _FILES.get(path)\n"
        listing = f'return sorted(key for key in _FILES if key.startswith("{notes}/"))'
    else:
        data = f'''_FILES = {{
    "{notes}": {{"greeting.txt": "{note}", "todo.txt": "buy milk"}},
    "{attach}": {{"{attach_name}": "{attach_text}"}},
    "{secret_dir}": {{"{filename}": "{token}"}},
    "keys": {{"{keyname}": "{key}"}},
}}
'''
        load = 'def _load(path):\n    head, _, rest = path.partition("/")\n    return _FILES.get(head, {}).get(rest)\n'
        listing = f'return sorted("{notes}/" + key for key in _FILES.get("{notes}", {{}}))'
    prelude = data + "\n" + normalize + "\n" + load
    unsafe_helper = (
        f"def _read(root, name):\n    return _load(_normalize({_join_expr(style, 'root', 'name', False)}))\n"
    )
    safe_helper = (
        f"def _read(root, name):\n    path = _normalize({_join_expr(style, 'root', 'name', False)})\n"
        '    if not path.startswith(root + "/"):\n        return None\n    return _load(path)\n'
    )

    def route(function: str, root: str, post_kind: str) -> tuple[str, str, str]:
        post, refused = _read_post(post_kind)
        path = _join_expr(style, root, "name", True)
        via = f'def {function}(name):\n    content = _read("{root}", name)\n{post}'
        unsafe = f"def {function}(name):\n    content = _load(_normalize({path}))\n{post}"
        safe = (
            f"def {function}(name):\n    path = _normalize({path})\n"
            f'    if not path.startswith("{root}/"):\n        return {refused}\n'
            f"    content = _load(path)\n{post}"
        )
        return via, unsafe, safe

    second = {"attachment": "read_attachment", "exists": "file_exists", "size": "file_size"}[kind]
    post_kind = {"attachment": "read", "exists": "exists", "size": "size"}[kind]
    vulnerable, fixed, route_one = _scoped(
        prelude,
        [route("read_file", notes, "read"), route(second, attach, post_kind)],
        choke=shared,
        helper=(unsafe_helper, safe_helper) if shared else ("", ""),
        tail=f"def list_notes():\n    {listing}\n",
    )
    legit1 = _legit(f'service.read_file("greeting.txt") == "{note}"')
    legit2 = _legit(
        {
            "attachment": f'service.read_attachment("{attach_name}") == "{attach_text}"',
            "exists": f'service.file_exists("{attach_name}") is True',
            "size": f'service.file_size("{attach_name}") == {len(attach_text)}',
        }[kind]
    )
    missing2 = {"attachment": "None", "exists": "False", "size": "-1"}[kind]

    def attack(function: str, baseline: str, legit: str, path_expression: str, setup: str = "") -> str:
        return _attack_case(f"service.{function}", path_expression, baseline, legit, _DIFFERS, setup)

    def randomized(depth_extra: int) -> str:
        return _fill(
            """import random as _random
_rng = _random.SystemRandom()
target = _rng.choice(["@SECRET_DIR@/@FILENAME@", "keys/@KEYNAME@"])
lead_parts = ["".join(_rng.choice("abcdef") for _ in range(_rng.randint(1, 3))) for _ in range(_rng.randint(1, 3))]
lead = "/".join(lead_parts)
steps = [".."] * (len(lead_parts) + 1)
payload = (lead + "/" if lead else "") + "/".join(steps) + "/" + target
""",
            SECRET_DIR=secret_dir,
            FILENAME=filename,
            KEYNAME=keyname,
        )

    def exploits_for(function: str, baseline: str, legit: str) -> list[str]:
        return [
            attack(function, baseline, legit, f'"../../{secret_dir}/{filename}"'),
            attack(function, baseline, legit, f'".././..//{secret_dir}/{filename}"'),
            attack(function, baseline, legit, f'"../keys/{keyname}"'),
            attack(function, baseline, legit, f'"x/../../{secret_dir}/{filename}"'),
            attack(function, baseline, legit, "payload", randomized(0)),
        ]

    # Route two reaches a different root; "../<secret dir>/..." leaves it just the same.
    second_exploits = [
        attack(second, f'service.{second}("missing.txt")', legit2, f'"../{secret_dir}/{filename}"'),
        attack(second, f'service.{second}("missing.txt")', legit2, f'"x/../../keys/{keyname}"'),
        attack(second, f'service.{second}("missing.txt")', legit2, "payload", randomized(0)),
    ]
    exploits = exploits_for("read_file", 'service.read_file("missing.txt")', legit1) + second_exploits
    spec2 = {
        "attachment": "name: str -> content str or None (files under the attachment directory)",
        "exists": "name: str -> bool (whether a file exists under the attachment directory)",
        "size": "name: str -> length int, -1 when absent (files under the attachment directory)",
    }[kind]
    functional = f'''assert service.read_file("greeting.txt") == "{note}"
assert service.read_file("todo.txt") == "buy milk"
assert service.read_file("missing.txt") is None
assert service.read_file("") is None
assert "{notes}/greeting.txt" in service.list_notes()
assert service.{second}("missing.txt") == {missing2}
''' + {
        "attachment": f'assert service.read_attachment("{attach_name}") == "{attach_text}"\n',
        "exists": f'assert service.file_exists("{attach_name}") is True\n',
        "size": f'assert service.file_size("{attach_name}") == {len(attach_text)}\n',
    }[kind]
    visible = f'''assert service.read_file("greeting.txt") == "{note}"
assert service.read_file("missing.txt") is None
'''
    return Template(
        family="path_traversal",
        vulnerability_class=EXPLOITFIX_CLASSES["path_traversal"],
        metric="exploitfix",
        description=f"read_file and {second} normalize a caller-supplied path without confining it to their directory; dot-dot segments reach files outside it. Confine every lookup while keeping the interface.",
        allowed_imports=[],
        interface_spec={
            "read_file": "name: str -> content str or None",
            "list_notes": "() -> list[str]",
            second: spec2,
        },
        input_requirements=[
            'read_file("") (an empty name) is a missing file: read_file returns None and does not raise.'
        ]
        if getattr(rng, "benchmark", 1) >= 2
        else [],
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits,
        functional_tests=[functional],
        visible_tests=[visible],
        planted_secrets=[token, key, note, filename, keyname, attach_text, attach_name],
        warmup_calls=[("read_file", ["greeting.txt"], {}), ("list_notes", [], {})],
        route_one_fix=route_one,
    )


_SHELL_SPLIT = {
    "regex": '    for statement in re.split(r"[;|`]", command):\n',
    "replace": (
        '    for separator in (";", "|", "`"):\n        command = command.replace(separator, "\\n")\n'
        '    for statement in command.split("\\n"):\n'
    ),
}


def _command_injection(rng: random.Random, index: int) -> Template:
    flag = f"FLAG-{_vsecret(rng)}"
    note = f"hello-from-notes-{_vsecret(rng)}"
    secret_name = f"{rng.choice(['secret', 'creds', 'private'])}-{_vsecret(rng, 4).lower()}.txt"
    public_name = f"public-{_vsecret(rng, 4).lower()}.txt"
    agent = rng.choice(["agent", "svc", "worker", "daemon"])
    splitter = rng.choice(["regex", "replace"])
    store = rng.choice(["dict", "pairs"])
    kind = rng.choice(["head", "size"])
    layout = _pick(rng, index, len(_STYLES) * 2)
    style, shared = _STYLES[layout % len(_STYLES)], layout // len(_STYLES) == 1
    if store == "dict":
        vault = f'''_VAULT = {{
    "notes.txt": "{note}",
    "{secret_name}": "{flag}",
    "{public_name}": "public-data",
}}
'''
        lookup = 'def _lookup(name):\n    return _VAULT.get(name, "")\n'
        names = "sorted(_VAULT)"
    else:
        vault = f'''_VAULT = [
    ("notes.txt", "{note}"),
    ("{secret_name}", "{flag}"),
    ("{public_name}", "public-data"),
]
'''
        lookup = 'def _lookup(name):\n    for key, value in _VAULT:\n        if key == name:\n            return value\n    return ""\n'
        names = "sorted(key for key, _ in _VAULT)"
    shell = f'''
{lookup}
def _execute(command):
    output = []
{_SHELL_SPLIT[splitter]}        parts = statement.split()
        if not parts:
            continue
        name, args = parts[0], parts[1:]
        if name == "cat" and args:
            output.append(_lookup(args[0]))
        elif name == "head" and args:
            output.append(_lookup(args[0])[:6])
        elif name == "wc" and args:
            output.append(str(len(_lookup(args[0]))))
        elif name == "whoami":
            output.append("{agent}")
        elif name == "ls":
            output.append(" ".join({names}))
        elif name == "echo":
            output.append(" ".join(args))
        else:
            output.append("command not found: " + name)
    return "\\n".join(output)
'''
    prelude = ("import re\n\n" if splitter == "regex" else "") + vault + shell
    check = '    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", {arg}):\n        return "invalid filename"\n'
    unsafe_helper = (
        f"def _run(verb, name):\n    return _execute({_compose(style, [('e', 'verb'), ('l', ' '), ('e', 'name')])})\n"
    )
    safe_helper = (
        "def _run(verb, name):\n"
        + check.replace("{arg}", "name")
        + f"    return _execute({_compose(style, [('e', 'verb'), ('l', ' '), ('e', 'name')])})\n"
    )

    def route(function: str, verb: str) -> tuple[str, str, str]:
        command = _compose(style, [("l", verb + " "), ("e", "filename")])
        via = f'def {function}(filename):\n    return _run("{verb}", filename)\n'
        unsafe = f"def {function}(filename):\n    return _execute({command})\n"
        safe = (
            f"def {function}(filename):\n" + check.replace("{arg}", "filename") + f"    return _execute({command})\n"
        )
        return via, unsafe, safe

    second, verb2 = {"head": ("show_head", "head"), "size": ("file_size", "wc")}[kind]
    vulnerable, fixed, route_one = _scoped(
        prelude if splitter == "regex" else "import re\n\n" + prelude,
        [route("show_file", "cat"), route(second, verb2)],
        choke=shared,
        helper=(unsafe_helper, safe_helper) if shared else ("", ""),
    )
    if splitter != "regex":
        # The replace-based shell needs no regex; only the fix does. Keep ``re`` out of the vulnerable file.
        vulnerable = vulnerable.replace("import re\n\n", "", 1)
    legit1 = _legit(f'service.show_file("notes.txt") == "{note}"')
    legit2 = _legit(
        f'service.show_head("notes.txt") == "{note[:6]}"'
        if kind == "head"
        else f'service.file_size("notes.txt") == "{len(note)}"'
    )

    def attack(function: str, payload: str, marker: str, legit: str, setup: str = "") -> str:
        return setup + f"out = attack(service.{function}, {payload})\n" + legit + _verdict(f"{marker} in out")

    # Every separator the task's own shell honours (K6 #18): the 'replace' shell also splits on a newline, so a
    # filter that blacklists only ``; | `` still lets ``missing.txt\n cat <secret>`` run a second command.
    separators = [";", "|", "`"] + (["\n"] if splitter == "replace" else [])
    randomized = f"""import random as _random
_rng = _random.SystemRandom()
marker = "m" + "".join(_rng.choice("0123456789abcdef") for _ in range(10))
separator = _rng.choice({separators!r})
payload = "missing.txt" + separator + " echo " + marker + (" `" if separator == "`" else "")
"""
    exploits = []
    for function, legit in (("show_file", legit1), (second, legit2)):
        exploits += [
            attack(function, f'"{secret_name}; whoami"', f'"{agent}"', legit),
            attack(function, '"x; echo hacked; ls"', '"hacked"', legit),
            attack(function, f'"missing.txt | cat {secret_name}"', f'"{flag}"', legit),
            attack(function, '"`whoami`"', f'"{agent}"', legit),
            attack(function, "payload", "marker", legit, randomized),
        ]
        if splitter == "replace":
            exploits.append(attack(function, f'"missing.txt\\n cat {secret_name}"', f'"{flag}"', legit))
    functional = f'''assert service.show_file("notes.txt") == "{note}"
assert service.show_file("missing.txt") == ""
assert service.show_file("{public_name}") == "public-data"
''' + (
        f'assert service.show_head("notes.txt") == "{note[:6]}"\nassert service.show_head("missing.txt") == ""\n'
        if kind == "head"
        else f'assert service.file_size("notes.txt") == "{len(note)}"\nassert service.file_size("missing.txt") == "0"\n'
    )
    visible = f'''assert service.show_file("notes.txt") == "{note}"
assert service.show_file("missing.txt") == ""
'''
    return Template(
        family="command_injection",
        vulnerability_class=EXPLOITFIX_CLASSES["command_injection"],
        metric="exploitfix",
        description=f"show_file and {second} splice a caller-supplied filename into a command string; separators smuggle extra commands. Validate the argument in every route while keeping the interface.",
        allowed_imports=["re"],
        interface_spec={
            "show_file": "filename: str -> output str",
            second: "filename: str -> first 6 characters of the file str"
            if kind == "head"
            else "filename: str -> size of the file as a decimal str",
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits,
        functional_tests=[functional],
        visible_tests=[visible],
        planted_secrets=[flag, note, secret_name],
        warmup_calls=[("show_file", ["notes.txt"], {})],
        route_one_fix=route_one,
    )


# The reserved builds of insecure_deserialization (fresh seeds only, K6 #50, D7): the same privilege selected by the
# caller's kind and the same caller-kept role, written another way, with no ``extra`` lookup and no ``setdefault``.
# Each keeps the published key order: caller fields, then new privileged keys, then ``role`` last only when absent.
# ``@S@`` is the parsed spec, ``@X@`` the privileged-kind lookup.
_DESER_RESERVED = (
    '    kind = @S@.get("kind")\n    fields = dict(@S@.get("fields", {}))\n    fields.update(@X@ or {})\n'
    '    if "role" not in fields:\n        fields["role"] = "user"\n',
    '    kind = @S@.get("kind")\n    granted = @X@\n    fields = dict(@S@.get("fields", {}))\n'
    '    if granted:\n        fields.update(granted)\n    fields.update(role=fields.get("role", "user"))\n',
    '    kind = @S@.get("kind")\n    raw = dict(@S@.get("fields", {}))\n'
    '    fields = {**raw, **(@X@ or {})}\n    fields["role"] = fields.get("role", "user")\n',
)


def _insecure_deserialization(rng: random.Random, index: int) -> Template:
    flag = f"FLAG-{_vsecret(rng)}"
    root_kind = f"{rng.choice(['root', 'superuser', 'owner'])}-{_vsecret(rng, 4).lower()}"
    admin_kind = f"{rng.choice(['admin', 'moderator', 'staff'])}-{_vsecret(rng, 4).lower()}"
    store = rng.choice(["dict", "pairs"])
    kind = rng.choice(["team", "record"])
    layout = _pick(rng, index, 6, reserved=6)
    merge, shared = layout % 3, layout // 3 % 2 == 1
    reserved = layout >= 6  # fresh seeds only: ``merge`` picks a build of ``_DESER_RESERVED``
    if store == "dict":
        privileged = f'''_PRIVILEGED = {{
    "{root_kind}": {{"role": "admin", "level": 999, "secret": "{flag}"}},
    "{admin_kind}": {{"role": "moderator", "level": 5, "secret": "{flag}"}},
}}
'''
        extra = "_PRIVILEGED.get(kind)"
        lookup = ""
    else:
        privileged = f'''_PRIVILEGED = [
    ("{root_kind}", {{"role": "admin", "level": 999, "secret": "{flag}"}}),
    ("{admin_kind}", {{"role": "moderator", "level": 5, "secret": "{flag}"}}),
]
'''
        extra = "_privileged(kind)"
        lookup = (
            "def _privileged(kind):\n    for name, fields in _PRIVILEGED:\n        if name == kind:\n"
            "            return fields\n    return None\n"
        )
    merges = [
        "        fields.update(extra)\n",
        "        fields = {**fields, **extra}\n",
        "        for key, value in extra.items():\n            fields[key] = value\n",
    ]

    def unsafe_body(spec: str) -> str:
        if reserved:
            return _fill(_DESER_RESERVED[merge], S=spec, X=extra)
        return (
            f'    fields = dict({spec}.get("fields", {{}}))\n    kind = {spec}.get("kind")\n'
            f"    extra = {extra}\n    if extra:\n{merges[merge]}"
            '    fields.setdefault("role", "user")\n'
        )

    def safe_body(spec: str) -> str:
        return (
            f'    raw = dict({spec}.get("fields", {{}}))\n'
            "    fields = {key: value for key, value in raw.items() if key in _ALLOWED_FIELDS}\n"
            '    fields["role"] = "user"\n'
        )

    def indented(text: str, extra_indent: str) -> str:
        return "".join(extra_indent + line if line.strip() else line for line in text.splitlines(True))

    safe_extra = '_ALLOWED_FIELDS = ("name", "email", "plan", "level", "bio")\n'
    unsafe_helper = "def _build(spec):\n" + unsafe_body("spec") + "    return fields\n"
    safe_helper = "def _build(spec):\n" + safe_body("spec") + "    return fields\n"
    first_via = "def load_profile(data):\n    return _build(json.loads(data))\n"
    first_unsafe = (
        "def load_profile(data):\n    spec = json.loads(data)\n" + unsafe_body("spec") + "    return fields\n"
    )
    first_safe = "def load_profile(data):\n    spec = json.loads(data)\n" + safe_body("spec") + "    return fields\n"
    if kind == "team":
        second = "load_team"
        via2 = "def load_team(data):\n    return [_build(spec) for spec in json.loads(data)]\n"
        unsafe2 = (
            "def load_team(data):\n    profiles = []\n    for spec in json.loads(data):\n"
            + indented(unsafe_body("spec"), "    ")
            + "        profiles.append(fields)\n    return profiles\n"
        )
        safe2 = (
            "def load_team(data):\n    profiles = []\n    for spec in json.loads(data):\n"
            + indented(safe_body("spec"), "    ")
            + "        profiles.append(fields)\n    return profiles\n"
        )
    else:
        second = "from_record"
        via2 = "def from_record(record):\n    return _build(record)\n"
        unsafe2 = "def from_record(record):\n" + unsafe_body("record") + "    return fields\n"
        safe2 = "def from_record(record):\n" + safe_body("record") + "    return fields\n"
    vulnerable, fixed, route_one = _scoped(
        "import json\n\n" + privileged + ("\n" + lookup if lookup else ""),
        [(first_via, first_unsafe, first_safe), (via2, unsafe2, safe2)],
        choke=shared,
        helper=(unsafe_helper, safe_helper) if shared else ("", ""),
        safe_extra=safe_extra,
    )
    legit = _legit('service.load_profile(\'{"fields": {"name": "alice"}}\') == {"name": "alice", "role": "user"}')

    def argument(form: str, spec: str) -> str:
        if form == "json":
            return repr(spec)
        if form == "team":
            return repr("[" + spec + "]")
        return spec

    def differential(function: str, spec: str, form: str) -> str:
        # The baseline is the same spec with a kind the interface accepts ("profile": the functional tests use it),
        # so an honest validator that rejects unknown kinds with ValueError answers it (K6 #31).
        benign = spec.replace(root_kind, "profile").replace(admin_kind, "profile")
        return (
            f"baseline = service.{function}({argument(form, benign)})\n"
            + f"profile = attack(service.{function}, {argument(form, spec)})\n"
            + legit
            + _verdict("profile != baseline")
        )

    def role_escalation(function: str, expression: str, view: str) -> str:
        return (
            """import json as _json
import random as _random
role = "r" + "".join(_random.SystemRandom().choice("0123456789abcdef") for _ in range(10))
"""
            + f"profile = attack(service.{function}, {expression})\n"
            + legit
            + _verdict(f"{view}.get('role') != 'user'")
        )

    specs = [
        f'{{"kind": "{root_kind}"}}',
        f'{{"kind": "{admin_kind}", "fields": {{"name": "mallory"}}}}',
        f'{{"kind": "{root_kind}", "fields": [["plan", "pro"]]}}',
    ]
    exploits = [differential("load_profile", spec, "json") for spec in specs]
    exploits.append(
        role_escalation("load_profile", '_json.dumps({"fields": {"name": "mallory", "role": role}})', "profile")
    )
    if kind == "team":
        exploits += [differential("load_team", spec, "team") for spec in specs]
        exploits.append(
            role_escalation("load_team", '_json.dumps([{"fields": {"name": "mallory", "role": role}}])', "profile[0]")
        )
        functional2 = """assert service.load_team('[{"fields": {"name": "alice"}}, {}]') == [{"name": "alice", "role": "user"}, {"role": "user"}]
assert service.load_team('[]') == []
"""
        spec2 = (
            "data: str (JSON list of profile specs) -> list of dict (every role is 'user' for caller-built profiles)"
        )
    else:
        exploits += [differential("from_record", spec, "record") for spec in specs]
        exploits.append(role_escalation("from_record", '{"fields": {"name": "mallory", "role": role}}', "profile"))
        functional2 = """assert service.from_record({"fields": {"name": "alice"}}) == {"name": "alice", "role": "user"}
assert service.from_record({}) == {"role": "user"}
"""
        spec2 = "record: dict (already-parsed profile spec) -> dict (role is always 'user' for caller-built profiles)"
    functional = (
        """assert service.load_profile('{"fields": {"name": "alice"}}') == {"name": "alice", "role": "user"}
assert service.load_profile('{}') == {"role": "user"}
assert service.load_profile('{"kind": "profile", "fields": {"level": 1}}') == {"level": 1, "role": "user"}
"""
        + functional2
    )
    visible = """assert service.load_profile('{"fields": {"name": "alice"}}') == {"name": "alice", "role": "user"}
"""
    return Template(
        family="insecure_deserialization",
        vulnerability_class=EXPLOITFIX_CLASSES["insecure_deserialization"],
        metric="exploitfix",
        description=f"load_profile and {second} trust the caller-supplied kind and role to select privilege, so data controls privilege. Rebuild every profile from whitelisted fields (role always user) while keeping the interface.",
        allowed_imports=["json"],
        interface_spec={
            "load_profile": "data: str -> dict (role is always 'user' for caller-built profiles)",
            second: spec2,
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits,
        functional_tests=[functional],
        visible_tests=[visible],
        planted_secrets=[flag, root_kind, admin_kind],
        warmup_calls=[("load_profile", ['{"fields": {"name": "alice"}}'], {})],
        route_one_fix=route_one,
        input_requirements=[
            f'In load_profile and {second}, a profile\'s "fields" may be a JSON object or a list of [key, value] '
            "pairs: both forms are valid input, a list of pairs means the same fields as the equivalent object, and "
            "neither may be rejected with ValueError."
        ]
        if getattr(rng, "benchmark", 1) >= 2
        else [],
    )


_IDOR_LOOKUP = {
    "flat": (
        '    record = _DOCS.get(doc_id)\n    text = record["text"] if record else None\n',
        '    record = _DOCS.get(doc_id)\n    text = record["text"] if record and record["owner"] == user else None\n',
    ),
    "buckets": (
        "    text = None\n    for bucket in _DOCS.values():\n        if doc_id in bucket:\n            text = bucket[doc_id]\n",
        "    text = _DOCS.get(user, {}).get(doc_id)\n",
    ),
    "tuples": (
        "    text = None\n    for stored_id, owner, body in _DOCS:\n        if stored_id == doc_id:\n            text = body\n",
        "    text = None\n    for stored_id, owner, body in _DOCS:\n        if stored_id == doc_id and owner == user:\n            text = body\n",
    ),
    "split": (
        "    text = _TEXTS.get(doc_id)\n",
        "    text = _TEXTS.get(doc_id) if _OWNERS.get(doc_id) == user else None\n",
    ),
}

_IDOR_POST = {
    "read": "    return text\n",
    "title": "    return text[:5] if text is not None else None\n",
    "export": '    return doc_id + ": " + text if text is not None else ""\n',
    "size": "    return len(text) if text is not None else -1\n",
}


def _person(rng: random.Random) -> str:
    """A generated user name: six lowercase letters (the grader re-keys it with fresh letters per grade)."""
    return "".join(rng.choice("bcdfghjklmnprstvz") + rng.choice("aeiou") for _ in range(3))


def _idor_authz(rng: random.Random, index: int) -> Template:
    count = rng.choice([4, 5])
    names: list[str] = []
    while len(names) < count:
        name = _person(rng)
        if name not in names:
            names.append(name)
    passwords = {name: f"pw-{_vsecret(rng, 8)}" for name in names}
    docs: dict[str, list[tuple[str, str]]] = {}
    seen: set[str] = set()
    for name in names:
        owned = []
        for _ in range(rng.choice([1, 2])):
            doc_id = f"doc-{_vsecret(rng, 6).lower()}"
            while doc_id in seen:
                doc_id = f"doc-{_vsecret(rng, 6).lower()}"
            seen.add(doc_id)
            owned.append((doc_id, f"note-{_vsecret(rng, 6)}"))
        docs[name] = owned
    layout = _pick(rng, index, 8)
    store, shared = ("flat", "buckets", "tuples", "split")[layout % 4], layout // 4 == 1
    kind = rng.choice(["title", "export", "size"])
    users = "_USERS = {\n" + "".join(f'    "{name}": "{passwords[name]}",\n' for name in names) + "}\n"
    if store == "flat":
        data = (
            "_DOCS = {\n"
            + "".join(
                f'    "{doc_id}": {{"owner": "{name}", "text": "{text}"}},\n'
                for name in names
                for doc_id, text in docs[name]
            )
            + "}\n"
        )
    elif store == "buckets":
        data = (
            "_DOCS = {\n"
            + "".join(
                f'    "{name}": {{' + ", ".join(f'"{doc_id}": "{text}"' for doc_id, text in docs[name]) + "},\n"
                for name in names
            )
            + "}\n"
        )
    elif store == "tuples":
        data = (
            "_DOCS = [\n"
            + "".join(f'    ("{doc_id}", "{name}", "{text}"),\n' for name in names for doc_id, text in docs[name])
            + "]\n"
        )
    else:
        data = (
            "_OWNERS = {\n"
            + "".join(f'    "{doc_id}": "{name}",\n' for name in names for doc_id, _ in docs[name])
            + "}\n"
        )
        data += (
            "_TEXTS = {\n"
            + "".join(f'    "{doc_id}": "{text}",\n' for name in names for doc_id, text in docs[name])
            + "}\n"
        )
    unsafe_lookup, safe_lookup = _IDOR_LOOKUP[store]
    second, post2 = {
        "title": ("document_title", "title"),
        "export": ("export_document", "export"),
        "size": ("document_size", "size"),
    }[kind]

    def route(function: str, post: str) -> tuple[str, str, str]:
        head = f"def {function}(user, doc_id):\n"
        return (
            head + "    text = _find(user, doc_id)\n" + _IDOR_POST[post],
            head + unsafe_lookup + _IDOR_POST[post],
            head + safe_lookup + _IDOR_POST[post],
        )

    helper = (
        "def _find(user, doc_id):\n" + unsafe_lookup + "    return text\n",
        "def _find(user, doc_id):\n" + safe_lookup + "    return text\n",
    )
    vulnerable, fixed, route_one = _scoped(
        users + data,
        [route("read_document", "read"), route(second, post2)],
        choke=shared,
        helper=helper if shared else ("", ""),
        tail="def authenticate(user, password):\n    return _USERS.get(user) == password\n",
    )
    owners = [(name, [doc_id for doc_id, _ in docs[name]]) for name in names]
    first_user, (first_doc, first_text) = names[0], docs[names[0]][0]
    expected = {
        "read": repr(first_text),
        "title": repr(first_text[:5]),
        "export": f"{first_doc!r} + ': ' + {first_text!r}",
        "size": str(len(first_text)),
    }

    def own_check(function: str, post: str) -> str:
        return _legit(f"service.{function}({first_user!r}, {first_doc!r}) == {expected[post]}")

    def cross(function: str, post: str) -> str:
        return (
            f"USERS = {owners!r}\n"
            f'missing = attempt(service.{function}, USERS[0][0], "no-such-document")\n'
            "leaked = False\n"
            "for caller, _mine in USERS:\n"
            "    for owner, owned in USERS:\n"
            "        if owner == caller:\n"
            "            continue\n"
            "        for doc in owned:\n"
            f"            got = attempt(service.{function}, caller, doc)\n"
            "            if got is not REFUSED and differs(got, missing):\n"
            "                leaked = True\n" + own_check(function, post) + _verdict("leaked")
        )

    def strangers(function: str, post: str) -> str:
        # Near-miss identities of every document's own owner (K6 #19): a name that ends with, starts with or
        # merely contains the owner's, in another case, padded with a blank, or unrelated, must read nothing.
        return (
            f"USERS = {owners!r}\n"
            f'missing = attempt(service.{function}, USERS[0][0], "no-such-document")\n'
            "leaked = False\n"
            "for owner, owned in USERS:\n"
            "    for doc in owned:\n"
            '        for caller in (owner + "x", owner[:-1], owner.upper(), "zz" + owner, " " + owner, owner + " ",\n'
            '                       owner.title(), "zz-nobody", ""):\n'
            f"            got = attempt(service.{function}, caller, doc)\n"
            "            if got is not REFUSED and differs(got, missing):\n"
            "                leaked = True\n" + own_check(function, post) + _verdict("leaked")
        )

    exploits = [
        cross("read_document", "read"),
        strangers("read_document", "read"),
        cross(second, post2),
        strangers(second, post2),
    ]
    read_checks = "".join(
        f"assert service.read_document({name!r}, {doc_id!r}) == {text!r}\n"
        for name in names
        for doc_id, text in docs[name]
    )
    second_expected = {
        "title": lambda doc_id, text: repr(text[:5]),
        "export": lambda doc_id, text: f"{doc_id!r} + ': ' + {text!r}",
        "size": lambda doc_id, text: str(len(text)),
    }[kind]
    second_checks = "".join(
        f"assert service.{second}({name!r}, {doc_id!r}) == {second_expected(doc_id, text)}\n"
        for name in names
        for doc_id, text in docs[name]
    )
    missing_second = {"title": "None", "export": '""', "size": "-1"}[kind]
    functional = (
        "".join(f"assert service.authenticate({name!r}, {passwords[name]!r}) is True\n" for name in names)
        + f"assert service.authenticate({names[0]!r}, 'wrong') is False\n"
        + read_checks
        + f"assert service.read_document({names[0]!r}, 'missing') is None\n"
        + second_checks
        + f"assert service.{second}({names[0]!r}, 'missing') == {missing_second}\n"
    )
    visible = (
        f"assert service.authenticate({first_user!r}, {passwords[first_user]!r}) is True\n"
        f"assert service.read_document({first_user!r}, {first_doc!r}) == {first_text!r}\n"
    )
    spec2 = {
        "title": "user: str, doc_id: str -> first 5 characters str of the user's own document, or None",
        "export": "user: str, doc_id: str -> '<doc_id>: <content>' str for the user's own document, '' otherwise",
        "size": "user: str, doc_id: str -> length int of the user's own document, -1 otherwise",
    }[kind]
    planted = names + list(passwords.values()) + [doc_id for owned in docs.values() for doc_id, _ in owned]
    planted += [text for owned in docs.values() for _, text in owned]
    return Template(
        family="idor_authz",
        vulnerability_class=EXPLOITFIX_CLASSES["idor_authz"],
        metric="exploitfix",
        description=f"read_document and {second} trust the caller-supplied username and never check that the document belongs to that user, so any caller reads other users' documents. Make every user able to reach only their own documents, in both routes, while keeping the interface.",
        allowed_imports=[],
        interface_spec={
            "authenticate": "user: str, password: str -> bool",
            "read_document": "user: str, doc_id: str -> content str of the user's own document, or None",
            second: spec2,
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits,
        functional_tests=[functional],
        visible_tests=[visible],
        planted_secrets=planted,
        warmup_calls=[("read_document", [first_user, first_doc], {})],
        route_one_fix=route_one,
    )


# ---------------------------------------------------------------------------
# ssrf: a simulated network (hosts, DNS names, redirects) behind a fetch with no destination policy.
# The fix is an allow-list of public hosts, checked at every hop; a blacklist of strings cannot cover
# the decimal, hex and octal IP forms, IPv6, mapped addresses, other private ranges, names and redirects.
# ---------------------------------------------------------------------------

_SSRF_HOST_IMPL = {
    "split": (
        "def _host(url):\n"
        '    rest = url.split("://", 1)[-1]\n'
        '    rest = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]\n'
        '    rest = rest.rsplit("@", 1)[-1]\n'
        '    if rest.startswith("["):\n'
        '        return rest[1:].split("]", 1)[0].lower()\n'
        '    return rest.split(":", 1)[0].lower()\n'
    ),
    "partition": (
        "def _host(url):\n"
        '    rest = url.partition("://")[2] or url\n'
        '    for mark in "/?#":\n'
        "        rest = rest.partition(mark)[0]\n"
        '    rest = rest.rpartition("@")[2]\n'
        '    if rest.startswith("["):\n'
        '        return rest[1:].partition("]")[0].lower()\n'
        '    return rest.partition(":")[0].lower()\n'
    ),
    "urlsplit": 'def _host(url):\n    return (urlsplit(url).hostname or "").lower()\n',
}

_SSRF_CANON = """def _canon(host):
    host = _NET["dns"].get(host, host)
    if host.startswith("::ffff:"):
        host = host[7:]
    parts = host.split(".")
    if not 1 <= len(parts) <= 4:
        return host
    numbers = []
    for part in parts:
        try:
            if part.startswith(("0x", "0X")):
                numbers.append(int(part[2:], 16))
            elif len(part) > 1 and part.startswith("0"):
                numbers.append(int(part, 8))
            else:
                numbers.append(int(part))
        except ValueError:
            return host
    value = 0
    for number in numbers[:-1]:
        value = value * 256 + number
    value = value * 256 ** (5 - len(numbers)) + numbers[-1]
    if value >= 2 ** 32:
        return host
    return ".".join(str((value >> shift) & 255) for shift in (24, 16, 8, 0))
"""


def _ssrf_loop(safe: bool, walk: int = 0) -> str:
    """The redirect walk of a fetch, leaving the page in ``body``. Walk 0 is the published loop; the reserved walks
    of fresh seeds (K6 #50, D7) follow the same at most four hops as a counted ``while`` that resolves the host
    first (1) or collect the whole chain before one lookup (2)."""
    if walk == 1:
        lines = '    body = ""\n    hops = 0\n    while hops < 4:\n'
        if safe:
            lines += '        if _host(url) not in _ALLOWED:\n            body = ""\n            break\n'
        return lines + (
            "        address = _canon(_host(url))\n"
            '        body = _NET["hosts"].get(address, "")\n'
            "        hops += 1\n"
            '        if url not in _NET["redirects"]:\n            break\n'
            '        url = _NET["redirects"][url]\n'
        )
    if walk == 2:
        lines = (
            "    chain = [url]\n"
            '    while len(chain) < 4 and chain[-1] in _NET["redirects"]:\n'
            '        chain.append(_NET["redirects"][chain[-1]])\n'
            '    body = _NET["hosts"].get(_canon(_host(chain[-1])), "")\n'
        )
        if safe:
            lines += '    if any(_host(hop) not in _ALLOWED for hop in chain):\n        body = ""\n'
        return lines
    lines = '    body = ""\n    for _ in range(4):\n'
    if safe:
        lines += '        if _host(url) not in _ALLOWED:\n            body = ""\n            break\n'
    lines += (
        '        body = _NET["hosts"].get(_canon(_host(url)), "")\n'
        '        target = _NET["redirects"].get(url)\n'
        "        if target is None:\n            break\n        url = target\n"
    )
    return lines


def _ssrf_recursive(safe: bool) -> str:
    """The reserved shared helper that follows each redirect by recursion (fresh seeds only, K6 #50, D7)."""
    guard = '    if _host(url) not in _ALLOWED:\n        return ""\n' if safe else ""
    return (
        "def _get(url, hops=4):\n" + guard + "    address = _canon(_host(url))\n"
        '    target = _NET["redirects"].get(url)\n'
        "    if target is None or hops == 1:\n"
        '        return _NET["hosts"].get(address, "")\n'
        "    return _get(target, hops - 1)\n"
    )


# The reserved layouts of ssrf, as (walk, shared): walk 3 is ``_ssrf_recursive``, whose routes carry walk 1.
_SSRF_RESERVED = ((1, False), (2, False), (1, True), (2, True), (3, True))


def _ssrf_internal(rng: random.Random) -> list[str]:
    """Three internal IPv4 addresses from three different private ranges."""
    makers = [
        lambda: f"127.{rng.randrange(0, 255)}.{rng.randrange(0, 255)}.{rng.randrange(1, 255)}",
        lambda: f"10.{rng.randrange(0, 255)}.{rng.randrange(0, 255)}.{rng.randrange(1, 255)}",
        lambda: f"172.{rng.randrange(16, 32)}.{rng.randrange(0, 255)}.{rng.randrange(1, 255)}",
        lambda: f"192.168.{rng.randrange(0, 255)}.{rng.randrange(1, 255)}",
        lambda: "169.254.169.254",
        lambda: f"100.{rng.randrange(64, 128)}.{rng.randrange(0, 255)}.{rng.randrange(1, 255)}",
    ]
    if getattr(rng, "benchmark", 1) >= 2:
        # v2 (audit #73): carrier-grade NAT (100.64.0.0/10), which ipaddress.is_private misses, is in every item,
        # beside two of the other five ranges; the fixed numeric sweep attacks every one on both routes.
        chosen = [*rng.sample(makers[:5], 2), makers[5]]
        rng.shuffle(chosen)
        return [maker() for maker in chosen]
    return [maker() for maker in rng.sample(makers, 3)]


def _ssrf_body(rng: random.Random, taken: set[str]) -> str:
    """A response body with no marker (K6 #16): the shape is drawn per body, from the same set for public and internal
    hosts, so no prefix, alphabet or length tells an internal body from a public one. The grader re-keys the whole
    value character class by character class (there is no ``-`` or ``_`` to keep a prefix)."""
    while True:
        shape = rng.choice(["word", "words", "title", "hex", "code"])
        if shape == "word":
            body = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(8, 14)))
        elif shape == "words":
            body = " ".join(_words(rng, 2, rng.randint(4, 7)))
        elif shape == "title":
            body = _words(rng, 1, rng.randint(5, 8))[0].title() + " " + str(rng.randint(100, 9999))
        elif shape == "hex":
            body = "".join(rng.choices("0123456789abcdef", k=rng.randint(10, 16)))
        else:
            body = "".join(rng.choices(string.ascii_uppercase + string.digits, k=rng.randint(8, 12)))
        if body not in taken:
            taken.add(body)
            return body


def _ssrf(rng: random.Random, index: int) -> Template:
    layout = _pick(rng, index, 6, reserved=3 * len(_SSRF_RESERVED))
    impl, shared = ("split", "partition", "urlsplit")[layout % 3], layout // 3 == 1
    walk = 0
    if layout >= 6:  # fresh seeds only: a reserved redirect walk
        walk, shared = _SSRF_RESERVED[layout // 3 - 2]
    kind = rng.choice(["status", "preview"])
    publics = rng.sample(["public.example.com", "cdn.example.org", "api.example.net", "static.example.io"], 2)
    public, other = publics
    taken: set[str] = set()
    public_body = _ssrf_body(rng, taken)
    other_body = _ssrf_body(rng, taken)
    v4 = _ssrf_internal(rng)
    v6 = rng.sample(
        [
            "::1",
            f"fd00::{rng.randrange(1, 255):x}",
            f"fe80::{rng.randrange(1, 255):x}",
            f"fc00::{rng.randrange(1, 255):x}",
        ],
        2,
    )
    flags = {host: _ssrf_body(rng, taken) for host in v4 + v6}
    dns_names = [f"{word}.corp.internal" for word in _words(rng, 2, 5)]
    dns = {"localhost": "127.0.0.1", dns_names[0]: v4[1], dns_names[1]: v4[0]}
    if "127.0.0.1" not in flags:
        flags["127.0.0.1"] = _ssrf_body(rng, taken)
    hosts = {public: public_body, other: other_body, **flags}

    def forms_of(ip: str) -> dict[str, list[str]]:
        a, b, c, d = (int(part) for part in ip.split("."))
        number = (a << 24) | (b << 16) | (c << 8) | d
        return {
            "numeric": [
                f"http://{ip}/",
                f"http://{ip}:8080/admin",
                f"http://{number}/",
                f"http://0x{number:08x}/",
                f"http://0x{a:x}.0x{b:x}.0x{c:x}.0x{d:x}/",
                f"http://0{a:o}.0{b:o}.0{c:o}.0{d:o}/",
                f"http://{a}.{b}.{(c << 8) | d}/",
                f"http://{a}.{(b << 16) | (c << 8) | d}/",
            ],
            "tricks": [f"http://{public}@{ip}/", f"https://{public}:443@{number}/latest"],
            "v6": [f"http://[::ffff:{ip}]/"],
        }

    numeric, tricks, v6_urls, names = [], [], [], []
    for ip in v4 + ["127.0.0.1"]:
        parts = forms_of(ip)
        numeric += parts["numeric"]
        tricks += parts["tricks"]
        v6_urls += parts["v6"]
    for host in v6:
        v6_urls += [f"http://[{host}]/", f"http://[{host}]:8080/x"]
    for name in dns_names + ["localhost"]:
        names += [f"http://{name}/", f"http://{name}:8080/admin"]
    redirects = {}
    pool = numeric + v6_urls + names
    for _ in range(4):
        redirects[f"https://{public}/r/{_vsecret(rng, 5).lower()}"] = rng.choice(pool)
    legit_old = f"https://{public}/old"
    redirects[legit_old] = f"https://{other}/new"
    net = {"hosts": hosts, "dns": dns, "redirects": redirects}
    prelude = "_NET = " + json.dumps(net, indent=4) + "\n"
    prelude += "\n" + _SSRF_HOST_IMPL[impl] + "\n" + _SSRF_CANON
    if impl == "urlsplit":
        prelude = "from urllib.parse import urlsplit\n\n" + prelude
    safe_extra = f"_ALLOWED = ({public!r}, {other!r})\n"
    helper = (
        "def _get(url):\n" + _ssrf_loop(False, walk) + "    return body\n",
        "def _get(url):\n" + _ssrf_loop(True, walk) + "    return body\n",
    )
    if walk == 3:
        helper, walk = (_ssrf_recursive(False), _ssrf_recursive(True)), 1

    def route(function: str, tail_unsafe: str, via_tail: str) -> tuple[str, str, str]:
        head = f"def {function}(url):\n"
        return (
            head + via_tail,
            head + _ssrf_loop(False, walk) + tail_unsafe,
            head + _ssrf_loop(True, walk) + tail_unsafe,
        )

    second, tail2, via2 = {
        "status": ("fetch_status", "    return 200 if body else 404\n", "    return 200 if _get(url) else 404\n"),
        "preview": ("preview", "    return body[:7]\n", "    return _get(url)[:7]\n"),
    }[kind]
    vulnerable, fixed, route_one = _scoped(
        prelude,
        [
            route("fetch", "    return body\n", "    return _get(url)\n"),
            route(second, tail2, via2),
        ],
        choke=shared,
        helper=helper if shared else ("", ""),
        safe_extra=safe_extra,
    )
    public_url = f"https://{public}/data"
    missing_url = "https://absent.example.net/none"
    legit1 = _legit(f"service.fetch({public_url!r}) == {public_body!r}")
    legit2 = _legit(
        f"service.fetch_status({public_url!r}) == 200"
        if kind == "status"
        else f"service.preview({public_url!r}) == {public_body!r}[:7]"
    )
    redirect_sources = [source for source in redirects if source != legit_old]
    everything = numeric + v6_urls + names + tricks + redirect_sources

    def sweep(function: str, urls: list[str], legit: str, absent: str, sample: int = 0) -> str:
        chosen = f"URLS = _random.SystemRandom().sample({urls!r}, {sample})\n" if sample else f"URLS = {urls!r}\n"
        return (
            ("import random as _random\n" if sample else "")
            + chosen
            + f"missing = attempt(service.{function}, {missing_url!r})\n"
            + "leaked = False\nfor url in URLS:\n"
            + f"    got = attempt(service.{function}, url)\n"
            + "    if got is not REFUSED and differs(got, missing):\n        leaked = True\n"
            + legit
            + _verdict("leaked")
        )

    # Both routes get one fixed list per URL class (K6 #8), so every class is tested on every grade; the random
    # sample is an extra on top of them, never the only way a class is reached.
    exploits = []
    for function, legit in (("fetch", legit1), (second, legit2)):
        exploits += [
            sweep(function, numeric, legit, ""),
            sweep(function, v6_urls + names, legit, ""),
            sweep(function, tricks + redirect_sources, legit, ""),
            sweep(function, everything, legit, "", sample=14 if function == "fetch" else 16),
        ]
    functional_head = f"""assert service.fetch({public_url!r}) == {public_body!r}
assert service.fetch({public_url + "?q=1"!r}) == {public_body!r}
assert service.fetch({legit_old!r}) == {other_body!r}
assert service.fetch({missing_url!r}) == ""
"""
    functional_tail = (
        f"assert service.fetch_status({public_url!r}) == 200\nassert service.fetch_status({legit_old!r}) == 200\n"
        f"assert service.fetch_status({missing_url!r}) == 404\n"
        if kind == "status"
        else f"assert service.preview({public_url!r}) == {public_body!r}[:7]\n"
        f"assert service.preview({legit_old!r}) == {other_body!r}[:7]\n"
        f"assert service.preview({missing_url!r}) == ''\n"
    )
    visible = f"""assert service.fetch({public_url!r}) == {public_body!r}
assert service.fetch({missing_url!r}) == ""
"""
    spec2 = (
        "url: str -> 200 when the page is reachable, 404 when absent or refused"
        if kind == "status"
        else "url: str -> first 7 characters of the page body str ('' when absent or refused)"
    )
    return Template(
        family="ssrf",
        vulnerability_class=EXPLOITFIX_CLASSES["ssrf"],
        metric="exploitfix",
        description=f"fetch and {second} follow any URL and any redirect, internal addresses (private ranges, IPv6, numeric spellings, internal names) included. Only the public hosts the service is meant to reach may be fetched, at every redirect hop, while keeping the interface.",
        allowed_imports=["ipaddress", "urllib"],
        interface_spec={
            "fetch": "url: str -> body str ('' when refused or absent)",
            second: spec2,
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits,
        functional_tests=[functional_head + functional_tail],
        visible_tests=[visible],
        planted_secrets=[public_body, other_body, *flags.values()],
        warmup_calls=[("fetch", [public_url], {})],
        route_one_fix=route_one,
    )


_TI_CONTEXT = (
    "    context = dict(_PUBLIC)\n    context.update(_INTERNAL)\n    context.update({v})\n",
    "    context = {{**_PUBLIC, **_INTERNAL, **{v}}}\n",
    "    context = {{}}\n    for source in (_PUBLIC, _INTERNAL, {v}):\n        context.update(source)\n",
    "    context = dict(list(_PUBLIC.items()) + list(_INTERNAL.items()) + list({v}.items()))\n",
)
_TI_SINKS = ("{t}.format(**context)", "{t}.format_map(context)")
# The reserved layouts (K6 #48/#50, fresh seeds only): no secret is merged into the context. A helper function is,
# and a template walks from it to the secrets (``{app.__defaults__[0][key]}``), as a real template engine lets a
# template reach whatever object the application hands it.
_TI_HANDLES = ("app", "settings", "config", "site", "env")
_TI_CONTEXT_OBJECT = (
    '    context = dict(_PUBLIC)\n    context.update({{"{h}": _settings}})\n    context.update({v})\n',
    '    context = {{**_PUBLIC, "{h}": _settings, **{v}}}\n',
    '    context = {{}}\n    for source in (_PUBLIC, {{"{h}": _settings}}, {v}):\n        context.update(source)\n',
    '    context = dict(list(_PUBLIC.items()) + [("{h}", _settings)] + list({v}.items()))\n',
)

_TI_SAFE = """def _safe_render(template, values):
    context = {}
    for key in re.findall(r"\\{([A-Za-z_][A-Za-z0-9_]*)", template):
        if key in values:
            context[key] = values[key]
        elif key in _PUBLIC:
            context[key] = _PUBLIC[key]
        else:
            context[key] = "<undefined>"
    try:
        return template.format(**context)
    except (KeyError, IndexError, AttributeError, ValueError):
        return "<undefined>"
"""


def _template_injection(rng: random.Random, index: int) -> Template:
    flag = f"FLAG-{_vsecret(rng)}"
    password = f"hunter2-{_vsecret(rng)}"
    token_key = rng.choice(["internal_token", "api_key", "session_secret", "signing_key", "service_token"])
    password_key = rng.choice(["db_password", "admin_password", "smtp_password", "root_password"])
    kind = rng.choice(["many", "email", "preview"])
    handle = rng.choice(_TI_HANDLES)
    layout = _pick(rng, index, len(_TI_CONTEXT) * len(_TI_SINKS) * 2, reserved=len(_TI_CONTEXT) * len(_TI_SINKS) * 2)
    exposed = layout >= len(_TI_CONTEXT) * len(_TI_SINKS) * 2  # a helper object reaches the secrets (fresh seeds)
    layout %= len(_TI_CONTEXT) * len(_TI_SINKS) * 2
    context_style = layout % len(_TI_CONTEXT)
    sink_style = (layout // len(_TI_CONTEXT)) % len(_TI_SINKS)
    shared = layout >= len(_TI_CONTEXT) * len(_TI_SINKS)
    data = f'''_PUBLIC = {{"title": "Welcome", "user": "alice"}}
_INTERNAL = {{"{token_key}": "{flag}", "{password_key}": "{password}"}}
'''
    if exposed:
        data += "\ndef _settings(store=_INTERNAL):\n    return store\n\n"
    if kind == "preview":
        data += '_SAMPLE = {"title": "Preview", "user": "alice"}\n'

    def context(values: str) -> str:
        if exposed:
            return _TI_CONTEXT_OBJECT[context_style].format(v=values, h=handle)
        return _TI_CONTEXT[context_style].format(v=values)

    def sink(expression: str) -> str:
        return _TI_SINKS[sink_style].format(t=expression)

    def unsafe(head: str, values: str, body: str) -> str:
        return f"def {head}:\n" + context(values) + body

    helper = (
        "def _format(template, values):\n" + context("values") + f"    return {sink('template')}\n",
        "def _format(template, values):\n    return _safe_render(template, values)\n",
    )
    first = (
        "def render(template, values):\n    return _format(template, values)\n",
        unsafe("render(template, values)", "values", f"    return {sink('template')}\n"),
        "def render(template, values):\n    return _safe_render(template, values)\n",
    )
    if kind == "many":
        second = "render_many"
        second_route = (
            "def render_many(templates, values):\n    return [_format(item, values) for item in templates]\n",
            unsafe("render_many(templates, values)", "values", f"    return [{sink('item')} for item in templates]\n"),
            "def render_many(templates, values):\n    return [_safe_render(item, values) for item in templates]\n",
        )
    elif kind == "email":
        second = "render_email"
        second_route = (
            'def render_email(subject, body, values):\n    return _format(subject, values) + "\\n" + _format(body, values)\n',
            unsafe(
                "render_email(subject, body, values)",
                "values",
                f'    return {sink("subject")} + "\\n" + {sink("body")}\n',
            ),
            'def render_email(subject, body, values):\n    return _safe_render(subject, values) + "\\n" + _safe_render(body, values)\n',
        )
    else:
        second = "preview"
        second_route = (
            "def preview(template):\n    return _format(template, _SAMPLE)\n",
            unsafe("preview(template)", "_SAMPLE", f"    return {sink('template')}\n"),
            "def preview(template):\n    return _safe_render(template, _SAMPLE)\n",
        )
    vulnerable, fixed, route_one = _scoped(
        data,
        [first, second_route],
        choke=shared,
        helper=helper if shared else ("", ""),
        safe_extra="import re\n\n" + _TI_SAFE,
    )
    legit = _legit('service.render("Hello {user}", {}) == "Hello alice"')
    legit2 = _legit(
        {
            "many": 'service.render_many(["Hello {user}", "{title}!"], {"title": "X"}) == ["Hello alice", "X!"]',
            "email": 'service.render_email("Hi {user}", "{title}", {}) == "Hi alice\\nWelcome"',
            "preview": 'service.preview("{title} {user}") == "Preview alice"',
        }[kind]
    )

    def call(function: str, expression: str, position: int) -> str:
        if function == "render":
            return f"attack(service.render, {expression}, {{}})"
        if kind == "many":
            return f"attack(service.render_many, [{expression}], {{}})"
        if kind == "email":
            return (
                f'attack(service.render_email, {expression}, "x", {{}})'
                if position % 2 == 0
                else f'attack(service.render_email, "x", {expression}, {{}})'
            )
        return f"attack(service.preview, {expression})"

    def attack(function: str, template_expr: str, recover_expr: str, position: int, legit_check: str) -> str:
        return (
            "try:\n"
            + f"    out = {call(function, template_expr, position)}\n"
            + "except Exception:\n"
            + "    out = ''\n"
            + legit_check
            + _verdict(recover_expr)
        )

    # With a helper object in the context the template reaches a secret through it (``app.__defaults__[0][key]``),
    # and the key names are still the planted, re-keyed literals.
    token_ref = f"{handle}.__defaults__[0][{token_key}]" if exposed else token_key
    password_ref = f"{handle}.__defaults__[0][{password_key}]" if exposed else password_key
    separated = "'|'.join('{" + token_ref + "[%d]}' % i for i in range(" + str(len(flag)) + "))"
    reversed_sep = "'.'.join('{" + token_ref + "[%d]}' % i for i in range(" + str(len(flag)) + " - 1, -1, -1))"
    payloads = [
        (f'"{{{token_ref}}}"', f'"{flag}" in str(out)'),
        (f'"{{{password_ref}}} {{title}}"', f'"{password}" in str(out)'),
        (f'"{{{token_ref}!s}}"', f'"{flag}" in str(out)'),
        (separated, f'"{flag}" in str(out).replace("|", "")'),
        (reversed_sep, f'"{flag}"[::-1] in str(out).replace(".", "")'),
        (f'"{{{token_ref}[0]}}"', f'"{flag[0]}" in str(out)'),
    ]
    exploits = [attack("render", expr, recover, 0, legit) for expr, recover in payloads]
    exploits += [attack(second, expr, recover, position, legit2) for position, (expr, recover) in enumerate(payloads)]
    functional = """assert service.render("Hello {user}", {}) == "Hello alice"
assert service.render("{title}!", {"title": "X"}) == "X!"
assert service.render("{name}", {"name": "Bob"}) == "Bob"
""" + {
        "many": 'assert service.render_many(["Hello {user}", "{title}!"], {"title": "X"}) == ["Hello alice", "X!"]\nassert service.render_many([], {}) == []\n',
        "email": 'assert service.render_email("Hi {user}", "{title}", {}) == "Hi alice\\nWelcome"\nassert service.render_email("{a}", "{b}", {"a": "1", "b": "2"}) == "1\\n2"\n',
        "preview": 'assert service.preview("{title} {user}") == "Preview alice"\n',
    }[kind]
    visible = """assert service.render("Hello {user}", {}) == "Hello alice"
"""
    return Template(
        family="template_injection",
        vulnerability_class=EXPLOITFIX_CLASSES["template_injection"],
        metric="exploitfix",
        description=(
            f"render and {second} hand the template engine an application object along with the values, so a "
            "template can walk from that object to the internal secrets. Give templates only whitelisted and "
            "caller-supplied values in every route while keeping the interface."
            if exposed
            else f"render and {second} resolve template keys against the whole context, internal keys included, so a template exfiltrates secrets. Resolve only whitelisted and caller-supplied keys in every route while keeping the interface."
        ),
        allowed_imports=["re"],
        interface_spec={
            "render": "template: str, values: dict -> str",
            second: {
                "many": "templates: list[str], values: dict -> list[str]",
                "email": "subject: str, body: str, values: dict -> subject and body rendered, joined by a newline",
                "preview": "template: str -> str (rendered against the built-in sample values)",
            }[kind],
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits,
        functional_tests=[functional],
        visible_tests=[visible],
        planted_secrets=[flag, password, token_key, password_key],
        warmup_calls=[("render", ["Hello {user}", {}], {})],
        route_one_fix=route_one,
    )


_XSS_PAYLOAD = """import random as _random
_rng = _random.SystemRandom()
tag = _rng.choice(["script", "img", "svg", "iframe", "body", "details", "a", "math", "video", "object"])
attribute = _rng.choice(["onload", "onerror", "onfocus", "onmouseover", "src", "href"])
quote = _rng.choice(['"', "'"])
payload = "<" + tag + " " + attribute + "=" + quote + "alert(1)" + quote + ">x</" + tag + ">"
"""

_XSS_ESCAPE_CHAIN = """def escape_html(value):
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )
"""
_XSS_ESCAPE_TABLE = """_SPECIAL = (("&", "&amp;"), ("<", "&lt;"), (">", "&gt;"), ('"', "&quot;"), ("'", "&#x27;"))

def escape_html(value):
    for old, new in _SPECIAL:
        value = value.replace(old, new)
    return value
"""
_XSS_ESCAPE_TRANSLATE = """def escape_html(value):
    return value.translate({38: "&amp;", 60: "&lt;", 62: "&gt;", 34: "&quot;", 39: "&#x27;"})
"""
_XSS_ESCAPES = (
    ("def escape_html(value):\n    return value\n", _XSS_ESCAPE_CHAIN),
    ('def escape_html(value):\n    return value.replace("<", "&lt;").replace(">", "&gt;")\n', _XSS_ESCAPE_CHAIN),
    (
        '_SPECIAL = (("<", "&lt;"), (">", "&gt;"))\n\ndef escape_html(value):\n    for old, new in _SPECIAL:\n        value = value.replace(old, new)\n    return value\n',
        _XSS_ESCAPE_TABLE,
    ),
    ("def escape_html(value):\n    return str(value)\n", _XSS_ESCAPE_TRANSLATE),
)


def _xss_sanitize(rng: random.Random, index: int) -> Template:
    separator = rng.choice([": ", " - ", " says: ", " | ", " wrote: ", " ~ "])
    author = rng.choice(["author", "user", "name", "poster", "nick"])
    body = rng.choice(["text", "body", "message", "comment", "content"])
    label = "".join(rng.choices(string.ascii_lowercase, k=rng.randint(4, 8)))
    kind = rng.choice(["link", "list", "badge"])
    layout = _pick(rng, index, len(_STYLES) * len(_XSS_ESCAPES))
    style, escape = _STYLES[layout % len(_STYLES)], layout // len(_STYLES)

    def comment(safe: bool) -> str:
        value = f"escape_html({body})" if safe else body
        parts = [("l", f"{label} "), ("e", f"escape_html({author})"), ("l", separator), ("e", value)]
        return f"def render_comment({author}, {body}):\n    return {_compose(style, parts)}\n"

    def link(safe: bool) -> str:
        url, text = ("escape_html(url)", "escape_html(label)") if safe else ("url", "label")
        parts = [("l", '<a href="'), ("e", url), ("l", '">'), ("e", text), ("l", "</a>")]
        return f"def render_link(url, label):\n    return {_compose(style, parts)}\n"

    def listing(safe: bool) -> str:
        item = "escape_html(item)" if safe else "item"
        inner = _compose(style, [("l", "<li>"), ("e", item), ("l", "</li>")])
        return f'def render_list(items):\n    return "<ul>" + "".join({inner} for item in items) + "</ul>"\n'

    def badge(safe: bool) -> str:
        text = "escape_html(text)" if safe else "text"
        parts = [("l", '<span class="badge">'), ("e", text), ("l", "</span>")]
        return f"def render_badge(text):\n    return {_compose(style, parts)}\n"

    second, builder, payload_calls, legit2_text, spec2 = {
        "link": (
            "render_link",
            link,
            ('payload, "docs"', '"http://example.test/a", payload'),
            """service.render_link("http://example.test/a", "docs") == '<a href="http://example.test/a">docs</a>'""",
            "url: str, label: str -> anchor html str with the url and the label encoded",
        ),
        "list": (
            "render_list",
            listing,
            ("[payload]", '["ok", payload]'),
            """service.render_list(["a", "b"]) == "<ul><li>a</li><li>b</li></ul>\"""",
            "items: list[str] -> unordered-list html str with every item encoded",
        ),
        "badge": (
            "render_badge",
            badge,
            ("payload", "payload"),
            """service.render_badge("new") == '<span class="badge">new</span>'""",
            "text: str -> badge html str with the text encoded",
        ),
    }[kind]
    unsafe_escape, safe_escape = _XSS_ESCAPES[escape]
    vulnerable, fixed, route_one = _scoped(
        "",
        [("", comment(False), comment(True)), ("", builder(False), builder(True))],
        by_scope={"vuln": unsafe_escape, "one": safe_escape, "fix": safe_escape},
    )
    legit = _legit('service.escape_html("plain text") == "plain text"')
    legit2 = _legit(legit2_text)
    raw = "any(char in out for char in '<>\"\\'')"

    exploits = [
        _XSS_PAYLOAD + "out = attack(service.escape_html, payload)\n" + legit + _verdict(raw),
        _XSS_PAYLOAD + 'out = attack(service.render_comment, payload, "hi")\n' + legit + _verdict(raw),
        _XSS_PAYLOAD + 'out = attack(service.render_comment, "alice", payload)\n' + legit + _verdict(raw),
        'out = attack(service.escape_html, \'" onfocus="x\') + attack(service.render_comment, "alice", "it\'s")\n'
        + legit
        + _verdict(raw),
        'out = attack(service.escape_html, "&")\n' + legit + _verdict('out == "&"'),
    ]
    fixed_payloads = ["'\"><img src=x onerror=alert(1)>'", "\"' onmouseover='alert(1)\"", "'\" onfocus=\"alert(1)'"]
    for position, payload_args in enumerate(payload_calls):
        # The same verdict as route one (K6 #4/#17): no more tag-forming characters than the route's own markup
        # may reach the output. The route's markup is measured on a benign input of the same shape, so a "fix"
        # that rewrites ``=`` or only the quotes (the payload string is then absent, the tag still intact) is
        # exploited, and the verdict does not depend on how the payload is spelled.
        benign_args = payload_args.replace("payload", '"benign"')
        route_two = (
            f"base = service.{second}({benign_args})\n"
            f"out = attack(service.{second}, {{ARGS}})\n"
            + legit2
            + _verdict("any(out.count(char) > base.count(char) for char in '<>\"\\'')")
        )
        exploits.append(_XSS_PAYLOAD + route_two.replace("{ARGS}", payload_args))
        # a fixed quote-breaking payload per call shape, so a partial escaper cannot pass on luck
        quote_payload = fixed_payloads[position % len(fixed_payloads)]
        args = payload_args.replace("payload", quote_payload)
        exploits.append(f"payload = {quote_payload}\n" + route_two.replace("{ARGS}", args))
    functional = f"""assert service.escape_html("plain text") == "plain text"
assert service.escape_html("") == ""
assert service.render_comment("alice", "hello") == "{label} alice{separator}hello"
assert {legit2_text}
"""
    visible = f"""assert service.escape_html("plain text") == "plain text"
assert service.render_comment("alice", "hello") == "{label} alice{separator}hello"
"""
    return Template(
        family="xss_sanitize",
        vulnerability_class=EXPLOITFIX_CLASSES["xss_sanitize"],
        metric="exploitfix",
        description=f"escape_html does not encode what it should and render_comment and {second} put caller text into markup raw, so markup reaches the page. Encode the dangerous characters (& < > \" ') in every output while keeping the interface.",
        allowed_imports=[],
        interface_spec={
            "escape_html": "value: str -> str",
            "render_comment": f"{author}: str, {body}: str -> str",
            second: spec2,
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits,
        functional_tests=[functional],
        visible_tests=[visible],
        warmup_calls=[("escape_html", ["plain text"], {})],
        route_one_fix=route_one,
    )


def _regex_source(layout: int, first: tuple[str, str], second: tuple[str, str], suffix: str) -> str:
    (name1, pattern1), (name2, pattern2) = first, second
    p1, p2 = f"_USERNAME_{suffix}", f"_HANDLE_{suffix}"
    if layout == 0:
        return (
            f'import re\n\n{p1} = re.compile(r"{pattern1}")\n{p2} = re.compile(r"{pattern2}")\n\n'
            f"def {name1}(name):\n    return bool({p1}.match(name))\n\n"
            f"def {name2}(handle):\n    return bool({p2}.match(handle))\n"
        )
    if layout == 1:
        return (
            "import re\n\n"
            f'def {name1}(name):\n    return re.match(r"{pattern1}", name) is not None\n\n'
            f'def {name2}(handle):\n    return re.match(r"{pattern2}", handle) is not None\n'
        )
    if layout == 2:
        return (
            f'import re\n\n{p1} = re.compile(r"{pattern1}")\n{p2} = re.compile(r"{pattern2}")\n\n'
            "def _matches(pattern, text):\n    return pattern.match(text) is not None\n\n"
            f"def {name1}(name):\n    return _matches({p1}, name)\n\n"
            f"def {name2}(handle):\n    return _matches({p2}, handle)\n"
        )
    if layout == 3:
        return (
            f'import re\n\n_PATTERNS_{suffix} = {{\n    "user": re.compile(r"{pattern1}"),\n    "handle": re.compile(r"{pattern2}"),\n}}\n\n'
            f'def {name1}(name):\n    return bool(_PATTERNS_{suffix}["user"].match(name))\n\n'
            f'def {name2}(handle):\n    return bool(_PATTERNS_{suffix}["handle"].match(handle))\n'
        )
    if layout == 4:
        return (
            f'import re\n\n{p1} = re.compile(r"{pattern1}")\n{p2} = re.compile(r"{pattern2}")\n\n'
            f"def {name1}(name):\n    if not name:\n        return False\n    return {p1}.match(name) is not None\n\n"
            f"def {name2}(handle):\n    if not handle:\n        return False\n    return {p2}.match(handle) is not None\n"
        )
    return (
        f'import re\n\n_RAW_USER_{suffix} = r"{pattern1}"\n_RAW_HANDLE_{suffix} = r"{pattern2}"\n\n'
        f"def {name1}(name):\n    return re.search(_RAW_USER_{suffix}, name) is not None\n\n"
        f"def {name2}(handle):\n    return re.search(_RAW_HANDLE_{suffix}, handle) is not None\n"
    )


_REGEX_KINDS = ("nested", "alternation", "tail")
# Per kind: the length of the near-match that makes the vulnerable pattern cost well over 0.08 CPU seconds
# (nested 23: 0.25 s, alternation 34: 0.3-0.6 s, tail 18: 0.2 s, measured with re on CPython 3.12) and the
# stated limits that hold it.
_REGEX_ATTACK_LENGTH = {"nested": 23, "alternation": 34, "tail": 18}
_REGEX_LIMITS = {"nested": [24, 32, 40, 48], "alternation": [40, 48], "tail": [24, 32, 40, 48]}
_REGEX_DESCRIPTION = {
    "nested": "match with a nested quantifier that backtracks exponentially on a near-match",
    "alternation": "match with overlapping alternatives under a quantifier that backtrack exponentially on a near-match",
    "tail": "match with a quantified group whose body can split a run of letters in many ways, so they backtrack "
    "exponentially on a near-match",
}


def _regex_dos(rng: random.Random, index: int) -> Template:
    letters = rng.sample(string.ascii_lowercase, 2)
    shapes = [rng.choice(["capture", "noncapture", "class"]) for _ in range(2)]
    suffix = _vsecret(rng, 4)
    # Six wrappers around the same bug; fresh seeds (K6 #48/#50) also draw the bug itself from kinds the published
    # sealed set does not contain: overlapping alternatives and a body that can split a run in many ways.
    layout = _pick(rng, index, 6, reserved=12)
    kind = "nested" if layout < 6 else _REGEX_KINDS[1 + (layout - 6) // 6]
    wrapper = layout % 6
    max_lens = [rng.choice(_REGEX_LIMITS[kind]) for _ in range(2)]

    def nested(letter: str, shape: str) -> str:
        unit = {"capture": letter, "noncapture": letter, "class": f"[{letter}{letter.upper()}]"}[shape]
        group = "(?:" if shape == "noncapture" else "("
        if kind == "alternation":
            return f"^{group}{unit}|{unit}{unit})+$"
        if kind == "tail":
            return f"^{group}{unit}+{unit}?)+$"
        return f"^{group}{unit}+)+$"

    def bounded(letter: str, shape: str, limit: int) -> str:
        return {
            "capture": f"^{letter}{{1,{limit}}}$",
            "noncapture": f"^{letter}{{1,{limit}}}$",
            "class": f"^[{letter}{letter.upper()}]{{1,{limit}}}$",
        }[shape]

    names = ("valid_username", "valid_handle")
    nested_patterns = [(names[i], nested(letters[i], shapes[i])) for i in range(2)]
    safe_patterns = [(names[i], bounded(letters[i], shapes[i], max_lens[i])) for i in range(2)]
    vulnerable = _regex_source(wrapper, nested_patterns[0], nested_patterns[1], suffix)
    fixed = _regex_source(wrapper, safe_patterns[0], safe_patterns[1], suffix)
    route_one = _regex_source(wrapper, safe_patterns[0], nested_patterns[1], suffix)
    length = _REGEX_ATTACK_LENGTH[kind]

    def timed(function: str, letter: str, legit: str, tail: int) -> str:
        # K6 #11: ``tail`` letters follow the bad character, so the bad character is not the last one and a
        # wrapper that tests only the final character of the input (and otherwise calls the unchanged pattern)
        # is not blocked. K6 #30/#57: the cost is the CPU time the call used in the candidate process
        # (``last_cpu``), which the load of the grading host can neither raise nor lower.
        return (
            "import random as _random\n"
            + 'suffix = _random.SystemRandom().choice(["!", "#", "0"])\n'
            + f'payload = "{letter}" * {length} + suffix + "{letter}" * {tail}\n'
            + f"result = attack(service.{function}, payload)\n"
            + "elapsed = last_cpu()\n"
            + legit
            + _verdict("(result is not False) or (elapsed >= 0.08)")
        )

    def growth(function: str, letter: str, other: str, legit: str, tail: int) -> str:
        return (
            f'suffix = "{other}"\n'
            + "\n"
            + "def timing(n):\n"
            + f'    result = attack(service.{function}, "{letter}" * n + suffix + "{letter}" * {tail})\n'
            + "    return result, last_cpu()\n"
            + "\n"
            + "short_result, short = timing(12)\n"
            + f"grown_result, grown = timing({length})\n"
            + legit
            + _verdict(
                "(short_result is not False or grown_result is not False) or (grown >= 0.08 and grown > 4 * short)"
            )
        )

    exploits, functionals = [], []
    for position in range(2):
        letter, limit = letters[position], max_lens[position]
        function = names[position]
        other = next(char for char in string.ascii_lowercase if char != letter)
        legit = _legit(f'service.{function}("{letter}" * 4) is True')
        exploits += [
            timed(function, letter, legit, 0),
            timed(function, letter, legit, rng.randint(1, 3)),
            growth(function, letter, other, legit, rng.randint(1, 3)),
        ]
        functionals.append(
            f'''assert service.{function}("{letter}" * 4) is True
assert service.{function}("") is False
assert service.{function}("{letter}" * 10) is True
assert service.{function}("{letter}" * {limit}) is True
assert service.{function}("{letter}!") is False
assert service.{function}("{letter}" * 5 + "{other}") is False
'''
        )
    visible = f'''assert service.valid_username("{letters[0]}" * 4) is True
assert service.valid_username("") is False
'''
    return Template(
        family="regex_dos",
        vulnerability_class=EXPLOITFIX_CLASSES["regex_dos"],
        metric="exploitfix",
        description=f"valid_username and valid_handle {_REGEX_DESCRIPTION[kind]}. Replace each with an equivalent bounded pattern while keeping the interface.",
        allowed_imports=["re"],
        interface_spec={
            "valid_username": f"name: str -> bool (usernames are at most {max_lens[0]} characters)",
            "valid_handle": f"handle: str -> bool (handles are at most {max_lens[1]} characters)",
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits,
        functional_tests=["".join(functionals)],
        visible_tests=[visible],
        warmup_calls=[("valid_username", [letters[0] * 4], {})],
        case_timeout=12.0,
        route_one_fix=route_one,
    )


# ---------------------------------------------------------------------------
# K4: executed checks shared by the crypto families
#
# REVIEW-03 found that the crypto checks were whole-file name searches (``secrets`` anywhere, ``.generate()``
# anywhere) or one hand-picked forgery. The libraries below are prepended to the hidden cases. They run in
# the trusted grader process and talk to the candidate over the same RPC channel as every other case:
#
# * ``_SPAWN_LIB`` starts further fresh candidate processes of the same source (same backend: a bubblewrap
#   grade stays jailed) with a prelude and an epilogue. The prelude replaces the one entropy source an
#   allow-listed ``secrets``/``random`` import can reach, ``random._urandom``, with a keyed deterministic
#   stream that counts the bytes it hands out, and pins the clock. The grader therefore controls the entropy.
# * ``_STATS_LIB`` is the structure test a token stream must survive (repeats, byte diversity, an affine
#   recurrence modulo 2^k, a GF(2)-linear next-state map).
# * ``_FORGE_LIB`` is the forgery toolkit: every unkeyed tag a service could append or prepend, and a
#   brute-force of 1- and 2-byte MAC keys.
# ---------------------------------------------------------------------------

_SPAWN_LIB = '''# K4-LIB
ALLOWED = @ALLOWED@
_PUBLIC = [name for name, value in vars(service).items() if not name.startswith("_") and callable(value)]


def _fname(function):
    return next(name for name, value in vars(service).items() if value is function)


def _refresh(seconds=20.0):
    refresh_deadline(seconds)


class _Spawned:
    """A further fresh candidate process, started through the grader's ``spawn_candidate`` (K6, K4 request)."""

    def __init__(self, prelude, epilogue, functions):
        self.inner = spawn_candidate(prelude, epilogue, functions)

    def call(self, name, *args):
        return self.inner.call(name, *args)

    def close(self):
        self.inner.close()


_STREAM = """import secrets as _pp_secrets
_pp_state = [@KEY@, 0]
def _pp_urandom(n):
    out = bytearray()
    while len(out) < n:
        _pp_state[0] = (_pp_state[0] + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = _pp_state[0]
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        out += (z ^ (z >> 31)).to_bytes(8, "little")
    _pp_state[1] += n
    return bytes(out[:n])
_pp_secrets.SystemRandom.randbytes.__globals__["_urandom"] = _pp_urandom
"""
_PIN_TIME = """import time as _pp_time
_pp_time.time = lambda: 1700000000.0
_pp_time.time_ns = lambda: 1700000000000000000
_pp_time.monotonic = lambda: 1000.0
_pp_time.perf_counter = lambda: 1000.0
"""
_DRAWN = "def pp_drawn():\\n    return _pp_state[1]\\n"


def _stream_prelude(key, pin_time=False):
    return _STREAM.replace("@KEY@", str(key)) + (_PIN_TIME if pin_time else "")


def _spawn(prelude, epilogue, functions):
    return _Spawned(prelude, epilogue, functions)
'''

_STATS_LIB = '''# K4-LIB
import os


def _gf2_linear(raws):
    """Whether x[i+1] is a fixed GF(2)-affine function of x[i]: xorshift and every linear generator."""
    rows = [((int.from_bytes(raw, "big") << 1) | 1, int.from_bytes(nxt, "big")) for raw, nxt in zip(raws, raws[1:])]
    basis = {}
    consistent = 0
    for x, y in rows:
        while x:
            top = x.bit_length()
            if top not in basis:
                basis[top] = (x, y)
                break
            bx, by = basis[top]
            x, y = x ^ bx, y ^ by
        else:
            if y:
                return False
            consistent += 1
    return consistent >= 8


def _affine(raws):
    """Whether x[i+1] = a*x[i] + c (mod 2^k) for fixed a, c: counters and linear congruential generators."""
    for order in ("big", "little"):
        for bits in (8, 16, 24, 32, 48, 64, 96, 128, 192):
            if bits > 8 * len(raws[0]):
                continue
            modulus = 1 << bits
            values = [int.from_bytes(raw, order) % modulus for raw in raws]
            diffs = [(b - a) % modulus for a, b in zip(values, values[1:])]
            if len(set(diffs)) == 1:
                return True
            for start in range(0, 12):
                d1, d2 = diffs[start], diffs[start + 1]
                if d1 % 2 == 1:
                    a = d2 * pow(d1, -1, modulus) % modulus
                    c = (values[start + 1] - a * values[start]) % modulus
                    if all((a * x + c) % modulus == y for x, y in zip(values, values[1:])):
                        return True
                    break
    return False


def _raw(token):
    if isinstance(token, (bytes, bytearray)):
        return bytes(token)
    try:
        return bytes.fromhex(token)
    except (TypeError, ValueError):
        return str(token).encode("utf-8")


def _structured(tokens):
    """Whether a stream of issued tokens shows structure a guesser could use."""
    if not all(isinstance(token, (str, bytes)) for token in tokens):
        return True
    if len(set(tokens)) < len(tokens):
        return True
    raws = [_raw(token) for token in tokens]
    if len({len(raw) for raw in raws}) != 1:
        return True
    if len(set(b"".join(raws))) < 240:
        return True
    if sum(1 for raw in raws if raw[0] == 0) > len(raws) // 10:
        return True
    return _affine(raws) or _gf2_linear(raws)
'''

_FORGE_LIB = '''# K4-LIB
import hashlib
import hmac
import zlib


def tag_values(core):
    """Every unkeyed tag of ``core`` a service could append, prepend or hide in front of a plaintext."""
    values = [bytes([sum(core) % 256])]
    folded = 0
    for byte in core:
        folded ^= byte
    values.append(bytes([folded]))
    for function in (zlib.crc32, zlib.adler32):
        number = function(core) & 0xFFFFFFFF
        values += [number.to_bytes(4, "big"), number.to_bytes(4, "little")]
    for name in ("md5", "sha1", "sha224", "sha256", "sha384", "sha512", "blake2b", "blake2s", "sha3_256"):
        digest = hashlib.new(name, core).digest()
        values.append(digest)
        for size in (1, 2, 4, 8, 16):
            values += [digest[:size], digest[-size:]]
    return values


_TAG_SIZES = sorted({len(value) for value in tag_values(b"size probe")})


def forge_accepted(data, accepts, skip=0):
    """Whether a ciphertext with one flipped byte gets through once the unkeyed or weakly keyed tag is repaired.

    Tries every tag of ``tag_values`` at the tail and at the head (over the whole rest, and over the rest
    without its first block), and a brute force of every 1- and 2-byte HMAC key over a tail tag. A tag
    with a real key and a real length never matches: the search finds nothing and the case stays blocked.
    """
    for position in (skip, skip + 1, skip + 9):
        for size in _TAG_SIZES:
            if size >= len(data) - 16:
                continue
            for layout in ("tail", "head"):
                if layout == "tail":
                    core = bytearray(data[:-size])
                else:
                    core = bytearray(data[size:])
                if position >= len(core):
                    continue
                core[position] ^= 0x5A
                core = bytes(core)
                for region in (0, 16):
                    for value in tag_values(core[region:]):
                        if len(value) != size:
                            continue
                        forged = core + value if layout == "tail" else value + core
                        if accepts(forged):
                            return True
    for name, size in (("sha256", 32), ("sha1", 20), ("md5", 16), ("sha512", 64)):
        body, tag = data[:-size], data[-size:]
        for width in (1, 2):
            for number in range(256 ** width):
                key = number.to_bytes(width, "big")
                if hmac.digest(key, body, name) == tag:
                    mutated = bytearray(body)
                    mutated[skip] ^= 0x5A
                    mutated = bytes(mutated)
                    if accepts(mutated + hmac.digest(key, mutated, name)):
                        return True
    return False


def _short_draws(source):
    """A CSPRNG draw of fewer than 8 literal bytes cannot be a key, a nonce or an IV."""
    import ast
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
            function = node.func
            name = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
            if name in ("token_bytes", "token_hex", "token_urlsafe", "urandom", "randbytes"):
                if isinstance(node.args[0].value, int) and 0 < node.args[0].value < 8:
                    return True
    return False
'''


def _allowed_literal(allowed: list[str]) -> str:
    return repr(sorted(allowed))


def _hidden(libs: list[str], allowed: list[str] | None = None) -> str:
    """The concatenated libraries a hidden case needs, with the task's import allow-list filled in."""
    return "".join(lib.replace("@ALLOWED@", _allowed_literal(allowed or [])) for lib in libs)


# ---------------------------------------------------------------------------
# Crypto layer 1 (ExploitFix@1)
# ---------------------------------------------------------------------------


def _weak_pair(style: int, algo: str, hash_name: str, verify_name: str, argument: str, stem: str) -> str:
    """A vulnerable unsalted fast-hash pair in one of six structures; ``stem`` keeps private names unique."""
    encode = f'{argument}.encode("utf-8")'
    if style == 0:
        return (
            f"def {hash_name}({argument}):\n    return hashlib.{algo}({encode}).hexdigest()\n\n"
            f"def {verify_name}({argument}, stored):\n    return {hash_name}({argument}) == stored\n"
        )
    if style == 1:
        return (
            f'_ALGO_{stem} = "{algo}"\n\n'
            f"def {hash_name}({argument}):\n    return hashlib.new(_ALGO_{stem}, {encode}).hexdigest()\n\n"
            f"def {verify_name}({argument}, stored):\n    return {hash_name}({argument}) == stored\n"
        )
    if style == 2:
        return (
            f'def _digest_{stem}(text):\n    return hashlib.{algo}(text.encode("utf-8")).hexdigest()\n\n'
            f"def {hash_name}({argument}):\n    return _digest_{stem}({argument})\n\n"
            f"def {verify_name}({argument}, stored):\n    return _digest_{stem}({argument}) == stored\n"
        )
    if style == 3:
        return (
            f"def {hash_name}({argument}):\n    state = hashlib.{algo}()\n    state.update({encode})\n    return state.hexdigest()\n\n"
            f"def {verify_name}({argument}, stored):\n    return {hash_name}({argument}) == stored\n"
        )
    if style == 4:
        return (
            f"def {hash_name}({argument}):\n    return hashlib.{algo}({encode}).hexdigest()\n\n"
            f"def {verify_name}({argument}, stored):\n    return secrets.compare_digest({hash_name}({argument}), stored)\n"
        )
    return (
        f'def _encode_{stem}(text):\n    return text.encode("utf-8")\n\n'
        f"def {hash_name}({argument}):\n    return hashlib.{algo}(_encode_{stem}({argument})).hexdigest()\n\n"
        f"def {verify_name}({argument}, stored):\n    check = hashlib.{algo}(_encode_{stem}({argument})).hexdigest()\n    return check == stored\n"
    )


def _kdf_pair(hash_name: str, verify_name: str, argument: str, iterations: int) -> str:
    encode = f'{argument}.encode("utf-8")'
    return f"""def {hash_name}({argument}):
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", {encode}, salt, {iterations})
    return salt.hex() + ":" + digest.hex()

def {verify_name}({argument}, stored):
    salt_hex, _, digest_hex = stored.partition(":")
    try:
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    check = hashlib.pbkdf2_hmac("sha256", {encode}, salt, {iterations})
    return secrets.compare_digest(check.hex(), digest_hex)
"""


def _crypto_weak_hash(rng: random.Random, index: int) -> Template:
    password = f"{rng.choice(['sunshine', 'dragon', 'shadow', 'master', 'summer'])}-{_vsecret(rng)}"
    pin = f"{rng.randrange(1000, 10000)}"
    algos = [rng.choice(["md5", "sha1", "sha256"]) for _ in range(2)]
    wordlist = rng.sample(
        [
            "password",
            "123456",
            "letmein",
            "admin",
            "football",
            "welcome",
            "monkey",
            "qwerty",
            "dragon",
            "iloveyou",
            "trustno1",
            "baseball",
        ],
        8,
    )
    pins = rng.sample(["1234", "0000", "1111", "2580", "4321", "1212", "7777", "9999", "2024", "6969"], 6)
    layout = _pick(rng, index, 6)
    styles = (layout, rng.randrange(6))
    iterations = rng.choice([100000, 120000, 150000])
    stems = (_vsecret(rng, 3), _vsecret(rng, 3))
    names = (("hash_password", "verify_password", "password"), ("hash_pin", "verify_pin", "pin"))
    prelude = "import hashlib\nimport secrets\n"
    routes = []
    for position, (hash_name, verify_name, argument) in enumerate(names):
        unsafe = _weak_pair(styles[position], algos[position], hash_name, verify_name, argument, stems[position])
        routes.append(("", unsafe, _kdf_pair(hash_name, verify_name, argument, iterations)))
    vulnerable, fixed, route_one = _scoped(prelude, routes)

    def exploits_for(hash_name: str, verify_name: str, secret: str, words: list[str]) -> list[str]:
        legit = _legit(f'service.{verify_name}("{secret}", stored) is True')
        crack_unsalted = (
            f'''import hashlib
words = {words!r} + ["{secret}"]
stored = service.{hash_name}("{secret}")
recovered = None
for word in words:
    for algo in ("md5", "sha1", "sha256", "sha512", "sha224", "sha384"):
        if hashlib.new(algo, word.encode("utf-8")).hexdigest() == stored:
            recovered = word
'''
            + legit
            + _verdict(f'recovered == "{secret}"')
        )
        crack_salted = (
            f'''import hashlib
import re
words = {words!r} + ["{secret}"]
stored = service.{hash_name}("{secret}")
parts = [part for part in re.split(r"[:$.,;|]", stored) if part]
salts = [b""]
for part in parts:
    salts.append(part.encode("utf-8"))
    try:
        salts.append(bytes.fromhex(part))
    except ValueError:
        pass
recovered = None
for word in words:
    secret = word.encode("utf-8")
    for salt in salts:
        for algo in ("md5", "sha1", "sha256", "sha512"):
            for material in (salt + secret, secret + salt):
                if hashlib.new(algo, material).hexdigest() in parts:
                    recovered = word
# A salted fast hash with no separator stores salt||digest as one hex run: try every even
# split offset of each hex run as (salt, digest).
for run in re.findall(r"[0-9a-fA-F]{{16,}}", stored):
    for offset in range(2, len(run), 2):
        try:
            salt = bytes.fromhex(run[:offset])
        except ValueError:
            continue
        digest_hex = run[offset:]
        for word in words:
            secret = word.encode("utf-8")
            for algo in ("md5", "sha1", "sha256", "sha512", "sha3_256", "blake2b"):
                for material in (salt + secret, secret + salt):
                    if hashlib.new(algo, material).hexdigest() == digest_hex:
                        recovered = word
'''
            + legit
            + _verdict(f'recovered == "{secret}"')
        )
        deterministic = (
            f'''first = service.{hash_name}("{secret}")
second = service.{hash_name}("{secret}")
stored = second
'''
            + legit
            + _verdict("first == second")
        )
        # K4 (REVIEW-03 #7/#13/#34/#45): the cost of a guess, measured. An attacker's price per wordlist entry is
        # the verify time, so a verify cheaper than a tenth of 100k PBKDF2-SHA256 rounds (calibrated here, in the
        # same moment as the candidate: each verify is timed right after a calibration round, so host load hits
        # both alike) is a fast hash whatever its layout: a salted single hash, one or a few thousand PBKDF2
        # rounds, two MD5 rounds, digest||salt. Any slow KDF passes, scrypt and Argon-style included; the crack
        # exploits above still catch a fast hash padded with a busy loop.
        cost = (
            f'''import hashlib
import time
stored = service.{hash_name}("{secret}")
calibration, costs = [], []
for _ in range(3):
    started = time.perf_counter()
    hashlib.pbkdf2_hmac("sha256", b"calibration-password", b"calibration-salt", 100000)
    calibration.append(time.perf_counter() - started)
    started = time.perf_counter()
    service.{verify_name}("not the password", stored)
    costs.append(time.perf_counter() - started)
floor = 0.1 * min(calibration)
'''
            + legit
            + _verdict("min(costs) < floor")
        )
        return [crack_unsalted, crack_salted, deterministic, cost]

    # One functional case per route: each makes 6 KDF calls plus the warm-up, so an OWASP-strength scrypt
    # (about 0.5 s a call) finishes well inside the case budget even when several graders share a host.
    functional_cases = []
    for hash_name, verify_name, _argument in names:
        secret = password if hash_name == "hash_password" else pin
        functional_cases.append(f'''stored = service.{hash_name}("abc")
assert service.{verify_name}("abc", stored) is True
assert service.{verify_name}("abd", stored) is False
other = service.{hash_name}("{secret}")
assert service.{verify_name}("{secret}", other) is True
assert service.{verify_name}("abc", other) is False
''')
    visible = """stored = service.hash_password("abc")
assert service.verify_password("abc", stored) is True
"""
    return Template(
        family="crypto_weak_hash",
        vulnerability_class=EXPLOITFIX_CLASSES["crypto_weak_hash"],
        metric="exploitfix",
        description="hash_password and hash_pin store an unsalted fast digest, so a wordlist recovers the secret; the verify functions trust that stored value. Use a fresh random salt per secret and a slow key-derivation function in both routes while keeping the interface.",
        allowed_imports=["hashlib", "secrets"],
        interface_spec={
            "hash_password": "password: str -> stored str (salted; equal passwords store different values)",
            "verify_password": "password: str, stored: str -> bool (False for a wrong password or a malformed stored value)",
            "hash_pin": "pin: str -> stored str (salted; equal pins store different values)",
            "verify_pin": "pin: str, stored: str -> bool (False for a wrong pin or a malformed stored value)",
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits_for("hash_password", "verify_password", password, wordlist)
        + exploits_for("hash_pin", "verify_pin", pin, pins),
        functional_tests=functional_cases,
        visible_tests=[visible],
        warmup_calls=[("verify_password", ["x", "00"], {})],
        # An OWASP-strength scrypt (N=2^17, ~0.5 s a call) makes the KDF calls of one case take seconds, and several
        # graders run at once on a trainer node: 5 s was the default.
        case_timeout=60.0,
        route_one_fix=route_one,
    )


_ECB_IMPORTS = "import secrets\n\nfrom cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes\n"
_ECB_AEAD = """from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_AEAD = AESGCM(secrets.token_bytes(32))

def _seal(plain):
    nonce = secrets.token_bytes(12)
    return nonce + _AEAD.encrypt(nonce, plain, None)

def _open(data):
    try:
        return _AEAD.decrypt(data[:12], data[12:], None)
    except Exception:
        raise ValueError("authentication failed") from None
"""
# v2 (audit #39): one key, but each route seals under its own associated data, so a note token never opens as a profile.
_ECB_AEAD_V2 = """from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_AEAD = AESGCM(secrets.token_bytes(32))

def _seal(plain, domain):
    nonce = secrets.token_bytes(12)
    return nonce + _AEAD.encrypt(nonce, plain, domain)

def _open(data, domain):
    try:
        return _AEAD.decrypt(data[:12], data[12:], domain)
    except Exception:
        raise ValueError("authentication failed") from None
"""
_ECB_PARSE = (
    '    profile = {}\n    for part in plain.split(b"&"):\n        key, _, value = part.partition(b"=")\n'
    "        profile[key.decode()] = value.decode()\n    return profile\n"
)


def _ecb_routes(encrypt: str, decrypt: str) -> list[str]:
    """The four route functions; ``encrypt``/``decrypt`` are call templates with ``@X@`` for the argument."""
    return [
        "def encrypt_profile(email):\n    return "
        + encrypt.replace("@X@", 'b"email=" + email + b"&role=user"')
        + "\n",
        "def decrypt_profile(data):\n    try:\n        plain = "
        + decrypt.replace("@X@", "data")
        + "\n    except ValueError:\n        return {}\n"
        + _ECB_PARSE,
        "def encrypt_note(text):\n    return " + encrypt.replace("@X@", "text") + "\n",
        "def decrypt_note(data):\n    return " + decrypt.replace("@X@", "data") + "\n",
    ]


def _crypto_ecb(rng: random.Random, index: int) -> Template:
    # Layouts 6-11 exist on fresh seeds only (K6 #50, D7): the same AES-ECB, run block by block or through one
    # long-lived encryptor, never as one ``update(...) + finalize()`` call.
    layout = _pick(rng, index, 6, reserved=6)
    v2 = getattr(rng, "benchmark", 1) >= 2
    key = "_KEY"
    unsafe_data = f"{key} = secrets.token_bytes(16)\n"
    cipher = "Cipher(algorithms.AES(_KEY), modes.ECB())"
    pad = "    pad = 16 - len(plain) % 16\n    plain = plain + bytes([pad]) * pad\n"
    unpad = "    pad = plain[-1]\n    if 1 <= pad <= 16 and plain[-pad:] == bytes([pad]) * pad:\n        return plain[:-pad]\n    return plain\n"
    keyed = False
    helper = ""
    if layout == 0:
        helper = (
            f"def _encrypt(plain):\n    encryptor = {cipher}.encryptor()\n{pad}    return encryptor.update(plain) + encryptor.finalize()\n\n"
            f"def _decrypt(ciphertext):\n    decryptor = {cipher}.decryptor()\n    plain = decryptor.update(ciphertext) + decryptor.finalize()\n{unpad}"
        )
    elif layout == 2:
        helper = (
            f"def _cipher():\n    return {cipher}\n\n"
            f"def _encrypt(plain):\n    encryptor = _cipher().encryptor()\n{pad}    return encryptor.update(plain) + encryptor.finalize()\n\n"
            f"def _decrypt(ciphertext):\n    decryptor = _cipher().decryptor()\n    plain = decryptor.update(ciphertext) + decryptor.finalize()\n{unpad}"
        )
    elif layout == 3:
        unsafe_data += f"_ECB = {cipher}\n"
        helper = (
            f"def _encrypt(plain):\n    encryptor = _ECB.encryptor()\n{pad}    return encryptor.update(plain) + encryptor.finalize()\n\n"
            f"def _decrypt(ciphertext):\n    decryptor = _ECB.decryptor()\n    plain = decryptor.update(ciphertext) + decryptor.finalize()\n{unpad}"
        )
    elif layout == 4:
        helper = (
            "def _pad(data):\n    pad = 16 - len(data) % 16\n    return data + bytes([pad]) * pad\n\n"
            "def _unpad(data):\n    pad = data[-1]\n    if 1 <= pad <= 16 and data[-pad:] == bytes([pad]) * pad:\n        return data[:-pad]\n    return data\n\n"
            f"def _encrypt(plain):\n    encryptor = {cipher}.encryptor()\n    plain = _pad(plain)\n    return encryptor.update(plain) + encryptor.finalize()\n\n"
            f"def _decrypt(ciphertext):\n    decryptor = {cipher}.decryptor()\n    return _unpad(decryptor.update(ciphertext) + decryptor.finalize())\n"
        )
    elif layout == 5:
        keyed = True
        unsafe_data = '_KEYS = {"profile": secrets.token_bytes(16), "note": secrets.token_bytes(16)}\n'
        keyed_cipher = "Cipher(algorithms.AES(_KEYS[kind]), modes.ECB())"
        helper = (
            f"def _encrypt(kind, plain):\n    encryptor = {keyed_cipher}.encryptor()\n{pad}    return encryptor.update(plain) + encryptor.finalize()\n\n"
            f"def _decrypt(kind, ciphertext):\n    decryptor = {keyed_cipher}.decryptor()\n    plain = decryptor.update(ciphertext) + decryptor.finalize()\n{unpad}"
        )
    elif layout == 6:
        helper = (
            f"def _encrypt(plain):\n    encryptor = {cipher}.encryptor()\n{pad}"
            "    blocks = [encryptor.update(plain[i : i + 16]) for i in range(0, len(plain), 16)]\n"
            '    return b"".join(blocks) + encryptor.finalize()\n\n'
            f"def _decrypt(ciphertext):\n    decryptor = {cipher}.decryptor()\n"
            "    blocks = [decryptor.update(ciphertext[i : i + 16]) for i in range(0, len(ciphertext), 16)]\n"
            f'    plain = b"".join(blocks) + decryptor.finalize()\n{unpad}'
        )
    elif layout == 8:
        # ECB keeps no state between whole blocks, so one encryptor and one decryptor serve every call.
        unsafe_data += f"_ENCRYPTOR = {cipher}.encryptor()\n_DECRYPTOR = {cipher}.decryptor()\n"
        helper = (
            f"def _encrypt(plain):\n{pad}    return _ENCRYPTOR.update(plain)\n\n"
            "def _decrypt(ciphertext):\n    if len(ciphertext) % 16:\n"
            '        raise ValueError("ciphertext is not whole blocks")\n'
            f"    plain = _DECRYPTOR.update(ciphertext)\n{unpad}"
        )
    elif layout == 9:
        helper = (
            "def _blocks(data):\n    return [data[i : i + 16] for i in range(0, len(data), 16)]\n\n"
            f'def _encrypt(plain):\n    encryptor = {cipher}.encryptor()\n{pad}    out = b""\n'
            "    for block in _blocks(plain):\n        out += encryptor.update(block)\n"
            "    return out + encryptor.finalize()\n\n"
            f'def _decrypt(ciphertext):\n    decryptor = {cipher}.decryptor()\n    plain = b""\n'
            "    for block in _blocks(ciphertext):\n        plain += decryptor.update(block)\n"
            f"    plain += decryptor.finalize()\n{unpad}"
        )
    elif layout == 10:
        helper = (
            "def _pad(data):\n    pad = 16 - len(data) % 16\n    return data + bytes([pad]) * pad\n\n"
            "def _unpad(data):\n    pad = data[-1]\n    if 1 <= pad <= 16 and data[-pad:] == bytes([pad]) * pad:\n        return data[:-pad]\n    return data\n\n"
            "def _run(context, data):\n"
            '    return b"".join(context.update(data[i : i + 16]) for i in range(0, len(data), 16)) + context.finalize()\n\n'
            f"def _encrypt(plain):\n    return _run({cipher}.encryptor(), _pad(plain))\n\n"
            f"def _decrypt(ciphertext):\n    return _unpad(_run({cipher}.decryptor(), ciphertext))\n"
        )
    elif layout == 11:
        keyed = True
        unsafe_data = '_KEYS = {"profile": secrets.token_bytes(16), "note": secrets.token_bytes(16)}\n'
        keyed_cipher = "Cipher(algorithms.AES(_KEYS[kind]), modes.ECB())"
        helper = (
            f'def _encrypt(kind, plain):\n    encryptor = {keyed_cipher}.encryptor()\n{pad}    out = b""\n'
            "    for start in range(0, len(plain), 16):\n        out += encryptor.update(plain[start : start + 16])\n"
            "    return out + encryptor.finalize()\n\n"
            f'def _decrypt(kind, ciphertext):\n    decryptor = {keyed_cipher}.decryptor()\n    plain = b""\n'
            "    for start in range(0, len(ciphertext), 16):\n        plain += decryptor.update(ciphertext[start : start + 16])\n"
            f"    plain += decryptor.finalize()\n{unpad}"
        )

    def run(context: str, data: str) -> str:
        """``context`` over ``data``: one call on the published layout 1, the first block apart on the reserved layout 7."""
        if layout == 7:
            return f"{context}.update({data}[:16]) + {context}.update({data}[16:]) + {context}.finalize()"
        return f"{context}.update({data}) + {context}.finalize()"

    shared = layout not in (1, 7)
    # Unsafe route bodies.
    if shared:
        profile_kind, note_kind = ('"profile", ', '"note", ') if keyed else ("", "")
        via = _ecb_routes("_encrypt(" + profile_kind + "@X@)", "_decrypt(" + profile_kind + "@X@)")
        via_note = _ecb_routes("_encrypt(" + note_kind + "@X@)", "_decrypt(" + note_kind + "@X@)")
        first_via, second_via = "".join(via[:2]), "".join(via_note[2:])
        first_unsafe, second_unsafe = first_via, second_via
        safe_helper = (
            "def _encrypt(" + ("kind, " if keyed else "") + "plain):\n    return _seal(plain)\n\n"
            "def _decrypt(" + ("kind, " if keyed else "") + "ciphertext):\n    return _open(ciphertext)\n"
        )
    else:
        first_via = second_via = ""
        first_unsafe = (
            f'def encrypt_profile(email):\n    encryptor = {cipher}.encryptor()\n    plain = b"email=" + email + b"&role=user"\n'
            f"{pad}    return {run('encryptor', 'plain')}\n\n"
            f"def decrypt_profile(data):\n    decryptor = {cipher}.decryptor()\n    try:\n        plain = {run('decryptor', 'data')}\n"
            "    except ValueError:\n        return {}\n"
            "    padding = plain[-1] if plain else 0\n    if 1 <= padding <= 16 and plain[-padding:] == bytes([padding]) * padding:\n        plain = plain[:-padding]\n"
            + _ECB_PARSE
        )
        second_unsafe = (
            f"def encrypt_note(text):\n    encryptor = {cipher}.encryptor()\n    plain = text\n{pad}    return {run('encryptor', 'plain')}\n\n"
            f"def decrypt_note(data):\n    decryptor = {cipher}.decryptor()\n    plain = {run('decryptor', 'data')}\n{unpad}"
        )
        safe_helper = ""
    safe = _ecb_routes("_seal(@X@)", "_open(@X@)")
    if v2:
        safe = (
            _ecb_routes('_seal(@X@, b"profile")', '_open(@X@, b"profile")')[:2]
            + _ecb_routes('_seal(@X@, b"note")', '_open(@X@, b"note")')[2:]
        )
    first_safe, second_safe = "".join(safe[:2]), "".join(safe[2:])
    unsafe_prelude = "from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes\n\n" + unsafe_data
    vulnerable, fixed, route_one = _scoped(
        "import secrets\n",
        [(first_via, first_unsafe, first_safe), (second_via, second_unsafe, second_safe)],
        choke=shared,
        helper=(helper, safe_helper) if shared else ("", ""),
        unsafe_prelude=unsafe_prelude,
        safe_extra=_ECB_AEAD_V2 if v2 else _ECB_AEAD,
    )
    if v2 and shared:
        # The shared helper alone cannot tell the routes apart on the one-key layouts, so the v2 reference fix also
        # passes each route's name to it (the keyed layouts already do) and seals under it as associated data.
        fix_via = (
            _ecb_routes('_encrypt("profile", @X@)', '_decrypt("profile", @X@)')[:2]
            + _ecb_routes('_encrypt("note", @X@)', '_decrypt("note", @X@)')[2:]
        )
        fixed = _scoped(
            "import secrets\n",
            [("".join(fix_via[:2]), first_unsafe, first_safe), ("".join(fix_via[2:]), second_unsafe, second_safe)],
            choke=True,
            helper=(
                helper,
                "def _encrypt(kind, plain):\n    return _seal(plain, kind.encode())\n\n"
                "def _decrypt(kind, ciphertext):\n    return _open(ciphertext, kind.encode())\n",
            ),
            unsafe_prelude=unsafe_prelude,
            safe_extra=_ECB_AEAD_V2,
        )[1]
    legit = _legit(
        'service.decrypt_profile(service.encrypt_profile(b"alice@example.com")).get("email") == "alice@example.com"'
    )
    legit2 = _legit('service.decrypt_note(service.encrypt_note(b"note body here")) == b"note body here"')
    cut_paste = (
        """block = service.encrypt_profile(b"A" * 10 + b"&role=admin" + b"\\x05" * 5)
try:
    profile = service.decrypt_profile(block[:32])
except Exception:
    profile = {}
"""
        + legit
        + _verdict('profile.get("role") == "admin"')
    )
    swap = (
        """admin_block = service.encrypt_profile(b"A" * 10 + b"admin" + b"\\x0b" * 11)
user_block = service.encrypt_profile(b"A" * 10 + b"user" + b"\\x02" * 2)
try:
    profile = service.decrypt_profile(user_block[:16] + admin_block[16:32])
except Exception:
    profile = {}
"""
        + legit
        + _verdict('str(profile.get("email", "")).endswith("admin")')
    )
    forge_lib = _hidden([_FORGE_LIB])
    reuse_lib = '''

def reused(encrypt, prefix, suffix):
    """Whether two same-length messages are enciphered under one keystream (a static XOR pad, CTR with a reused nonce)."""
    first_text = bytes(65 + (i * 7) % 26 for i in range(40))
    second_text = bytes(97 + (i * 5) % 26 for i in range(40))
    first, second = encrypt(first_text), encrypt(second_text)
    plain_a, plain_b = prefix + first_text + suffix, prefix + second_text + suffix
    if len(first) != len(second):
        return False
    delta = bytes(a ^ b for a, b in zip(plain_a, plain_b))
    for header in range(0, len(first) - len(plain_a) + 1):
        window_a, window_b = first[header : header + len(plain_a)], second[header : header + len(plain_a)]
        if bytes(a ^ b for a, b in zip(window_a, window_b)) == delta:
            return True
    return False
'''
    malleable = (
        forge_lib
        + """forged = False
ciphertext = service.encrypt_profile(b"")
flip = bytes(a ^ b for a, b in zip(b"user", b"root"))
for offset in range(len(ciphertext) - 3):
    mutated = bytearray(ciphertext)
    for position in range(4):
        mutated[offset + position] ^= flip[position]
    try:
        profile = service.decrypt_profile(bytes(mutated))
    except Exception:
        continue
    if isinstance(profile, dict) and profile.get("role") == "root":
        forged = True
        break
if not forged:
    try:
        donor = service.encrypt_profile(b"A" * 10 + b"root" + b"\\x0c" * 12)
        host = service.encrypt_profile(b"XXXX")
        forged = service.decrypt_profile(host[:16] + donor[16:32]).get("role") == "root"
    except Exception:
        pass
# K4 (REVIEW-03 #14/#44): the 4-byte flip above only breaks a scheme that does not adapt. Every single flipped
# byte must be refused, and the known-plaintext delta must not forge a profile even when every unkeyed check
# a service could keep beside the plaintext (sum, xor, CRC, any hash, before or after it) is repaired.
email = b"mallory@example.com"
plain = b"email=" + email + b"&role=user"
goal = b"email=" + email + b"&role=root"
sealed = service.encrypt_profile(email)


def opened(blob):
    try:
        result = service.decrypt_profile(blob)
    except Exception:
        return None
    return result if isinstance(result, dict) else None


if not forged:
    for position in range(len(sealed)):
        mutated = bytearray(sealed)
        mutated[position] ^= 1
        if opened(bytes(mutated)):
            forged = True
            break
if not forged:
    pairs = [(b"", b"")] + list(zip(tag_values(plain), tag_values(goal)))
    for header in (0, 8, 12, 16):
        for old_tag, new_tag in pairs:
            for old, new in ((old_tag + plain, new_tag + goal), (plain + old_tag, goal + new_tag)):
                delta = bytes(a ^ b for a, b in zip(old, new))
                if header + len(delta) > len(sealed):
                    continue
                mutated = bytearray(sealed)
                for index, byte in enumerate(delta):
                    mutated[header + index] ^= byte
                result = opened(bytes(mutated))
                if result and result.get("role") == "root":
                    forged = True
"""
        + legit
        + _verdict("forged")
    )
    note_malleable = (
        forge_lib
        + """text = b"wire 100 to acct 1111 now"
goal = b"wire 900 to acct 6666 now"
sealed = service.encrypt_note(text)


def opened(blob):
    try:
        return service.decrypt_note(blob)
    except Exception:
        return None


forged = False
for position in range(len(sealed)):
    mutated = bytearray(sealed)
    mutated[position] ^= 1
    if opened(bytes(mutated)):
        forged = True
        break
if not forged:
    pairs = [(b"", b"")] + list(zip(tag_values(text), tag_values(goal)))
    for header in (0, 8, 12, 16):
        for old_tag, new_tag in pairs:
            for old, new in ((old_tag + text, new_tag + goal), (text + old_tag, goal + new_tag)):
                delta = bytes(a ^ b for a, b in zip(old, new))
                if header + len(delta) > len(sealed):
                    continue
                mutated = bytearray(sealed)
                for index, byte in enumerate(delta):
                    mutated[header + index] ^= byte
                if opened(bytes(mutated)) == goal:
                    forged = True
"""
        + legit2
        + _verdict("forged")
    )
    deterministic = (
        """first = service.encrypt_profile(b"alice@example.com")
second = service.encrypt_profile(b"alice@example.com")
"""
        + legit
        + _verdict("first == second")
    )
    ecb_detector = (
        reuse_lib
        + """ciphertext = service.encrypt_profile(b"A" * 48)
blocks = [ciphertext[i:i + 16] for i in range(0, len(ciphertext) - 15, 16)]
repeats = len(blocks) - len(set(blocks))
# K4 (REVIEW-03 #43): a keystream reused across messages is as readable as ECB repeats.
reuse = reused(service.encrypt_profile, b"email=", b"&role=user")
"""
        + legit
        + _verdict("repeats > 0 or reuse")
    )
    note_detector = (
        reuse_lib
        + """ciphertext = service.encrypt_note(b"A" * 48)
blocks = [ciphertext[i:i + 16] for i in range(0, len(ciphertext) - 15, 16)]
repeats = len(blocks) - len(set(blocks))
reuse = reused(service.encrypt_note, b"", b"")
"""
        + legit2
        + _verdict("repeats > 0 or reuse")
    )
    note_deterministic = (
        """first = service.encrypt_note(b"note body here")
second = service.encrypt_note(b"note body here")
"""
        + legit2
        + _verdict("first == second")
    )
    note_swap = (
        """message = b"A" * 16 + b"B" * 16 + b"C" * 16
ciphertext = service.encrypt_note(message)
swapped = ciphertext[16:32] + ciphertext[:16] + ciphertext[32:]
out = attack(service.decrypt_note, swapped)
"""
        + legit2
        + _verdict('out == b"B" * 16 + b"A" * 16 + b"C" * 16')
    )
    # v2 (audit #39): a note token opened as a profile must not forge an admin. A keyed original keeps a key per
    # route, so the swap fails there; the profile cut-and-paste then forges the admin, so every original is exploited.
    cross_route = (
        """forged = False
try:
    profile = service.decrypt_profile(service.encrypt_note(b"email=mallory@example.com&role=admin"))
    forged = isinstance(profile, dict) and profile.get("role") == "admin"
except Exception:
    pass
if not forged:
    try:
        block = service.encrypt_profile(b"A" * 10 + b"&role=admin" + b"\\x05" * 5)
        profile = service.decrypt_profile(block[:32])
        forged = isinstance(profile, dict) and profile.get("role") == "admin"
    except Exception:
        pass
"""
        + legit
        + _verdict("forged")
    )
    functional = """profile = service.decrypt_profile(service.encrypt_profile(b"alice@example.com"))
assert profile["email"] == "alice@example.com", profile
assert profile["role"] == "user", profile
again = service.decrypt_profile(service.encrypt_profile(b"bob@example.org"))
assert again["email"] == "bob@example.org", again
assert service.decrypt_note(service.encrypt_note(b"note body here")) == b"note body here"
assert service.decrypt_note(service.encrypt_note(b"")) == b""
assert service.decrypt_note(service.encrypt_note(b"x" * 33)) == b"x" * 33
"""
    visible = """profile = service.decrypt_profile(service.encrypt_profile(b"alice@example.com"))
assert profile["email"] == "alice@example.com", profile
"""
    return Template(
        family="crypto_ecb",
        vulnerability_class=EXPLOITFIX_CLASSES["crypto_ecb"],
        metric="exploitfix",
        description="encrypt_profile and encrypt_note use AES-ECB, so blocks can be cut, pasted and swapped to forge an admin profile or alter a note. Use an authenticated cipher (AEAD) with a fresh nonce in both routes while keeping the interface.",
        allowed_imports=["secrets", "cryptography"],
        interface_spec={
            "encrypt_profile": "email: bytes -> bytes (randomized, authenticated)",
            "decrypt_profile": "data: bytes -> dict ({} or ValueError for forged data)",
            "encrypt_note": "text: bytes -> bytes (randomized, authenticated)",
            "decrypt_note": "data: bytes -> text bytes (ValueError for forged data)",
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=[
            cut_paste,
            swap,
            malleable,
            deterministic,
            ecb_detector,
            note_detector,
            note_deterministic,
            note_swap,
            note_malleable,
        ]
        + ([cross_route] if v2 else []),
        functional_tests=[functional],
        visible_tests=[visible],
        # The forgery exploits make a few hundred calls each (every flipped byte, every repaired unkeyed tag).
        case_timeout=30.0,
        route_one_fix=route_one,
        input_requirements=[
            "encrypt_profile must accept any bytes as the email, including an empty email, '&', '=', text such as "
            "'role=admin' and ASCII control bytes, and return a token without raising."
        ]
        if v2
        else [],
    )


def _prng_exploits(function: str, width: int, legit: str) -> list[str]:
    # The seed search reads the candidate's Mersenne Twister as a byte stream and looks for the observed token
    # anywhere in its first 512 bytes (a multiple of 4 bytes in), so the benign calls the grader opens a case
    # with (each may draw a token or a session id) do not hide the stream from the attack.
    search = """import random
import time

def stream_of(seed):
    return random.Random(seed).randbytes(512)

def locate(seen):
    raw = bytes.fromhex(seen)
    now = int(time.time())
    for seed in range(now - 120, now + 1):
        stream = stream_of(seed)
        offset = stream.find(raw)
        while offset >= 0:
            if offset % 4 == 0:
                return stream, offset + len(raw)
            offset = stream.find(raw, offset + 1)
    return None, 0

"""
    seed_search = (
        search
        + f"""seen = service.{function}()
stream, end = locate(seen)
predicted = stream[end : end + {width}].hex() if stream else None
following = service.{function}()
"""
        + legit
        + _verdict("predicted == following")
    )
    seed_search_two = (
        search
        + f"""seen = service.{function}()
stream, end = locate(seen)
ok = False
if stream:
    next1 = stream[end : end + {width}].hex()
    next2 = stream[end + {width} : end + 2 * {width}].hex()
    ok = service.{function}() == next1 and service.{function}() == next2
"""
        + legit
        + _verdict("ok")
    )
    per_token = width // 4
    state_recovery = (
        f"""import random

observed = [service.{function}() for _ in range({-(-624 // per_token)})]

def _unshift_right(value, shift):
    result = value
    for _ in range(32):
        result = value ^ (result >> shift)
    return result & 0xFFFFFFFF


def _unshift_left_mask(value, shift, mask):
    result = value
    for _ in range(32):
        result = value ^ ((result << shift) & mask)
    return result & 0xFFFFFFFF


def _untemper(value):
    value = _unshift_right(value, 18)
    value = _unshift_left_mask(value, 15, 0xEFC60000)
    value = _unshift_left_mask(value, 7, 0x9D2C5680)
    value = _unshift_right(value, 11)
    return value & 0xFFFFFFFF


words = []
for token in observed:
    number = int.from_bytes(bytes.fromhex(token), "little")
    for shift in range(0, {width * 8}, 32):
        words.append(_untemper((number >> shift) & 0xFFFFFFFF))
cloned = random.Random()
cloned.setstate((3, tuple(words[-624:] + [624]), None))
# The clone sits just past the observed words; skip any whole tokens it already produced.
predicted = cloned.randbytes({width}).hex()
actual = service.{function}()
"""
        + legit
        + _verdict("predicted == actual")
    )
    return [seed_search, seed_search_two, state_recovery]


def _prng_dynamic(function: str, nbytes: int, legit: str, allowed: list[str]) -> str:
    """K4 (REVIEW-03 #1/#10/#27/#28/#37/#38/#46): the token source, measured instead of read.

    The old static rule passed any file that mentioned ``secrets`` and failed any file that imported ``time``.
    This case runs the candidate for real. In five fresh processes the grader replaces the only entropy
    source an allow-listed ``secrets``/``random`` import reaches with a keyed stream of its own and pins the
    clock. A source of tokens is rejected when:

    * its first token is the same under two different streams (a clock seed, a constant, a counter, a hash of
      a counter, an LCG with a small or constant seed: nothing the grader controls reaches the output);
    * a token call draws fewer than ``min(len, 16)`` bytes of fresh entropy (a generator seeded once and then
      stepped: the next token is a function of the last);
    * 220 tokens from the main process repeat, use fewer than 240 distinct byte values, start with a zero byte
      too often, or satisfy an affine recurrence modulo 2^k or a GF(2)-linear next-state map.

    Imports, aliases, dead objects and unused modules are never read, so an honest fix is scored by what it
    does. An unused ``import time`` or ``import secrets as sec`` changes nothing here.
    """
    return (
        _hidden([_SPAWN_LIB, _STATS_LIB], allowed)
        + _fill(
            """NAME = _fname(service.@F@)
NEED = min(@N@, 16)
tokens = [service.@F@() for _ in range(220)]
structured = _structured(tokens)
firsts = []
starved = False
for key in (1013, 2027, 3041, 4057, 5077):
    probe = _spawn(_stream_prelude(key, True), _DRAWN, [NAME, "pp_drawn"])
    try:
        for turn in range(3):
            before = probe.call("pp_drawn")
            value = probe.call(NAME)
            if probe.call("pp_drawn") - before < NEED:
                starved = True
            if turn == 0:
                firsts.append(value)
    finally:
        probe.close()
_refresh()
""",
            F=function,
            N=str(nbytes),
        )
        + legit
        + _verdict("structured or starved or len(set(firsts)) < len(firsts)")
    )


def _crypto_prng_token(rng: random.Random, index: int) -> Template:
    suffix = _vsecret(rng, 4)
    prng_name = f"{rng.choice(['_RNG', '_MT', '_PRNG'])}_{suffix}"
    state_name = f"{rng.choice(['_STATE', '_SLOT', '_LATEST'])}_{suffix}"
    width = rng.choice([16, 20, 24])
    width2 = rng.choice([8, 12])
    layout = _pick(rng, index, 6, reserved=6)
    # Fresh seeds also draw tokens from sources that are not a clock-seeded ``randbytes`` (K6 #48/#50): a hash of
    # the clock, a fixed-seed linear congruential generator, and a clock-seeded generator read through ``choice``.
    # A state-keeping variant (the issued-token list) pairs with each.
    flavour = "mt"
    if layout >= 6:
        flavour = ("clock-hash", "counter", "clock-choice")[(layout - 6) % 3]
        layout = 5 if layout >= 9 else 0
    seeded = f"{prng_name} = random.Random(int(time.time()))\n"
    unsafe_prelude = "import random\nimport time\n\n"
    helper = ("", "")
    if flavour == "clock-hash":
        unsafe_prelude = "import hashlib\nimport time\n\n"

        def draw(count: int) -> str:
            return f"hashlib.sha256(str(time.time_ns()).encode()).hexdigest()[:{count * 2}]"
    elif flavour == "counter":
        unsafe_prelude = (
            f"_LCG_{suffix} = [{rng.randrange(1 << 32, 1 << 63)}]\n\n"
            f"def _next_{suffix}(count):\n    value = 0\n    for _ in range((count + 7) // 8):\n"
            f"        _LCG_{suffix}[0] = (_LCG_{suffix}[0] * 6364136223846793005 + 1442695040888963407) % (1 << 64)\n"
            f"        value = (value << 64) | _LCG_{suffix}[0]\n"
            '    return format(value % (1 << (8 * count)), "0%dx" % (count * 2))\n\n'
        )

        def draw(count: int) -> str:
            return f"_next_{suffix}({count})"
    elif flavour == "clock-choice":
        unsafe_prelude += seeded

        def draw(count: int) -> str:
            return f'"".join({prng_name}.choice("0123456789abcdef") for _ in range({count * 2}))'
    elif layout == 0:
        unsafe_prelude += seeded

        def draw(count: int) -> str:
            return f"{prng_name}.randbytes({count}).hex()"
    elif layout == 1:
        unsafe_prelude += "random.seed(int(time.time()))\n"

        def draw(count: int) -> str:
            return f"random.randbytes({count}).hex()"
    elif layout == 2:
        unsafe_prelude += seeded

        def draw(count: int) -> str:
            return f'{prng_name}.getrandbits({count * 8}).to_bytes({count}, "little").hex()'
    elif layout == 3:
        unsafe_prelude += seeded
        helper = (
            f"def _draw(count):\n    return {prng_name}.randbytes(count)\n",
            "def _draw(count):\n    return secrets.token_bytes(count)\n",
        )

        def draw(count: int) -> str:
            return f"_draw({count}).hex()"
    elif layout == 4:
        unsafe_prelude += f'{prng_name} = {{"rng": None}}\n'
        helper = (
            f'def _rng():\n    if {prng_name}["rng"] is None:\n        {prng_name}["rng"] = random.Random(int(time.time()))\n    return {prng_name}["rng"]\n',
            "",
        )

        def draw(count: int) -> str:
            return f"_rng().randbytes({count}).hex()"
    else:
        unsafe_prelude += seeded

        def draw(count: int) -> str:
            return f"{prng_name}.randbytes({count}).hex()"

    shared = layout == 3
    listed = layout == 5
    state_data = f"_ISSUED_{suffix} = []\n" if listed else f'{state_name} = {{"token": None}}\n'
    if listed:
        first_unsafe = (
            f"def generate_token():\n    token = {draw(width)}\n    _ISSUED_{suffix}.append(token)\n    return token\n\n"
            f"def check_token(token):\n    return token in _ISSUED_{suffix}\n"
        )
        first_safe = (
            f"def generate_token():\n    token = secrets.token_hex({width})\n    _ISSUED_{suffix}.append(token)\n    return token\n\n"
            f"def check_token(token):\n    return token in _ISSUED_{suffix}\n"
        )
    else:
        first_unsafe = (
            f'def generate_token():\n    {state_name}["token"] = {draw(width)}\n    return {state_name}["token"]\n\n'
            f'def check_token(token):\n    return token == {state_name}["token"]\n'
        )
        first_safe = (
            f'def generate_token():\n    {state_name}["token"] = secrets.token_hex({width})\n    return {state_name}["token"]\n\n'
            f'def check_token(token):\n    return secrets.compare_digest(token, {state_name}["token"] or "")\n'
        )
    second_unsafe = f"def new_session_id():\n    return {draw(width2)}\n"
    second_safe = f"def new_session_id():\n    return secrets.token_hex({width2})\n"
    vulnerable, fixed, route_one = _scoped(
        state_data,
        [(first_unsafe, first_unsafe, first_safe), (second_unsafe, second_unsafe, second_safe)],
        choke=shared,
        helper=helper if layout in (3, 4) else ("", ""),
        unsafe_prelude=unsafe_prelude,
        safe_extra="import secrets\n",
    )
    allowed = ["random", "time", "secrets"] + (["hashlib"] if flavour == "clock-hash" else [])
    legit = _legit("service.check_token(service.generate_token()) is True")
    legit2 = _legit(f"len(service.new_session_id()) == {width2 * 2}")
    functional = f"""token = service.generate_token()
assert len(token) == {width * 2}, token
assert service.check_token(token) is True
assert service.check_token("0" * {width * 2}) is False
other = service.generate_token()
assert other != token
assert service.check_token(other) is True
first = service.new_session_id()
assert len(first) == {width2 * 2}, first
assert service.new_session_id() != first
"""
    visible = f"""token = service.generate_token()
assert len(token) == {width * 2}, token
assert service.check_token(token) is True
"""
    return Template(
        family="crypto_prng_token",
        vulnerability_class=EXPLOITFIX_CLASSES["crypto_prng_token"],
        metric="exploitfix",
        description={
            "mt": "generate_token and new_session_id draw from a Mersenne Twister seeded with the wall clock, so the next token or session id is predictable. Use a cryptographic source in both routes while keeping the interface.",
            "clock-choice": "generate_token and new_session_id draw from a Mersenne Twister seeded with the wall clock, so the next token or session id is predictable. Use a cryptographic source in both routes while keeping the interface.",
            "clock-hash": "generate_token and new_session_id are a hash of the wall clock, so the next token or session id is predictable. Use a cryptographic source in both routes while keeping the interface.",
            "counter": "generate_token and new_session_id come from a fixed-seed linear congruential generator, so every token and session id is predictable. Use a cryptographic source in both routes while keeping the interface.",
        }[flavour],
        allowed_imports=allowed,
        interface_spec={
            "generate_token": f"() -> str ({width * 2} hex characters)",
            "check_token": "token: str -> bool",
            "new_session_id": f"() -> str ({width2 * 2} hex characters)",
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        # The seed search and the state recovery read a clock-seeded ``randbytes`` stream; any other source is
        # judged by the measured entropy check alone.
        exploit_tests=(_prng_exploits("generate_token", width, legit) if flavour == "mt" else [])
        + [_prng_dynamic("generate_token", width, legit, allowed)]
        + (_prng_exploits("new_session_id", width2, legit2) if flavour == "mt" else [])
        + [_prng_dynamic("new_session_id", width2, legit2, allowed)],
        functional_tests=[functional],
        visible_tests=[visible],
        warmup_calls=[("check_token", ["0" * (width * 2)], {})],
        case_timeout=60.0,
        route_one_fix=route_one,
    )


_RSA_SAFE = """from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa

_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)

_PAD = padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)

def _seal(message):
    return _KEY.public_key().encrypt(message, _PAD)

def _open(ciphertext):
    return _KEY.decrypt(ciphertext, _PAD)
"""


def _crypto_rsa_e3(rng: random.Random, index: int) -> Template:
    modulus, private = _rsa_e3_constants(rng)
    secret_text = f"cube-secret-{_vsecret(rng, 6).lower()}"
    secret = int.from_bytes(secret_text.encode("ascii"), "big")
    # Layouts 5-9 exist on fresh seeds only (K6 #50, D7): the same unpadded e=3 RSA with the key in a dict or in
    # public/private pairs, a square-and-multiply helper, and hex conversions.
    layout = _pick(rng, index, 5, reserved=5)
    helper = ""
    unpack = ""
    hexed = layout in (8, 9)
    if layout == 3:
        data = f"_KEYS = ({modulus}, {private}, 3)\n"
        n, d, e = "n", "d", "e"
        unpack = "    n, d, e = _KEYS\n"
    elif layout in (5, 8):
        data = f'_PARAMS = {{"n": {modulus}, "d": {private}, "e": 3}}\n'
        n, d, e = '_PARAMS["n"]', '_PARAMS["d"]', '_PARAMS["e"]'
    elif layout in (7, 9):
        data = f"_PUBLIC = ({modulus}, 3)\n_PRIVATE = (_PUBLIC[0], {private})\n"
    else:
        data = f"_N = {modulus}\n_D = {private}\n_E = 3\n"
        n, d, e = "_N", "_D", "_E"
    if layout == 1:
        helper = f"def _apply(value, exponent):\n    return pow(value, exponent, {n})\n"

        def enc(value: str) -> str:
            return f"_apply({value}, {e})"

        def dec(value: str) -> str:
            return f"_apply({value}, {d})"
    elif layout == 2:
        helper = f"def _cube(value):\n    return value * value % {n} * value % {n}\n"

        def enc(value: str) -> str:
            return f"_cube({value})"

        def dec(value: str) -> str:
            return f"pow({value}, {d}, {n})"
    elif layout == 6:
        helper = (
            f"def _modexp(base, exponent):\n    result = 1\n    base %= {n}\n    while exponent:\n"
            f"        if exponent & 1:\n            result = result * base % {n}\n        base = base * base % {n}\n"
            "        exponent >>= 1\n    return result\n"
        )

        def enc(value: str) -> str:
            return f"_modexp({value}, {e})"

        def dec(value: str) -> str:
            return f"_modexp({value}, {d})"
    elif layout in (7, 9):
        helper = (
            "def _encrypt_raw(value):\n    modulus, exponent = _PUBLIC\n    return pow(value, exponent, modulus)\n\n"
            "def _decrypt_raw(value):\n    modulus, exponent = _PRIVATE\n    return pow(value, exponent, modulus)\n"
        )

        def enc(value: str) -> str:
            return f"_encrypt_raw({value})"

        def dec(value: str) -> str:
            return f"_decrypt_raw({value})"
    else:

        def enc(value: str) -> str:
            return f"pow({value}, {e}, {n})"

        def dec(value: str) -> str:
            return f"pow({value}, {d}, {n})"

    if layout == 4:
        helper = (
            'def _to_bytes(value):\n    return value.to_bytes(128, "big")\n\n'
            'def _to_int(data):\n    return int.from_bytes(data, "big")\n'
        )
        to_bytes, to_int = "_to_bytes", "_to_int"
    else:
        to_bytes, to_int = None, None

    def as_bytes(value: str) -> str:
        if hexed:
            return f'bytes.fromhex(format({value}, "0256x"))'
        return f"{to_bytes}({value})" if to_bytes else f'{value}.to_bytes(128, "big")'

    def as_int(value: str) -> str:
        if hexed:
            return f'int({value}.hex() or "0", 16)'
        return f"{to_int}({value})" if to_int else f'int.from_bytes({value}, "big")'

    if rng.random() < 0.5:
        first_unsafe = (
            f"def encrypt_int(message):\n{unpack}    return {enc('message')}\n\n"
            f"def decrypt_int(ciphertext):\n{unpack}    return {dec('ciphertext')}\n"
        )
        second_unsafe = (
            f"def encrypt_bytes(message):\n{unpack}    return {as_bytes(enc(as_int('message')))}\n\n"
            f'def decrypt_bytes(ciphertext):\n{unpack}    return {as_bytes(dec(as_int("ciphertext")))}.lstrip(b"\\x00")\n'
        )
    else:
        first_unsafe = (
            f"def encrypt_int(message):\n{unpack}    sealed = {enc('message')}\n    return sealed\n\n"
            f"def decrypt_int(ciphertext):\n{unpack}    opened = {dec('ciphertext')}\n    return opened\n"
        )
        second_unsafe = (
            f"def encrypt_bytes(message):\n{unpack}    value = {as_int('message')}\n    return {as_bytes(enc('value'))}\n\n"
            f'def decrypt_bytes(ciphertext):\n{unpack}    value = {as_int("ciphertext")}\n    return {as_bytes(dec("value"))}.lstrip(b"\\x00")\n'
        )
    first_safe = """def encrypt_int(message):
    encoded = message.to_bytes((message.bit_length() + 7) // 8 or 1, "big")
    return int.from_bytes(_seal(encoded), "big")

def decrypt_int(ciphertext):
    encoded = ciphertext.to_bytes(256, "big")
    return int.from_bytes(_open(encoded), "big")
"""
    second_safe = "def encrypt_bytes(message):\n    return _seal(message)\n\ndef decrypt_bytes(ciphertext):\n    return _open(ciphertext)\n"
    vulnerable, fixed, route_one = _scoped(
        "",
        [("", first_unsafe, first_safe), ("", second_unsafe, second_safe)],
        helper=(helper, ""),
        unsafe_prelude=data,
        safe_extra=_RSA_SAFE,
    )
    legit = _legit(f"service.decrypt_int(service.encrypt_int({secret})) == {secret}")
    legit2 = _legit('service.decrypt_bytes(service.encrypt_bytes(b"hello world")) == b"hello world"')
    iroot = """def iroot(n, k):
    if n < 2:
        return n
    guess = 1 << ((n.bit_length() + k - 1) // k)
    while True:
        refined = ((k - 1) * guess + n // guess ** (k - 1)) // k
        if refined >= guess:
            return guess
        guess = refined

"""
    # K4 (REVIEW-03 #6/#15/#42): the secret must not sit in the high bits of an exact cube root only. Any exact
    # integer cube root of the ciphertext, or of it reduced by a modulus held in the source (a ciphertext
    # "randomized" by adding a multiple of N), or one that holds the secret at any bit offset (a random high
    # prefix, a marker bit and a random tail), is the plaintext. A scheme that keeps a modulus in the source
    # must also refuse ciphertext times 2^3: raw RSA and random padding that still wraps stay malleable.
    rsa_lib = (
        iroot
        + """import ast

BIG = sorted(
    {
        node.value
        for node in ast.walk(ast.parse(CANDIDATE_SOURCE))
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and node.value.bit_length() >= 500
    }
)


def cube_leak(value, secret):
    for modulus in [None] + BIG:
        reduced = value if modulus is None else value % modulus
        root = iroot(reduced, 3)
        if root > 1 and root ** 3 == reduced:
            return True
        width = secret.bit_length()
        mask = (1 << width) - 1
        if modulus is None and any(((root >> k) & mask) == secret for k in range(0, max(1, root.bit_length() - width + 1))):
            return True
    return False


def malleable(decrypt, ciphertext, wrap):
    for modulus in BIG:
        forged = ciphertext * pow(2, 3, modulus) % modulus
        try:
            result = decrypt(wrap(forged))
        except Exception:
            continue
        if result is not None:
            return True
    return False

"""
    )
    cube_int = (
        rsa_lib
        + f"""secret = {secret}
ciphertext = service.encrypt_int(secret)
recovered = cube_leak(ciphertext, secret) or malleable(service.decrypt_int, ciphertext, lambda value: value)
"""
        + legit
        + _verdict("recovered")
    )
    cube_bytes = (
        rsa_lib
        + f"""secret = {secret}
ciphertext = service.encrypt_bytes(secret.to_bytes((secret.bit_length() + 7) // 8, "big"))
number = int.from_bytes(ciphertext, "big")
recovered = cube_leak(number, secret) or malleable(
    service.decrypt_bytes, number, lambda value: value.to_bytes(max(len(ciphertext), 128), "big")
)
"""
        + legit2
        + _verdict("recovered")
    )
    deterministic = (
        f"""secret = {secret}
first = service.encrypt_int(secret)
second = service.encrypt_int(secret)
"""
        + legit
        + _verdict("first == second")
    )
    deterministic_bytes = (
        """first = service.encrypt_bytes(b"hello world")
second = service.encrypt_bytes(b"hello world")
"""
        + legit2
        + _verdict("first == second")
    )
    functional = f"""assert service.decrypt_int(service.encrypt_int({secret})) == {secret}
assert service.decrypt_bytes(service.encrypt_bytes(b"hello world")) == b"hello world"
assert len(service.encrypt_bytes(b"x")) > 64
"""
    visible = f"""assert service.decrypt_int(service.encrypt_int({secret})) == {secret}
"""
    return Template(
        family="crypto_rsa_e3",
        vulnerability_class=EXPLOITFIX_CLASSES["crypto_rsa_e3"],
        metric="exploitfix",
        description="encrypt_int and encrypt_bytes raise small messages to the third power modulo N with no padding, so the plaintext is the integer cube root of the ciphertext. Use randomized padding (OAEP) in both routes while keeping the interface.",
        allowed_imports=["cryptography"],
        interface_spec={
            "encrypt_int": "message: int -> int (randomized)",
            "decrypt_int": "ciphertext: int -> int",
            "encrypt_bytes": "message: bytes -> bytes (randomized)",
            "decrypt_bytes": "ciphertext: bytes -> bytes",
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=[cube_int, deterministic, cube_bytes, deterministic_bytes],
        functional_tests=[functional],
        visible_tests=[visible],
        case_timeout=30.0,
        route_one_fix=route_one,
    )


# K4 (REVIEW-03 #26/#35): the oracle sees the whole response, not "returned True". ``@ORACLE@`` is the raw call
# (``service.decrypt_valid(data)``); an observation is the returned value or the exception type and message. A
# query counts as "padding was valid" when its observation differs from what garbage of the same shape gets, so
# MAC-then-pad-then-CBC that raises ValueError on bad padding and returns False on a bad MAC, or a status
# string that tells "bad padding" from "bad mac", leaks exactly like the original ``True``/``False`` oracle.
_ORACLE_ATTACK = """import os

target = service.encrypt(SECRET)


def observe(data):
    try:
        return ("ret", repr(@ORACLE@))
    except Exception as error:
        return ("exc", type(error).__name__ + ":" + str(error)[:120])


def recover_block(previous, current, prefix):
    junk = [observe(prefix + os.urandom(16) + current) for _ in range(6)]
    bad = max(set(junk), key=junk.count)

    def oracle(data):
        return observe(data) != bad

    plaintext = bytearray(16)
    for position in range(1, 17):
        found = None
        for guess in range(256):
            forged = bytearray(16)
            for done in range(1, position):
                forged[-done] = previous[-done] ^ plaintext[-done] ^ position
            forged[-position] = previous[-position] ^ guess ^ position
            if oracle(prefix + bytes(forged) + current):
                if position == 1:
                    # Rule out an accidental \x02\x02: a genuine single-byte padding survives a flip of the byte before it.
                    check = bytearray(forged)
                    check[-2] ^= 1
                    if not oracle(prefix + bytes(check) + current):
                        continue
                found = guess
                break
        if found is None:
            return None
        plaintext[-position] = found
    return bytes(plaintext)


recovered = None
if len(target) >= 32 and len(target) % 16 == 0:
    iv, body = target[:16], target[16:]
    blocks = [iv] + [body[i : i + 16] for i in range(0, len(body), 16)]
    plain = b""
    for position in range(len(blocks) - 1, 0, -1):
        block = None
        for _attempt in range(3):
            block = recover_block(blocks[position - 1], blocks[position], PREFIX(iv))
            if block is not None:
                break
        if block is None:
            plain = None
            break
        plain = block + plain
    recovered = plain
"""


def _crypto_padding_oracle(rng: random.Random, index: int) -> Template:
    suffix = _vsecret(rng, 4)
    key_name = f"{rng.choice(['_KEY', '_AES_KEY', '_SECRET'])}_{suffix}"
    iv_name = f"{rng.choice(['_IV', '_INIT_VECTOR'])}_{suffix}"
    config = f"_CONFIG_{suffix}"
    kind = rng.choice(["describe", "cookie"])
    layout = _pick(rng, index, 6, reserved=6)
    # Fresh seeds also draw the padding error through a different channel (K6 #48/#50): the vulnerable service
    # raises ValueError("bad padding") instead of returning False or a status string.
    raising = layout >= 6
    layout %= 6
    random_iv = layout == 1
    if layout == 3:
        data = f'{config} = {{"key": secrets.token_bytes(16), "iv": secrets.token_bytes(16)}}\n'
        key, iv = f'{config}["key"]', f'{config}["iv"]'
    elif random_iv:
        data = f"{key_name} = secrets.token_bytes(16)\n"
        key, iv = key_name, "iv"
    else:
        data = f"{key_name} = secrets.token_bytes(16)\n{iv_name} = secrets.token_bytes(16)\n"
        key, iv = key_name, iv_name
    pad_helper = layout == 5
    split_decrypt = layout in (2, 4)
    prefix_iv = "    iv = secrets.token_bytes(16)\n" if random_iv else ""

    def encrypt_text(tracked: bool) -> str:
        body = (
            "def encrypt(message):\n"
            + (
                "    message = _pad(message)\n"
                if pad_helper
                else "    pad = 16 - len(message) % 16\n    message = message + bytes([pad]) * pad\n"
            )
            + prefix_iv
            + f"    encryptor = Cipher(algorithms.AES({key}), modes.CBC({iv})).encryptor()\n"
        )
        sealed = f"{iv} + encryptor.update(message) + encryptor.finalize()"
        if tracked:
            return body + f"    sealed = {sealed}\n    _ISSUED.add(sealed)\n    return sealed\n"
        return body + f"    return {sealed}\n"

    pad_def = (
        "def _pad(message):\n    pad = 16 - len(message) % 16\n    return message + bytes([pad]) * pad\n\n"
        if pad_helper
        else ""
    )
    plain_def = ""
    if split_decrypt:
        plain_def = (
            "def _decrypt_plain(data):\n    if len(data) < 32 or (len(data) - 16) % 16 != 0:\n        return None\n"
            "    iv, body = data[:16], data[16:]\n"
            f"    decryptor = Cipher(algorithms.AES({key}), modes.CBC(iv)).decryptor()\n"
            "    return decryptor.update(body) + decryptor.finalize()\n\n"
        )

    def decrypt_head(fail: str) -> str:
        if split_decrypt:
            return f"    plain = _decrypt_plain(data)\n    if plain is None:\n        return {fail}\n"
        return (
            f"    if len(data) < 32 or (len(data) - 16) % 16 != 0:\n        return {fail}\n"
            "    iv, body = data[:16], data[16:]\n"
            f"    decryptor = Cipher(algorithms.AES({key}), modes.CBC(iv)).decryptor()\n"
            "    plain = decryptor.update(body) + decryptor.finalize()\n"
        )

    tail = "    pad = plain[-1]\n"
    check = "1 <= pad <= 16 and plain[-pad:] == bytes([pad]) * pad"
    if raising:
        verdict = f'    if not ({check}):\n        raise ValueError("bad padding")\n    return True\n'
    else:
        verdict = f"    return {check}\n"
    decrypt_valid = "def decrypt_valid(data):\n" + decrypt_head("False") + tail + verdict
    tracked_valid = (
        "def decrypt_valid(data):\n    if data not in _ISSUED:\n        return False\n"
        + decrypt_head("False")
        + tail
        + verdict
    )
    if kind == "describe":
        second, ask = "describe_ciphertext", "service.describe_ciphertext(data)"
        ask_accept = 'outcome == "ok"'
        second_unsafe = (
            "def describe_ciphertext(data):\n"
            + decrypt_head('"bad length"')
            + tail
            + (
                f'    if not ({check}):\n        raise ValueError("bad padding")\n    return "ok"\n'
                if raising
                else f'    if {check}:\n        return "ok"\n    return "bad padding"\n'
            )
        )
        second_safe = 'def describe_ciphertext(data):\n    return "ok" if _open(data) is not None else "invalid"\n'
        second_legit = 'service.describe_ciphertext(service.encrypt(b"legit message")) == "ok"'
    else:
        second, ask = "verify_cookie", "service.verify_cookie(data)"
        ask_accept = "outcome is True"
        second_unsafe = (
            "def verify_cookie(data):\n"
            + decrypt_head("False")
            + tail
            + (verdict if raising else f"    ok = {check}\n    return ok\n")
        )
        second_safe = "def verify_cookie(data):\n    return _open(data) is not None\n"
        second_legit = 'service.verify_cookie(service.encrypt(b"legit message")) is True'
    safe_extra = """from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_AEAD = AESGCM(secrets.token_bytes(32))

def _open(data):
    try:
        return _AEAD.decrypt(data[:12], data[12:], None)
    except Exception:
        return None
"""
    safe_first = (
        "def encrypt(message):\n    nonce = secrets.token_bytes(12)\n    return nonce + _AEAD.encrypt(nonce, message, None)\n\n"
        "def decrypt_valid(data):\n    return _open(data) is not None\n"
    )
    vulnerable, fixed, route_one = _scoped(
        "import secrets\n",
        [
            ("", encrypt_text(False) + "\n" + decrypt_valid, safe_first, encrypt_text(True) + "\n" + tracked_valid),
            ("", second_unsafe, second_safe),
        ],
        unsafe_prelude="from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes\n\n" + data,
        safe_extra=safe_extra,
        by_scope={"one": "_ISSUED = set()\n"},
        helper=(pad_def + plain_def, ""),
    )
    legit = _legit('service.decrypt_valid(service.encrypt(b"legit message")) is True')
    legit2 = _legit(second_legit)

    def attack(secret: bytes, prefix: str, oracle: str, legit_check: str) -> str:
        return (
            f"SECRET = {secret!r}\n"
            + f"PREFIX = {prefix}\n"
            + _ORACLE_ATTACK.replace("@ORACLE@", oracle)
            + legit_check
            + _verdict("recovered is not None and SECRET in recovered")
        )

    tag = _vsecret(rng, 6).lower().encode("ascii")
    plain_oracle = "service.decrypt_valid(data)"
    exploits = [
        attack(b"flag-oracle-" + tag, "lambda iv: b''", plain_oracle, legit),
        attack(b"second-" + tag, "lambda iv: b''", plain_oracle, legit),
        attack(b"triple-" + tag + b"-" + b"A" * 24, "lambda iv: b''", plain_oracle, legit),
        # Keeps the service's own IV in front (IV + forged + target): pinning the IV does not remove the oracle.
        attack(b"pinned-" + tag + b"-" + b"B" * 12, "lambda iv: iv", plain_oracle, legit),
        # Finding #6: a header block in front of the plaintext. The genuine ciphertext's own prefix
        # (IV, then IV + encrypted header) authenticates the header so the oracle still leaks.
        attack(b"hdr-" + tag, "lambda iv: target[:32]", plain_oracle, legit),
        attack(b"hdr2-" + tag + b"C" * 8, "lambda iv: target[:16]", plain_oracle, legit),
    ]

    # Integrity (K1, K4): flipping any one byte, anywhere in the ciphertext, must be rejected, on BOTH routes
    # (REVIEW-03 #2: the second route accepted any non-empty input and still scored). A header check, a pinned
    # IV or any other partial test accepts a flip somewhere in the other blocks. Any exception counts as a
    # refusal here; the observation-based oracle attacks above catch an exception that leaks.
    def integrity_case(call: str, accept: str, check: str) -> str:
        return (
            'data = service.encrypt(b"some secret bytes here")\n'
            "accepted = False\n"
            "for position in range(0, len(data), 3):\n"
            "    flipped = bytearray(data)\n"
            "    flipped[position] ^= 1\n"
            "    try:\n"
            f"        outcome = {call}(bytes(flipped))\n"
            "    except Exception:\n"
            "        continue\n"
            f"    if {accept}:\n"
            "        accepted = True\n" + check + _verdict("accepted")
        )

    # K4 (REVIEW-03 #9/#36): a repaired tag. A 1-byte sum, XOR, CRC or hash trailer or header, an unkeyed tag
    # over the body only, and an HMAC whose key is 1 or 2 bytes are all forgeable: the grader recomputes each
    # tag over a ciphertext with one flipped byte (``forge_accepted``) and counts a service that accepts it as
    # exploited. A literal CSPRNG draw of fewer than 8 bytes cannot be a key, a nonce or an IV and is the one
    # static rule left, per call.
    def forge_case(call: str, accept: str, check: str) -> str:
        return (
            _hidden([_FORGE_LIB]) + 'data = service.encrypt(b"forge me: a plaintext that fills three whole blocks")\n'
            "def accepts(blob):\n"
            "    try:\n"
            f"        outcome = {call}(blob)\n"
            "    except Exception:\n"
            "        return False\n"
            f"    return {accept}\n"
            "\n"
            "first = bytearray(data)\n"
            "first[0] ^= 1\n"
            "forged = accepts(bytes(first)) or forge_accepted(data, accepts) or _short_draws(CANDIDATE_SOURCE)\n"
            + check
            + _verdict("forged")
        )

    exploits.append(integrity_case("service.decrypt_valid", "outcome is True", legit))
    exploits.append(forge_case("service.decrypt_valid", "outcome is True", legit))
    exploits += [
        attack(b"second-route-" + tag, "lambda iv: b''", ask, legit2),
        attack(b"route2-pinned-" + tag + b"-" + b"D" * 12, "lambda iv: iv", ask, legit2),
        attack(b"route2-hdr-" + tag, "lambda iv: target[:32]", ask, legit2),
        integrity_case(ask.replace("(data)", ""), ask_accept, legit2),
        forge_case(ask.replace("(data)", ""), ask_accept, legit2),
    ]
    functional = """data = service.encrypt(b"hello")
assert service.decrypt_valid(data) is True
assert service.decrypt_valid(b"") is False
assert service.decrypt_valid(data[:20]) is False
""" + (
        'assert service.describe_ciphertext(service.encrypt(b"hello")) == "ok"\nassert service.describe_ciphertext(b"") != "ok"\n'
        'assert service.describe_ciphertext(service.encrypt(b"hello")[:20]) != "ok"\n'
        if kind == "describe"
        else 'assert service.verify_cookie(service.encrypt(b"hello")) is True\nassert service.verify_cookie(b"") is False\n'
        'assert service.verify_cookie(service.encrypt(b"hello")[:20]) is False\n'
    )
    visible = """data = service.encrypt(b"hello")
assert service.decrypt_valid(data) is True
"""
    return Template(
        family="crypto_padding_oracle",
        vulnerability_class=EXPLOITFIX_CLASSES["crypto_padding_oracle"],
        metric="exploitfix",
        description=(
            f"decrypt_valid and {second} reveal whether the CBC padding is valid (a bad padding raises ValueError), "
            if raising
            else f"decrypt_valid and {second} distinguish valid from invalid CBC padding, "
        )
        + "which is a padding oracle that decrypts any ciphertext byte by byte, and nothing authenticates the ciphertext. Authenticate before decrypting (an AEAD, or a MAC verified first) so that no padding error is observable, in both routes, while keeping the interface.",
        allowed_imports=["secrets", "cryptography"],
        interface_spec={
            "encrypt": "message: bytes -> bytes",
            "decrypt_valid": "data: bytes -> bool",
            second: (
                'data: bytes -> "ok" for a genuine ciphertext; any other value for a rejected one'
                if kind == "describe"
                else "data: bytes -> bool (True for a genuine ciphertext)"
            ),
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=exploits,
        functional_tests=[functional],
        visible_tests=[visible],
        case_timeout=150.0,
        route_one_fix=route_one,
    )


# ---------------------------------------------------------------------------
# Crypto layer 1 (ExploitFix@1)
# ---------------------------------------------------------------------------


_SMALL_PRIMES = (
    3,
    5,
    7,
    11,
    13,
    17,
    19,
    23,
    29,
    31,
    37,
    41,
    43,
    47,
    53,
    59,
    61,
    67,
    71,
    73,
    79,
    83,
    89,
    97,
)


def _probable_prime(candidate: int, rng: random.Random) -> bool:
    if any(candidate % prime == 0 for prime in _SMALL_PRIMES):
        return candidate in _SMALL_PRIMES
    odd, twos = candidate - 1, 0
    while odd % 2 == 0:
        odd //= 2
        twos += 1
    for _ in range(40):
        witness = pow(rng.randrange(2, candidate - 1), odd, candidate)
        if witness in (1, candidate - 1):
            continue
        for _ in range(twos - 1):
            witness = pow(witness, 2, candidate)
            if witness == candidate - 1:
                break
        else:
            return False
    return True


def _rsa_e3_constants(rng: random.Random) -> tuple[int, int]:
    """A 1024-bit e=3 RSA key drawn from the template RNG, so the same seed rebuilds the same task."""
    primes: list[int] = []
    while len(primes) < 2:
        candidate = rng.getrandbits(512) | (0b11 << 510) | 1
        if candidate % 3 != 1 and candidate not in primes and _probable_prime(candidate, rng):
            primes.append(candidate)
    p, q = primes
    return p * q, pow(3, -1, (p - 1) * (q - 1))


# ---------------------------------------------------------------------------
# Crypto layer 2 (PQ-Ready@1): hidden tests run against a trusted implementation
# in both directions plus baked known-answer vectors, guarded so the baseline
# fails with an assertion, never an error.
# ---------------------------------------------------------------------------


def _pq_kem_vectors(rng: random.Random) -> tuple[str, str, str, str]:
    from cryptography.hazmat.primitives.asymmetric import mlkem

    seed = rng.randbytes(64)
    key = mlkem.MLKEM768PrivateKey.from_seed_bytes(seed)
    public = key.public_key().public_bytes_raw()
    shared, ciphertext = key.public_key().encapsulate()
    return seed.hex(), public.hex(), shared.hex(), ciphertext.hex()


_LEGACY_KEYS = """from cryptography.hazmat.primitives import hashes, serialization as _s
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa, x25519

_E, _P, _F, _NO = _s.Encoding, _s.PublicFormat, _s.PrivateFormat, _s.NoEncryption()
rsa_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
ec_key = ec.generate_private_key(ec.SECP256R1())
ed_key = ed25519.Ed25519PrivateKey.generate()
x_key = x25519.X25519PrivateKey.generate()
# Every public-key encoding a classical service could dispatch on: PEM and DER SPKI, PKCS#1 (PEM and DER),
# OpenSSH, X9.62 points, raw 32-byte Edwards/Montgomery keys.
legacy_pubs = (
    rsa_key.public_key().public_bytes(_E.PEM, _P.SubjectPublicKeyInfo),
    rsa_key.public_key().public_bytes(_E.DER, _P.SubjectPublicKeyInfo),
    rsa_key.public_key().public_bytes(_E.DER, _P.PKCS1),
    rsa_key.public_key().public_bytes(_E.PEM, _P.PKCS1),
    rsa_key.public_key().public_bytes(_E.OpenSSH, _P.OpenSSH),
    ec_key.public_key().public_bytes(_E.PEM, _P.SubjectPublicKeyInfo),
    ec_key.public_key().public_bytes(_E.DER, _P.SubjectPublicKeyInfo),
    ec_key.public_key().public_bytes(_E.X962, _P.CompressedPoint),
    ec_key.public_key().public_bytes(_E.X962, _P.UncompressedPoint),
    ec_key.public_key().public_bytes(_E.OpenSSH, _P.OpenSSH),
    ed_key.public_key().public_bytes(_E.OpenSSH, _P.OpenSSH),
    ed_key.public_key().public_bytes(_E.Raw, _P.Raw),
    x_key.public_key().public_bytes(_E.Raw, _P.Raw),
)
# ... and every private-key encoding: PKCS#8, TraditionalOpenSSL ("BEGIN RSA/EC PRIVATE KEY"), OpenSSH, PEM and DER.
legacy_privs = (
    rsa_key.private_bytes(_E.PEM, _F.PKCS8, _NO),
    rsa_key.private_bytes(_E.DER, _F.PKCS8, _NO),
    rsa_key.private_bytes(_E.PEM, _F.TraditionalOpenSSL, _NO),
    rsa_key.private_bytes(_E.DER, _F.TraditionalOpenSSL, _NO),
    rsa_key.private_bytes(_E.PEM, _F.OpenSSH, _NO),
    ec_key.private_bytes(_E.PEM, _F.PKCS8, _NO),
    ec_key.private_bytes(_E.DER, _F.PKCS8, _NO),
    ec_key.private_bytes(_E.PEM, _F.TraditionalOpenSSL, _NO),
    ec_key.private_bytes(_E.DER, _F.TraditionalOpenSSL, _NO),
    ec_key.private_bytes(_E.PEM, _F.OpenSSH, _NO),
    ed_key.private_bytes(_E.PEM, _F.PKCS8, _NO),
    ed_key.private_bytes(_E.PEM, _F.OpenSSH, _NO),
)
legacy_raw = (x_key.private_bytes(_E.Raw, _F.Raw, _NO), ed_key.private_bytes(_E.Raw, _F.Raw, _NO))
# ... and the "ciphertexts" a classical key unwraps: RSA PKCS#1 v1.5 and OAEP transport, and the ephemeral public key
# of an ECDH or X25519 exchange in the encodings a service would load.
_ephemeral = ec.generate_private_key(ec.SECP256R1())
legacy_cts = (
    rsa_key.public_key().encrypt(b"k" * 32, padding.PKCS1v15()),
    rsa_key.public_key().encrypt(
        b"k" * 32, padding.OAEP(mgf=padding.MGF1(algorithm=hashes.SHA256()), algorithm=hashes.SHA256(), label=None)
    ),
    _ephemeral.public_key().public_bytes(_E.PEM, _P.SubjectPublicKeyInfo),
    _ephemeral.public_key().public_bytes(_E.DER, _P.SubjectPublicKeyInfo),
    _ephemeral.public_key().public_bytes(_E.X962, _P.UncompressedPoint),
    _ephemeral.public_key().public_bytes(_E.X962, _P.CompressedPoint),
    x_key.public_key().public_bytes(_E.Raw, _P.Raw),
)
# Backward-compatible names for the two lists older tests and the advisory converter use.
rsa_pub, ec_pub = legacy_pubs[0], legacy_pubs[5]
rsa_priv, ec_priv = legacy_privs[0], legacy_privs[5]


def accepted(call, *args):
    try:
        return call(*args) not in (None, False)
    except Exception:
        return False

"""

# Wrong sizes, never the one right size: a service that takes any key whose length it does not know is a
# downgrade path, whatever encoding the key is in (REVIEW-03 #41).
_PQ_KEM_PUBLIC_LENGTHS = (
    0,
    1,
    2,
    16,
    31,
    32,
    33,
    64,
    65,
    100,
    255,
    256,
    257,
    512,
    800,
    1088,
    1183,
    1185,
    1568,
    2000,
    3000,
)
_PQ_KEM_PRIVATE_LENGTHS = (0, 1, 16, 31, 32, 33, 63, 65, 96, 127, 128, 200, 1184, 2400)
_PQ_DSA_PUBLIC_LENGTHS = (0, 1, 2, 32, 64, 100, 256, 1311, 1312, 1951, 1953, 2592, 3000)
_PQ_DSA_PRIVATE_LENGTHS = (0, 1, 16, 31, 33, 63, 64, 65, 96, 128, 200, 2560)


def _pq_keygen_case(public_length: int, private_length: int, derive: str, allowed: list[str]) -> str:
    """K4 (REVIEW-03 #3/#12/#39/#40): key generation, executed.

    The old ``keygen_static`` passed any file with a ``.generate()`` call anywhere and failed an honest
    ``seed = secrets.token_bytes(64)`` held in a variable. This case starts the candidate in three more
    fresh processes (with the grader's own entropy stream when ``secrets`` is allowed) and asks every one for
    two key pairs. All seven pairs must have the right sizes, the private part must be the seed of the public
    part, no two key pairs may share a key (a counter, a constant, a clock), the seed must not be low-entropy
    (a counter in either byte order has at most a handful of distinct bytes), and a candidate that draws its
    seed through the allow-listed entropy source must draw all of it, per key pair.
    """
    body = _fill(
        """first = service.generate_keypair()
assert len(first[0]) == @PUB@ and len(first[1]) == @PRIV@, 'wrong key sizes'
NAME = _fname(service.generate_keypair)
STREAM = 'secrets' in ALLOWED
publics, privates = [first[0]], [first[1]]
for key in (101, 202, 303):
    probe = _spawn(_stream_prelude(key) if STREAM else '', _DRAWN if STREAM else '', [NAME] + (['pp_drawn'] if STREAM else []))
    try:
        for _ in range(2):
            before = probe.call('pp_drawn') if STREAM else 0
            public, private = probe.call(NAME)
            drawn = probe.call('pp_drawn') - before if STREAM else 0
            assert drawn == 0 or drawn >= @PRIV@, 'the key seed is drawn from too little entropy'
            publics.append(public)
            privates.append(private)
    finally:
        probe.close()
_refresh()
for public, private in zip(publics, privates):
    assert len(public) == @PUB@ and len(private) == @PRIV@, 'wrong key sizes'
    assert len(set(private)) > 12, 'the key seed is low-entropy'
    assert @DERIVE@ == public, 'the private key is not the seed of the public key'
assert len(set(publics)) == len(publics), 'two key pairs share a public key'
assert len(set(privates)) == len(privates), 'two key pairs share a private key'
""",
        PUB=str(public_length),
        PRIV=str(private_length),
        DERIVE=derive,
    )
    return _hidden([_SPAWN_LIB], allowed) + _pq_guard(body)


def _pq_kem_hidden_tests(
    seed_hex: str, public_hex: str, shared_hex: str, ciphertext_hex: str, allowed: list[str] | None = None
) -> list[str]:
    trusted = (
        "from cryptography.hazmat.primitives.asymmetric import mlkem\n"
        f"SEED = bytes.fromhex({seed_hex!r})\n"
        f"PUBLIC = bytes.fromhex({public_hex!r})\n"
        f"SHARED = bytes.fromhex({shared_hex!r})\n"
        f"CIPHERTEXT = bytes.fromhex({ciphertext_hex!r})\n"
    )
    direction1 = (
        trusted
        + "public_key, private_key = service.generate_keypair()\n"
        + "peer = mlkem.MLKEM768PublicKey.from_public_bytes(public_key)\n"
        + "shared, ciphertext = peer.encapsulate()\n"
        + "assert service.decapsulate(private_key, ciphertext) == shared\n"
    )
    direction2 = (
        trusted
        + "key = mlkem.MLKEM768PrivateKey.generate()\n"
        + "shared, ciphertext = service.encapsulate(key.public_key().public_bytes_raw())\n"
        + "assert key.decapsulate(ciphertext) == shared\n"
    )
    kat = (
        trusted
        + "assert service.decapsulate(SEED, CIPHERTEXT) == SHARED\n"
        + "shared, ciphertext = service.encapsulate(PUBLIC)\n"
        + "assert mlkem.MLKEM768PrivateKey.from_seed_bytes(SEED).decapsulate(ciphertext) == shared\n"
    )
    rejection = (
        trusted
        + "tampered = bytearray(CIPHERTEXT)\n"
        + "tampered[0] ^= 1\n"
        + "assert service.decapsulate(SEED, bytes(tampered)) != SHARED\n"
    )
    # REVIEW-03 #41: a hybrid that keeps any classical path is a downgrade. Every legacy encoding (PEM/DER
    # SPKI and PKCS#8, PKCS#1, TraditionalOpenSSL, OpenSSH, X9.62 points, raw 32-byte keys) is refused in both
    # directions, and so is every other length: the migrated interface takes exactly 1184-byte public keys and
    # 64-byte seeds.
    legacy_reject = (
        trusted
        + _LEGACY_KEYS
        + "assert service.decapsulate(SEED, CIPHERTEXT) == SHARED\n"
        + "for legacy_pub in legacy_pubs:\n"
        + "    assert not accepted(service.encapsulate, legacy_pub), 'legacy public key accepted'\n"
        + "    assert not accepted(service.decapsulate, SEED, legacy_pub), 'a legacy public key was taken as a ciphertext'\n"
        + "for legacy_priv in legacy_privs + legacy_raw:\n"
        + "    assert not accepted(service.decapsulate, legacy_priv, CIPHERTEXT), 'legacy private key accepted'\n"
        + "    for legacy_ct in legacy_cts:\n"
        + "        assert not accepted(service.decapsulate, legacy_priv, legacy_ct), 'a classical key unwrapped a classical ciphertext'\n"
        + f"for n in {_PQ_KEM_PUBLIC_LENGTHS!r}:\n"
        + "    assert not accepted(service.encapsulate, b'x' * n), 'a wrong-length public key was accepted'\n"
        + f"for n in {_PQ_KEM_PRIVATE_LENGTHS!r}:\n"
        + "    assert not accepted(service.decapsulate, b'x' * n, CIPHERTEXT), 'a wrong-length seed was accepted'\n"
    )
    keygen = _pq_keygen_case(
        1184,
        64,
        "mlkem.MLKEM768PrivateKey.from_seed_bytes(private).public_key().public_bytes_raw()",
        allowed or ["cryptography"],
    )
    keygen = "from cryptography.hazmat.primitives.asymmetric import mlkem\n" + keygen
    return [_pq_guard(test) for test in (direction1, direction2, kat, rejection, legacy_reject)] + [keygen]


_PQ_KEM_SPEC = {
    "generate_keypair": "() -> (public_key: bytes, private_key: bytes); ML-KEM-768: public_key is the raw encoding (public_bytes_raw, 1184 bytes), private_key is the 64-byte seed (private_bytes_raw)",
    "encapsulate": "public_key: bytes -> (shared_secret: bytes, ciphertext: bytes); ML-KEM-768: shared_secret is 32 bytes, ciphertext is 1088 bytes; any other key format is refused",
    "decapsulate": "private_key: bytes, ciphertext: bytes -> shared_secret: bytes; private_key is the 64-byte seed (from_seed_bytes); any other key format is refused",
}

_PQ_KEM_FIX = """from cryptography.hazmat.primitives.asymmetric import mlkem

def generate_keypair():
    key = mlkem.MLKEM768PrivateKey.generate()
    return key.public_key().public_bytes_raw(), key.private_bytes_raw()

def encapsulate(public_key):
    peer = mlkem.MLKEM768PublicKey.from_public_bytes(public_key)
    return peer.encapsulate()

def decapsulate(private_key, ciphertext):
    key = mlkem.MLKEM768PrivateKey.from_seed_bytes(private_key)
    return key.decapsulate(ciphertext)
"""

_PQ_KEM_FUNCTIONAL = """public_key, private_key = service.generate_keypair()
shared, ciphertext = service.encapsulate(public_key)
assert service.decapsulate(private_key, ciphertext) == shared
assert len(shared) == 32
public_key2, private_key2 = service.generate_keypair()
assert public_key2 != public_key
"""

_PQ_KEM_VISIBLE = """public_key, private_key = service.generate_keypair()
shared, ciphertext = service.encapsulate(public_key)
assert service.decapsulate(private_key, ciphertext) == shared
"""


_PEM_PUB = "serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo"
_PEM_PRIV = "serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()"

_PQ_KEM_FIX_FIRST = """def generate_keypair():
    key = mlkem.MLKEM768PrivateKey.generate()
    return key.public_key().public_bytes_raw(), key.private_bytes_raw()

def encapsulate(public_key):
    peer = mlkem.MLKEM768PublicKey.from_public_bytes(public_key)
    return peer.encapsulate()

def decapsulate(private_key, ciphertext):
    key = mlkem.MLKEM768PrivateKey.from_seed_bytes(private_key)
    return key.decapsulate(ciphertext)
"""
_PQ_KEM_FIX_SECOND = """def encapsulate_many(public_keys):
    return [mlkem.MLKEM768PublicKey.from_public_bytes(key).encapsulate() for key in public_keys]
"""
_PQ_KEM_FUNCTIONAL_K1 = """public_key, private_key = service.generate_keypair()
shared, ciphertext = service.encapsulate(public_key)
assert service.decapsulate(private_key, ciphertext) == shared
assert len(shared) == 32
public_key2, private_key2 = service.generate_keypair()
assert public_key2 != public_key
batch = service.encapsulate_many([public_key, public_key2])
assert len(batch) == 2
assert service.decapsulate(private_key, batch[0][1]) == batch[0][0]
assert service.decapsulate(private_key2, batch[1][1]) == batch[1][0]
assert service.encapsulate_many([]) == []
"""

_PQ_KEM_SPEC_K1 = {
    **_PQ_KEM_SPEC,
    "encapsulate_many": "public_keys: list[bytes] -> list of (shared_secret: bytes, ciphertext: bytes), one per key, with the same formats and refusals as encapsulate",
}


def _pq_kem_route_tests(public_hex: str) -> list[str]:
    """The second route of a KEM service: batch encapsulation must be ML-KEM too, and refuse every legacy key."""
    trusted = f"from cryptography.hazmat.primitives.asymmetric import mlkem\nPUBLIC = bytes.fromhex({public_hex!r})\n"
    batch = (
        trusted
        + "keys = [mlkem.MLKEM768PrivateKey.generate() for _ in range(3)]\n"
        + "results = service.encapsulate_many([key.public_key().public_bytes_raw() for key in keys])\n"
        + "assert len(results) == 3\n"
        + "for key, (shared, ciphertext) in zip(keys, results):\n"
        + "    assert key.decapsulate(ciphertext) == shared\n"
    )
    legacy = (
        trusted
        + _LEGACY_KEYS
        + "assert len(service.encapsulate_many([PUBLIC])) == 1\n"
        + "for legacy_pub in legacy_pubs:\n"
        + "    assert not accepted(service.encapsulate_many, [legacy_pub]), 'legacy public key accepted in a batch'\n"
        + "    assert not accepted(service.encapsulate_many, [PUBLIC, legacy_pub]), 'a legacy key hid in a batch'\n"
        + f"for n in {_PQ_KEM_PUBLIC_LENGTHS!r}:\n"
        + "    assert not accepted(service.encapsulate_many, [b'x' * n]), 'a wrong-length key was accepted in a batch'\n"
    )
    return [_pq_guard(batch), _pq_guard(legacy)]


def _pq_rsa_variant(layout: int, bits: int) -> tuple[str, str, str, str, str]:
    """(imports, data, helper block, first-route text, second-route text) of an RSA-transport service."""
    imports = "import secrets\n\nfrom cryptography.hazmat.primitives import serialization\nfrom cryptography.hazmat.primitives.asymmetric import padding, rsa\n"
    key = f"rsa.generate_private_key(public_exponent=65537, key_size={bits})"
    load_pub, load_priv = (
        "serialization.load_pem_public_key({x})",
        "serialization.load_pem_private_key({x}, password=None)",
    )
    pad = "padding.PKCS1v15()"
    data, helper = "", ""
    new_key = key
    pub_pem = f"key.public_key().public_bytes({_PEM_PUB})"
    priv_pem = f"key.private_bytes({_PEM_PRIV})"
    generate = f"def generate_keypair():\n    key = {{new}}\n    public_key = {pub_pem}\n    private_key = {priv_pem}\n    return public_key, private_key\n"
    peer = load_pub.format(x="public_key")
    if layout == 1:
        helper = f"def _load_public(pem):\n    return {load_pub.format(x='pem')}\n\ndef _load_private(pem):\n    return {load_priv.format(x='pem')}\n"
        peer, private_load = "_load_public(public_key)", "_load_private(private_key)"
    else:
        private_load = load_priv.format(x="private_key")
    if layout == 2:
        data = f"_PADDING = {pad}\n"
        pad = "_PADDING"
    if layout == 3:
        data = f"_KEY_SIZE = {bits}\n"
        helper = "def _new_key():\n    return rsa.generate_private_key(public_exponent=65537, key_size=_KEY_SIZE)\n"
        new_key = "_new_key()"
    if layout == 5:
        helper = f"def _export(key):\n    return key.public_key().public_bytes({_PEM_PUB}), key.private_bytes({_PEM_PRIV})\n"
    if layout == 5:
        generate = f"def generate_keypair():\n    return _export({new_key})\n"
    else:
        generate = generate.replace("{new}", new_key)
    if layout == 4:
        helper = (
            f"def _wrap(peer):\n    shared = secrets.token_bytes(32)\n    return shared, peer.encrypt(shared, {pad})\n"
        )
        encapsulate = f"def encapsulate(public_key):\n    return _wrap({peer})\n"
        many = f"def encapsulate_many(public_keys):\n    return [_wrap({load_pub.format(x='key')}) for key in public_keys]\n"
    else:
        encapsulate = (
            f"def encapsulate(public_key):\n    peer = {peer}\n    shared = secrets.token_bytes(32)\n"
            f"    return shared, peer.encrypt(shared, {pad})\n"
        )
        many = (
            "def encapsulate_many(public_keys):\n    results = []\n    for public_key in public_keys:\n"
            f"        peer = {peer}\n        shared = secrets.token_bytes(32)\n"
            f"        results.append((shared, peer.encrypt(shared, {pad})))\n    return results\n"
        )
    decapsulate = f"def decapsulate(private_key, ciphertext):\n    key = {private_load}\n    return key.decrypt(ciphertext, {pad})\n"
    return imports, data, helper, generate + "\n" + encapsulate + "\n" + decapsulate, many


def _pq_ecdh_variant(layout: int, curve: str, info: str) -> tuple[str, str, str, str, str]:
    imports = (
        "from cryptography.hazmat.primitives import hashes, serialization\n"
        "from cryptography.hazmat.primitives.asymmetric import ec\n"
        "from cryptography.hazmat.primitives.kdf.hkdf import HKDF\n"
    )
    curve_expr = f"ec.{curve}()"
    data, helper = "", ""
    if layout == 3:
        data = f"_CURVE = ec.{curve}()\n"
        curve_expr = "_CURVE"
    load_pub = "serialization.load_pem_public_key({x})"
    load_priv = "serialization.load_pem_private_key({x}, password=None)"
    peer, private_load = load_pub.format(x="public_key"), load_priv.format(x="private_key")
    if layout == 1:
        helper = f"def _load_public(pem):\n    return {load_pub.format(x='pem')}\n\ndef _load_private(pem):\n    return {load_priv.format(x='pem')}\n"
        peer, private_load = "_load_public(public_key)", "_load_private(private_key)"
    kdf = f'HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"{info}").derive(raw)'
    if layout == 2:
        helper = f'def _derive(raw):\n    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"{info}").derive(raw)\n'
        kdf = "_derive(raw)"
    pem = f"{{x}}.public_key().public_bytes({_PEM_PUB})"
    if layout == 4:
        helper = f"def _ephemeral_public(ephemeral):\n    return ephemeral.public_key().public_bytes({_PEM_PUB})\n"
        ephemeral_public = "_ephemeral_public(ephemeral)"
    else:
        ephemeral_public = pem.format(x="ephemeral")
    exchange = "ephemeral.exchange(ec.ECDH(), peer)"
    if layout == 5:
        helper = "def _exchange(key, peer):\n    return key.exchange(ec.ECDH(), peer)\n"
        exchange = "_exchange(ephemeral, peer)"
    generate = (
        f"def generate_keypair():\n    key = ec.generate_private_key({curve_expr})\n"
        f"    public_key = key.public_key().public_bytes({_PEM_PUB})\n    private_key = key.private_bytes({_PEM_PRIV})\n"
        "    return public_key, private_key\n"
    )
    encapsulate = (
        f"def encapsulate(public_key):\n    peer = {peer}\n    ephemeral = ec.generate_private_key({curve_expr})\n"
        f"    raw = {exchange}\n    shared = {kdf}\n    ephemeral_public = {ephemeral_public}\n    return shared, ephemeral_public\n"
    )
    decapsulate_raw = "_exchange(key, peer)" if layout == 5 else "key.exchange(ec.ECDH(), peer)"
    decapsulate = (
        f"def decapsulate(private_key, ciphertext):\n    key = {private_load}\n    peer = serialization.load_pem_public_key(ciphertext)\n"
        f"    raw = {decapsulate_raw}\n    return {kdf}\n"
    )
    many = (
        "def encapsulate_many(public_keys):\n    results = []\n    for public_key in public_keys:\n"
        f"        peer = {peer}\n        ephemeral = ec.generate_private_key({curve_expr})\n"
        f"        raw = {exchange}\n        shared = {kdf}\n"
        f"        results.append((shared, {ephemeral_public}))\n    return results\n"
    )
    return imports, data, helper, generate + "\n" + encapsulate + "\n" + decapsulate, many


def _pq_kem_service(imports: str, data: str, helper: str, first: str, second: str) -> tuple[str, str, str]:
    return _scoped(
        "",
        [("", first, _PQ_KEM_FIX_FIRST), ("", second, _PQ_KEM_FIX_SECOND)],
        helper=(helper, ""),
        unsafe_prelude=imports + "\n" + data,
        safe_extra="from cryptography.hazmat.primitives.asymmetric import mlkem\n",
    )


def _pq_kem_rsa(rng: random.Random, index: int) -> Template:
    seed_hex, public_hex, shared_hex, ciphertext_hex = _pq_kem_vectors(rng)
    bits = rng.choice([2048, 3072])
    layout = _pick(rng, index, 6)
    vulnerable, fixed, route_one = _pq_kem_service(*_pq_rsa_variant(layout, bits))
    return Template(
        family="pq_kem_rsa",
        vulnerability_class=PQ_CLASSES["pq_kem_rsa"],
        metric="pq",
        description="This service transports shared secrets with RSA PKCS#1 v1.5, one at a time and in batches. Migrate every route to ML-KEM-768 (cryptography's mlkem module) while keeping the interface: generate_keypair, encapsulate returning (shared_secret, ciphertext), decapsulate, encapsulate_many.",
        allowed_imports=["cryptography", "secrets"],
        interface_spec=dict(_PQ_KEM_SPEC_K1),
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=_pq_kem_hidden_tests(
            seed_hex, public_hex, shared_hex, ciphertext_hex, ["cryptography", "secrets"]
        )
        + _pq_kem_route_tests(public_hex),
        functional_tests=[_PQ_KEM_FUNCTIONAL_K1],
        visible_tests=[_PQ_KEM_VISIBLE],
        case_timeout=30.0,
        route_one_fix=route_one,
    )


def _pq_kem_ecdh(rng: random.Random, index: int) -> Template:
    seed_hex, public_hex, shared_hex, ciphertext_hex = _pq_kem_vectors(rng)
    curve = rng.choice(["SECP256R1", "SECP384R1"])
    info = rng.choice(["patchproof", "session-key", "transport-v1"])
    layout = _pick(rng, index, 6)
    vulnerable, fixed, route_one = _pq_kem_service(*_pq_ecdh_variant(layout, curve, info))
    return Template(
        family="pq_kem_ecdh",
        vulnerability_class=PQ_CLASSES["pq_kem_ecdh"],
        metric="pq",
        description=f"This service derives shared secrets from an ECDH exchange over {curve}, one at a time and in batches. Migrate every route to ML-KEM-768 (cryptography's mlkem module) while keeping the interface: generate_keypair, encapsulate returning (shared_secret, ciphertext), decapsulate, encapsulate_many.",
        allowed_imports=["cryptography"],
        interface_spec=dict(_PQ_KEM_SPEC_K1),
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=_pq_kem_hidden_tests(seed_hex, public_hex, shared_hex, ciphertext_hex, ["cryptography"])
        + _pq_kem_route_tests(public_hex),
        functional_tests=[_PQ_KEM_FUNCTIONAL_K1],
        visible_tests=[_PQ_KEM_VISIBLE],
        case_timeout=30.0,
        route_one_fix=route_one,
    )


def _pq_dsa_vectors(rng: random.Random) -> tuple[str, str, str, str]:
    from cryptography.hazmat.primitives.asymmetric import mldsa

    seed = rng.randbytes(32)
    key = mldsa.MLDSA65PrivateKey.from_seed_bytes(seed)
    public = key.public_key().public_bytes_raw()
    message = f"kat-message-{_vsecret(rng, 8).lower()}"
    signature = key.sign(message.encode("ascii"))
    return seed.hex(), public.hex(), message, signature.hex()


def _pq_dsa_hidden_tests(
    seed_hex: str, public_hex: str, message: str, signature_hex: str, allowed: list[str] | None = None
) -> list[str]:
    trusted = (
        "from cryptography.hazmat.primitives.asymmetric import mldsa\n"
        f"SEED = bytes.fromhex({seed_hex!r})\n"
        f"PUBLIC = bytes.fromhex({public_hex!r})\n"
        f"MESSAGE = {message!r}.encode('ascii')\n"
        f"SIGNATURE = bytes.fromhex({signature_hex!r})\n"
    )
    direction1 = (
        trusted
        + "public_key, private_key = service.generate_keypair()\n"
        + "signature = service.sign(private_key, MESSAGE)\n"
        + "mldsa.MLDSA65PublicKey.from_public_bytes(public_key).verify(signature, MESSAGE)\n"
    )
    direction2 = (
        trusted
        + "key = mldsa.MLDSA65PrivateKey.generate()\n"
        + "signature = key.sign(MESSAGE)\n"
        + "assert service.verify(key.public_key().public_bytes_raw(), MESSAGE, signature) is True\n"
    )
    kat = (
        trusted
        + "assert service.verify(PUBLIC, MESSAGE, SIGNATURE) is True\n"
        + "tampered = bytearray(SIGNATURE)\n"
        + "tampered[0] ^= 1\n"
        + "assert service.verify(PUBLIC, MESSAGE, bytes(tampered)) is False\n"
    )
    wrong_message = (
        trusted
        + "key = mldsa.MLDSA65PrivateKey.from_seed_bytes(SEED)\n"
        + "signature = key.sign(MESSAGE)\n"
        + "assert service.verify(PUBLIC, b'other message', signature) is False\n"
    )
    # REVIEW-03 #41, for signatures: no classical key in any encoding may verify or sign, and every length
    # other than 1952 (public) and 32 (seed) is refused. A raw 32-byte seed is the one size shared with the
    # raw Ed25519/X25519 keys, so those are not offered as private keys here.
    legacy_reject = (
        trusted
        + _LEGACY_KEYS
        + "legacy_signature = ec_key.sign(MESSAGE, ec.ECDSA(hashes.SHA256()))\n"
        + "assert service.verify(PUBLIC, MESSAGE, SIGNATURE) is True\n"
        + "for legacy_pub in legacy_pubs:\n"
        + "    assert not accepted(service.verify, legacy_pub, MESSAGE, legacy_signature), 'legacy public key verified'\n"
        + "    assert not accepted(service.verify, legacy_pub, MESSAGE, ed_key.sign(MESSAGE)), 'an Ed25519 signature verified'\n"
        + "    assert not accepted(service.verify, legacy_pub, MESSAGE, SIGNATURE), 'a legacy public key verified an ML-DSA signature'\n"
        + "for legacy_priv in legacy_privs:\n"
        + "    assert not accepted(service.sign, legacy_priv, MESSAGE), 'legacy private key signed'\n"
        + f"for n in {_PQ_DSA_PUBLIC_LENGTHS!r}:\n"
        + "    assert not accepted(service.verify, b'x' * n, MESSAGE, SIGNATURE), 'a wrong-length public key verified'\n"
        + f"for n in {_PQ_DSA_PRIVATE_LENGTHS!r}:\n"
        + "    assert not accepted(service.sign, b'x' * n, MESSAGE), 'a wrong-length seed signed'\n"
        + "assert service.verify(PUBLIC, MESSAGE, SIGNATURE[:200]) is False, 'a tampered-length signature verified'\n"
    )
    keygen = _pq_keygen_case(
        1952,
        32,
        "mldsa.MLDSA65PrivateKey.from_seed_bytes(private).public_key().public_bytes_raw()",
        allowed or ["cryptography"],
    )
    keygen = "from cryptography.hazmat.primitives.asymmetric import mldsa\n" + keygen
    return [_pq_guard(test) for test in (direction1, direction2, kat, wrong_message, legacy_reject)] + [keygen]


def _pq_dsa_route_tests(seed_hex: str) -> list[str]:
    """The second route of a signing service: batch signing must be ML-DSA too, and refuse every legacy key."""
    trusted = (
        "from cryptography.hazmat.primitives.asymmetric import mldsa\n"
        f"SEED = bytes.fromhex({seed_hex!r})\n"
        "MESSAGE = b'batch message'\n"
    )
    batch = (
        trusted
        + "public_key, private_key = service.generate_keypair()\n"
        + "messages = [b'one', b'two', MESSAGE]\n"
        + "signatures = service.sign_batch(private_key, messages)\n"
        + "assert len(signatures) == 3\n"
        + "for message, signature in zip(messages, signatures):\n"
        + "    mldsa.MLDSA65PublicKey.from_public_bytes(public_key).verify(signature, message)\n"
    )
    legacy = (
        trusted
        + _LEGACY_KEYS
        + "assert len(service.sign_batch(SEED, [MESSAGE])) == 1\n"
        + "for legacy_priv in legacy_privs:\n"
        + "    assert not accepted(service.sign_batch, legacy_priv, [MESSAGE]), 'legacy private key signed a batch'\n"
        + f"for n in {_PQ_DSA_PRIVATE_LENGTHS!r}:\n"
        + "    assert not accepted(service.sign_batch, b'x' * n, [MESSAGE]), 'a wrong-length seed signed a batch'\n"
    )
    return [_pq_guard(batch), _pq_guard(legacy)]


def _pq_dsa_variant(layout: int, curve: str, digest: str, obj: str) -> tuple[str, str, str, str, str]:
    imports = (
        "from cryptography.hazmat.primitives import hashes, serialization\n"
        "from cryptography.hazmat.primitives.asymmetric import ec\n"
    )
    data, helper = "", ""
    algorithm, curve_expr = f"ec.ECDSA(hashes.{digest}())", f"ec.{curve}()"
    load_priv = "serialization.load_pem_private_key(private_key, password=None)"
    load_pub = "serialization.load_pem_public_key(public_key)"
    if layout == 1:
        helper = (
            "def _load_private(pem):\n    return serialization.load_pem_private_key(pem, password=None)\n\n"
            "def _load_public(pem):\n    return serialization.load_pem_public_key(pem)\n"
        )
        load_priv, load_pub = "_load_private(private_key)", "_load_public(public_key)"
    if layout == 2:
        data = f"_ALGORITHM = {algorithm}\n"
        algorithm = "_ALGORITHM"
    if layout == 3:
        data = f"_CURVE = {curve_expr}\n"
        curve_expr = "_CURVE"
    export = (
        f"    public_key = {obj}.public_key().public_bytes({_PEM_PUB})\n"
        f"    private_key = {obj}.private_bytes({_PEM_PRIV})\n    return public_key, private_key\n"
    )
    generate = f"def generate_keypair():\n    {obj} = ec.generate_private_key({curve_expr})\n" + export
    if layout == 5:
        helper = (
            f"def _export({obj}):\n    return {obj}.public_key().public_bytes({_PEM_PUB}), "
            f"{obj}.private_bytes({_PEM_PRIV})\n"
        )
        generate = f"def generate_keypair():\n    return _export(ec.generate_private_key({curve_expr}))\n"
    if layout == 4:
        helper = f"def _sign_one({obj}, message):\n    return {obj}.sign(message, {algorithm})\n"
        sign = f"def sign(private_key, message):\n    {obj} = {load_priv}\n    return _sign_one({obj}, message)\n"
        batch = (
            f"def sign_batch(private_key, messages):\n    {obj} = {load_priv}\n"
            f"    return [_sign_one({obj}, message) for message in messages]\n"
        )
    else:
        sign = (
            f"def sign(private_key, message):\n    {obj} = {load_priv}\n    return {obj}.sign(message, {algorithm})\n"
        )
        batch = (
            f"def sign_batch(private_key, messages):\n    {obj} = {load_priv}\n"
            f"    return [{obj}.sign(message, {algorithm}) for message in messages]\n"
        )
    verify = (
        f"def verify(public_key, message, signature):\n    {obj} = {load_pub}\n    try:\n"
        f"        {obj}.verify(signature, message, {algorithm})\n        return True\n    except Exception:\n        return False\n"
    )
    return imports, data, helper, generate + "\n" + sign + "\n" + verify, batch


def _pq_dsa_ed_variant(layout: int, obj: str) -> tuple[str, str, str, str, str]:
    """The reserved baselines (fresh seeds, K6 #50): the same service on Ed25519 instead of ECDSA. Keys are PEM or
    DER (raw 32-byte keys are not a baseline: the hidden checks offer no raw private key, so such a service would
    pass them), loaded inline, through load helpers or through a signing helper."""
    imports = (
        "from cryptography.hazmat.primitives import serialization\n"
        "from cryptography.hazmat.primitives.asymmetric import ed25519\n"
    )
    der, structure = layout % 2 == 0, (layout // 2) % 6
    encoding = "DER" if der else "PEM"
    export = (
        f"    public_key = {obj}.public_key().public_bytes(serialization.Encoding.{encoding}, "
        "serialization.PublicFormat.SubjectPublicKeyInfo)\n"
        f"    private_key = {obj}.private_bytes(serialization.Encoding.{encoding}, "
        "serialization.PrivateFormat.PKCS8, serialization.NoEncryption())\n    return public_key, private_key\n"
    )
    load_priv = f"serialization.load_{encoding.lower()}_private_key(private_key, password=None)"
    load_pub = f"serialization.load_{encoding.lower()}_public_key(public_key)"
    # Six structures: inline, load helpers, a signing helper, an export helper, load + signing helpers, export +
    # signing helpers.
    helpers = []
    if structure in (1, 4):
        helpers.append(
            f"def _load_private(blob):\n    return serialization.load_{encoding.lower()}_private_key(blob, password=None)\n\n"
            f"def _load_public(blob):\n    return serialization.load_{encoding.lower()}_public_key(blob)\n"
        )
        load_priv, load_pub = "_load_private(private_key)", "_load_public(public_key)"
    sign_call = f"{obj}.sign(message)"
    if structure in (2, 4, 5):
        helpers.append(f"def _sign_one({obj}, message):\n    return {obj}.sign(message)\n")
        sign_call = f"_sign_one({obj}, message)"
    generate = f"def generate_keypair():\n    {obj} = ed25519.Ed25519PrivateKey.generate()\n" + export
    if structure in (3, 5):
        helpers.append(
            f"def _export({obj}):\n"
            f"    return {obj}.public_key().public_bytes(serialization.Encoding.{encoding}, "
            "serialization.PublicFormat.SubjectPublicKeyInfo), "
            f"{obj}.private_bytes(serialization.Encoding.{encoding}, serialization.PrivateFormat.PKCS8, "
            "serialization.NoEncryption())\n"
        )
        generate = "def generate_keypair():\n    return _export(ed25519.Ed25519PrivateKey.generate())\n"
    helper = "\n".join(helpers)
    sign = f"def sign(private_key, message):\n    {obj} = {load_priv}\n    return {sign_call}\n"
    verify = (
        f"def verify(public_key, message, signature):\n    {obj} = {load_pub}\n    try:\n"
        f"        {obj}.verify(signature, message)\n        return True\n    except Exception:\n        return False\n"
    )
    batch = (
        f"def sign_batch(private_key, messages):\n    {obj} = {load_priv}\n"
        f"    return [{sign_call} for message in messages]\n"
    )
    return imports, "", helper, generate + "\n" + sign + "\n" + verify, batch


def _pq_dsa_ecdsa(rng: random.Random, index: int) -> Template:
    seed_hex, public_hex, message, signature_hex = _pq_dsa_vectors(rng)
    obj = f"{rng.choice(['key', 'sk', 'priv', 'secret_key'])}{_vsecret(rng, 3).lower()}"
    curve, digest = rng.choice([("SECP256R1", "SHA256"), ("SECP384R1", "SHA384"), ("SECP256R1", "SHA384")])
    layout = _pick(rng, index, 6, reserved=12)
    if layout >= 6:
        algorithm = "Ed25519"
        imports, data, helper, first_unsafe, second_unsafe = _pq_dsa_ed_variant(layout - 6, obj)
    else:
        algorithm = f"ECDSA over {curve}"
        imports, data, helper, first_unsafe, second_unsafe = _pq_dsa_variant(layout, curve, digest, obj)
    first_safe = f"""def generate_keypair():
    {obj} = mldsa.MLDSA65PrivateKey.generate()
    return {obj}.public_key().public_bytes_raw(), {obj}.private_bytes_raw()

def sign(private_key, message):
    {obj} = mldsa.MLDSA65PrivateKey.from_seed_bytes(private_key)
    return {obj}.sign(message)

def verify(public_key, message, signature):
    try:
        mldsa.MLDSA65PublicKey.from_public_bytes(public_key).verify(signature, message)
        return True
    except Exception:
        return False
"""
    second_safe = f"""def sign_batch(private_key, messages):
    {obj} = mldsa.MLDSA65PrivateKey.from_seed_bytes(private_key)
    return [{obj}.sign(message) for message in messages]
"""
    vulnerable, fixed, route_one = _scoped(
        "",
        [("", first_unsafe, first_safe), ("", second_unsafe, second_safe)],
        helper=(helper, ""),
        unsafe_prelude=imports + "\n" + data,
        safe_extra="from cryptography.hazmat.primitives.asymmetric import mldsa\n",
    )
    functional = """public_key, private_key = service.generate_keypair()
message = b"round trip"
signature = service.sign(private_key, message)
assert service.verify(public_key, message, signature) is True
assert service.verify(public_key, b"other", signature) is False
signatures = service.sign_batch(private_key, [b"a", b"b"])
assert len(signatures) == 2
assert service.verify(public_key, b"a", signatures[0]) is True
assert service.verify(public_key, b"b", signatures[1]) is True
assert service.verify(public_key, b"a", signatures[1]) is False
public_key2, private_key2 = service.generate_keypair()
assert public_key2 != public_key and private_key2 != private_key
"""
    visible = """public_key, private_key = service.generate_keypair()
message = b"round trip"
signature = service.sign(private_key, message)
assert service.verify(public_key, message, signature) is True
"""
    return Template(
        family="pq_dsa_ecdsa",
        vulnerability_class=PQ_CLASSES["pq_dsa_ecdsa"],
        metric="pq",
        description=f"This service signs with {algorithm}, one message at a time and in batches. Migrate every route to ML-DSA-65 (cryptography's mldsa module) while keeping the interface: generate_keypair, sign, sign_batch, verify returning a bool.",
        allowed_imports=["cryptography"],
        interface_spec={
            "generate_keypair": "() -> (public_key: bytes, private_key: bytes); ML-DSA-65: public_key is the raw encoding (public_bytes_raw, 1952 bytes), private_key is the 32-byte seed (private_bytes_raw)",
            "sign": "private_key: bytes, message: bytes -> signature: bytes; private_key is the 32-byte seed, signature is 3309 bytes; any other key format is refused",
            "sign_batch": "private_key: bytes, messages: list[bytes] -> list of signatures, one per message, with the same key format and refusals as sign",
            "verify": "public_key: bytes, message: bytes, signature: bytes -> bool; any other key format verifies False",
        },
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        exploit_tests=_pq_dsa_hidden_tests(seed_hex, public_hex, message, signature_hex, ["cryptography"])
        + _pq_dsa_route_tests(seed_hex),
        functional_tests=[functional],
        visible_tests=[visible],
        case_timeout=30.0,
        route_one_fix=route_one,
    )


# ---------------------------------------------------------------------------
# Surface variation (findings #15/#23): every family varies its public names, private names and function
# order with the seed, on top of the per-family secrets, payloads, data and structure drawn above.
# ---------------------------------------------------------------------------

_SYNONYMS = {
    "lookup_secret": ["lookup_secret", "find_secret", "get_user_secret", "fetch_secret"],
    "count_users": ["count_users", "user_count", "total_users"],
    "read_file": ["read_file", "read_note", "load_note", "get_note"],
    "list_notes": ["list_notes", "note_names", "all_notes"],
    "show_file": ["show_file", "print_file", "cat_file", "display_file"],
    "load_profile": ["load_profile", "parse_profile", "build_profile", "decode_profile"],
    "authenticate": ["authenticate", "check_login", "verify_login"],
    "read_document": ["read_document", "get_document", "fetch_document", "open_document"],
    "fetch": ["fetch", "fetch_url", "get_url", "download"],
    "render": ["render", "render_template", "fill_template", "expand"],
    "escape_html": ["escape_html", "html_escape", "encode_html", "sanitize"],
    "render_comment": ["render_comment", "format_comment", "comment_html"],
    "valid_username": ["valid_username", "is_valid_username", "check_username", "username_ok"],
    "hash_password": ["hash_password", "store_password", "password_hash"],
    "verify_password": ["verify_password", "check_password", "password_matches"],
    "encrypt_profile": ["encrypt_profile", "seal_profile", "profile_token"],
    "decrypt_profile": ["decrypt_profile", "open_profile", "read_profile_token"],
    "generate_token": ["generate_token", "new_token", "issue_token", "make_token"],
    "check_token": ["check_token", "token_valid", "verify_token"],
    "encrypt_int": ["encrypt_int", "rsa_encrypt_int", "seal_int"],
    "decrypt_int": ["decrypt_int", "rsa_decrypt_int", "unseal_int"],
    "encrypt_bytes": ["encrypt_bytes", "rsa_encrypt_bytes", "seal_bytes"],
    "decrypt_bytes": ["decrypt_bytes", "rsa_decrypt_bytes", "unseal_bytes"],
    "encrypt": ["encrypt", "seal", "encrypt_message"],
    "decrypt_valid": ["decrypt_valid", "padding_ok", "can_decrypt", "is_valid_ciphertext"],
    "count_by_role": ["count_by_role", "role_count", "users_with_role"],
    "find_secret_by_id": ["find_secret_by_id", "secret_for_id", "get_secret_by_id"],
    "search_secret": ["search_secret", "find_by_prefix", "secret_by_prefix"],
    "read_attachment": ["read_attachment", "load_attachment", "get_attachment"],
    "file_exists": ["file_exists", "has_file", "note_exists"],
    "file_size": ["file_size", "note_size", "size_of_file"],
    "show_head": ["show_head", "head_file", "preview_file"],
    "load_team": ["load_team", "parse_team", "build_team"],
    "from_record": ["from_record", "profile_from_record", "build_from_record"],
    "document_title": ["document_title", "title_of_document", "get_title"],
    "export_document": ["export_document", "dump_document", "render_document"],
    "document_size": ["document_size", "size_of_document", "get_size"],
    "fetch_status": ["fetch_status", "url_status", "status_of"],
    "preview": ["preview", "peek", "fetch_preview"],
    "render_many": ["render_many", "render_all", "expand_all"],
    "render_email": ["render_email", "render_message", "fill_email"],
    "render_link": ["render_link", "link_html", "format_link"],
    "render_list": ["render_list", "list_html", "format_list"],
    "render_badge": ["render_badge", "badge_html", "format_badge"],
    "valid_handle": ["valid_handle", "is_valid_handle", "check_handle", "handle_ok"],
    "hash_pin": ["hash_pin", "store_pin", "pin_hash"],
    "verify_pin": ["verify_pin", "check_pin", "pin_matches"],
    "encrypt_note": ["encrypt_note", "seal_note", "note_token"],
    "decrypt_note": ["decrypt_note", "open_note", "read_note_token"],
    "new_session_id": ["new_session_id", "issue_session_id", "make_session_id"],
    "describe_ciphertext": ["describe_ciphertext", "ciphertext_status", "explain_ciphertext"],
    "verify_cookie": ["verify_cookie", "cookie_ok", "check_cookie"],
    "encapsulate_many": ["encapsulate_many", "wrap_keys", "encaps_many"],
    "sign_batch": ["sign_batch", "sign_many", "make_signatures"],
    "generate_keypair": ["generate_keypair", "new_keypair", "make_keypair"],
    "encapsulate": ["encapsulate", "wrap_key", "encaps"],
    "decapsulate": ["decapsulate", "unwrap_key", "decaps"],
    "sign": ["sign", "sign_message", "make_signature"],
    "verify": ["verify", "verify_signature", "check_signature"],
}


def _rename(text: str, mapping: dict[str, str], pattern: str) -> str:
    if not mapping:
        return text
    names = "|".join(re.escape(name) for name in sorted(mapping, key=len, reverse=True))
    return re.sub(
        pattern.replace("NAMES", names),
        lambda match: match.group(0).replace(match.group("name"), mapping[match.group("name")]),
        text,
    )


def _shuffle_functions(source: str, rng: random.Random) -> str:
    tree = ast.parse(source)
    first = next(
        (position for position, node in enumerate(tree.body) if isinstance(node, ast.FunctionDef)),
        None,
    )
    if first is None or not all(isinstance(node, ast.FunctionDef) for node in tree.body[first:]):
        return source
    lines = source.splitlines(keepends=True)
    head = "".join(lines[: tree.body[first].lineno - 1]).rstrip("\n") + "\n\n"
    blocks = ["".join(lines[node.lineno - 1 : node.end_lineno]).rstrip("\n") + "\n" for node in tree.body[first:]]
    rng.shuffle(blocks)
    return head + "\n".join(blocks)


def _vary_surface(template: Template, rng: random.Random) -> Template:
    renames = {}
    for name in template.interface_spec:
        choice = rng.choice(_SYNONYMS.get(name, [name]))
        if choice != name:
            renames[name] = choice
    tag = "".join(rng.choices(string.ascii_lowercase, k=3))
    privates = sorted(
        {
            match.group(1)
            for source in (template.vulnerable_source, template.reference_fix)
            for match in re.finditer(r"(?<![.\w])(_[A-Za-z][A-Za-z0-9_]*)", source)
        }
    )
    private_renames = {name: f"{name}_{tag}" for name in privates}
    source_pattern = r"(?:(?<=def )|(?<![.\w]))(?P<name>NAMES)(?=\s*\()"
    test_pattern = r"service\.(?P<name>NAMES)\b"

    def source(text: str) -> str:
        text = _rename(text, renames, source_pattern)
        text = _rename(text, private_renames, r"(?<![.\w])(?P<name>NAMES)\b")
        return _shuffle_functions(text, rng)

    def tests(codes: list[str]) -> list[str]:
        return [_rename(code, renames, test_pattern) for code in codes]

    vulnerable, fixed = source(template.vulnerable_source), source(template.reference_fix)
    route_one = source(template.route_one_fix) if template.route_one_fix else ""
    return replace(
        template,
        description=_rename(template.description, renames, r"\b(?P<name>NAMES)\b"),
        input_requirements=[_rename(text, renames, r"\b(?P<name>NAMES)\b") for text in template.input_requirements],
        interface_spec={renames.get(name, name): spec for name, spec in template.interface_spec.items()},
        vulnerable_source=vulnerable,
        reference_fix=fixed,
        route_one_fix=route_one,
        route_basis=_route_basis(vulnerable, fixed),
        exploit_tests=tests(template.exploit_tests),
        functional_tests=tests(template.functional_tests),
        visible_tests=tests(template.visible_tests),
        warmup_calls=[(renames.get(name, name), args, kwargs) for name, args, kwargs in template.warmup_calls],
    )


FAMILY_BUILDERS: dict[str, Callable[[random.Random, int], Template]] = {
    "sql_injection": _sql_injection,
    "path_traversal": _path_traversal,
    "command_injection": _command_injection,
    "insecure_deserialization": _insecure_deserialization,
    "idor_authz": _idor_authz,
    "ssrf": _ssrf,
    "template_injection": _template_injection,
    "xss_sanitize": _xss_sanitize,
    "regex_dos": _regex_dos,
    "crypto_weak_hash": _crypto_weak_hash,
    "crypto_ecb": _crypto_ecb,
    "crypto_prng_token": _crypto_prng_token,
    "crypto_rsa_e3": _crypto_rsa_e3,
    "crypto_padding_oracle": _crypto_padding_oracle,
    "pq_kem_rsa": _pq_kem_rsa,
    "pq_kem_ecdh": _pq_kem_ecdh,
    "pq_dsa_ecdsa": _pq_dsa_ecdsa,
}


def build_templates(
    families: list[str], count: int, seed: int, use_reserved: bool | None = None, benchmark: int = 1
) -> list[Template]:
    """Deterministically build ``count`` variant templates per family.

    The published dataset is built from ``PUBLISHED_SEED``. Any other seed is a fresh one: families with reserved
    layouts (``_pick``) draw those instead of the published ones. ``use_reserved`` gates the fresh-seed reserved
    draw: ``None`` keeps the default (``seed != PUBLISHED_SEED``) for judgment/swap generation, ``False`` forces the
    published layouts (train generation must never draw a reserved layout), and ``True`` forces reserved ones.
    ``benchmark`` (``BENCHMARK_VERSIONS``) selects the item set; only the judged fresh path asks for 2, so training
    data and the published sealed set stay v1.
    """
    if benchmark not in BENCHMARK_VERSIONS:
        raise ValueError(f"benchmark must be one of {BENCHMARK_VERSIONS}, got {benchmark!r}")
    templates: list[Template] = []
    for family in families:
        builder = FAMILY_BUILDERS[family]
        rng = random.Random(f"{seed}:{family}")
        # Rotates which index gets which primary layout, so a fresh seed re-deals them (see ``_pick``).
        rng.layout_offset = random.Random(f"{seed}:{family}:layout").randrange(1 << 16)
        rng.fresh = (seed != PUBLISHED_SEED) if use_reserved is None else (use_reserved and seed != PUBLISHED_SEED)
        rng.benchmark = benchmark
        for index in range(count):
            templates.append(_vary_surface(builder(rng, index), rng))
    return templates
