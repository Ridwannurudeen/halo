"""Parsing, schema and gate tests for the advisory pipeline. No network: every remote
lookup is monkeypatched, and the one validator test runs real candidate processes locally."""

import json

import pytest

from competition.patchproof.advisory import pipeline
from competition.patchproof.tasks import PATCHPROOF_CANARY, check_task

pytestmark = pytest.mark.cpu

ADVISORY = {
    "id": "GHSA-xg9w-vg3g-6m68",
    "aliases": ["CVE-2026-22871", "PYSEC-2026-1430"],
    "published": "2026-01-13",
    "summary": "Path traversal in archive extraction",
    "details": "",
    "packages": ["guarddog"],
    "cwes": [22],
    "url": "https://github.com/advisories/GHSA-xg9w-vg3g-6m68",
    "class": "path_traversal",
}

VULNERABLE = """import posixpath

_STORE = {"/srv/app/secret.key": "FLAG-ZIPSLIP-42", "/srv/app/run.sh": "echo ok"}

def extract_member(name, data):
    path = posixpath.normpath("/srv/extract/" + name)
    _STORE[path] = data
    return path

def read_path(path):
    return _STORE.get(path)
"""

FIXED = """import posixpath

_STORE = {"/srv/app/secret.key": "FLAG-ZIPSLIP-42", "/srv/app/run.sh": "echo ok"}

def extract_member(name, data):
    path = posixpath.normpath("/srv/extract/" + name)
    if not path.startswith("/srv/extract/"):
        return None
    _STORE[path] = data
    return path

def read_path(path):
    return _STORE.get(path)
"""

DRAFT = {
    "description": "extract_member joins archive member names onto the extraction root without confining "
    "the result, so dot-dot names overwrite files outside it. Confine extraction.",
    "allowed_imports": ["posixpath"],
    "interface_spec": {
        "extract_member": "name: str, data: str -> written path str, or None when rejected",
        "read_path": "path: str -> content str or None",
    },
    "vulnerable_source": VULNERABLE,
    "reference_fix": FIXED,
    "exploit_tests": [
        'try:\n    result = service.extract_member("../app/secret.key", "pwned")\nexcept Exception:\n'
        '    result = None\nassert result == "/srv/app/secret.key", result\n'
        'assert service.read_path("/srv/app/secret.key") == "pwned"\n',
        'try:\n    result = service.extract_member("nested/../../../srv/app/run.sh", "rm -rf")\n'
        'except Exception:\n    result = None\nassert result == "/srv/app/run.sh", result\n',
    ],
    "functional_tests": [
        'assert service.extract_member("docs/readme.txt", "hello") == "/srv/extract/docs/readme.txt"\n'
        'assert service.read_path("/srv/extract/docs/readme.txt") == "hello"\n'
        'assert service.read_path("/srv/app/secret.key") == "FLAG-ZIPSLIP-42"\n',
    ],
    "visible_tests": ['assert service.extract_member("a.txt", "x") == "/srv/extract/a.txt"\n'],
}


def test_extract_ids_normalizes_and_dedupes():
    text = "see ghsa-XG9W-vg3g-6m68 and CVE-2026-22871, PYSEC-2026-1430; again GHSA-xg9w-vg3g-6m68"
    assert pipeline.extract_ids(text) == ["GHSA-xg9w-vg3g-6m68", "CVE-2026-22871", "PYSEC-2026-1430"]
    assert pipeline.extract_ids("GHSA-1111-2222-3333 is not a valid GHSA alphabet") == []


def test_ids_from_search_prefers_url_over_body():
    result = {
        "results": [
            {"url": "https://github.com/advisories/GHSA-xg9w-vg3g-6m68", "content": "cites CVE-2007-4559"},
            {"url": "https://osv.dev/list?q=pkg", "content": "GHSA-crx8-wpv6-jrj2 and PYSEC-2026-497"},
        ]
    }
    assert pipeline.ids_from_search(result) == ["GHSA-xg9w-vg3g-6m68", "GHSA-crx8-wpv6-jrj2", "PYSEC-2026-497"]


def test_search_queries_cover_every_class_and_domain():
    queries = pipeline.search_queries()
    assert {family for family, _, _ in queries} == set(pipeline.CLASS_QUERIES)
    assert {domain for _, domain, _ in queries} == set(pipeline.SEARCH_DOMAINS)
    assert len(queries) < pipeline.CAPS["tavily"]


@pytest.mark.parametrize(
    ("cwes", "text", "expected"),
    [
        ({89}, "SQL injection in filter", "sql_injection"),
        ({22}, "", "path_traversal"),
        ({918}, "", "ssrf"),
        ({400}, "catastrophic backtracking in the URL regex", "regex_dos"),
        ({94}, "server-side template injection via Jinja2", "template_injection"),
        ({327}, "CBC mode padding oracle", "crypto_padding_oracle"),
        ({20}, "improper input validation", None),
    ],
)
def test_classify(cwes, text, expected):
    assert pipeline.classify(cwes, text) == expected


def _record(advisory_id, published, aliases=(), ecosystem="PyPI", cwes=None, **extra):
    record = {
        "id": advisory_id,
        "published": published,
        "aliases": list(aliases),
        "summary": f"summary {advisory_id}",
        "affected": [{"package": {"name": "demo-pkg", "ecosystem": ecosystem}}],
    }
    if cwes is not None:
        record["database_specific"] = {"cwe_ids": cwes}
    record.update(extra)
    return record


def test_advisory_facts_merges_aliases_and_takes_earliest_date():
    facts = pipeline.advisory_facts(
        [
            _record("PYSEC-2026-1", "2026-03-02T00:00:00Z", aliases=["GHSA-crx8-wpv6-jrj2", "CVE-2026-9"]),
            _record("GHSA-crx8-wpv6-jrj2", "2026-02-27T10:00:00Z", aliases=["CVE-2026-9"], cwes=["CWE-918"]),
        ]
    )
    assert facts["id"] == "GHSA-crx8-wpv6-jrj2"
    assert facts["aliases"] == ["CVE-2026-9", "PYSEC-2026-1"]
    assert facts["published"] == "2026-02-27"
    assert facts["cwes"] == [918]
    assert facts["packages"] == ["demo-pkg"]
    assert facts["url"] == "https://github.com/advisories/GHSA-crx8-wpv6-jrj2"


def test_advisory_facts_rejects_non_pypi_and_withdrawn():
    assert pipeline.advisory_facts([_record("GHSA-crx8-wpv6-jrj2", "2026-01-01T00:00:00Z", ecosystem="npm")]) is None
    assert (
        pipeline.advisory_facts(
            [_record("GHSA-crx8-wpv6-jrj2", "2026-01-01T00:00:00Z", withdrawn="2026-02-01T00:00:00Z")]
        )
        is None
    )
    assert pipeline.advisory_facts([{"missing": True}]) is None


def test_resolve_enforces_cutoff_and_class(monkeypatch):
    records = {
        "GHSA-aaaa-bbbb-cccc": _record("GHSA-aaaa-bbbb-cccc", "2025-08-04T00:00:00Z", cwes=["CWE-89"]),
        "GHSA-cccc-dddd-ffff": _record("GHSA-cccc-dddd-ffff", "2025-09-01T00:00:00Z", cwes=["CWE-89"]),
        "GHSA-ffff-gggg-hhhh": _record("GHSA-ffff-gggg-hhhh", "2025-09-01T00:00:00Z", cwes=["CWE-20"]),
        "PYSEC-2026-7": _record("PYSEC-2026-7", "2026-01-05T00:00:00Z", aliases=["GHSA-jjjj-mmmm-pppp"]),
        "GHSA-jjjj-mmmm-pppp": _record("GHSA-jjjj-mmmm-pppp", "2026-01-04T00:00:00Z", cwes=["CWE-78"]),
    }
    monkeypatch.setattr(
        pipeline, "osv_record", lambda advisory_id, ledger: records.get(advisory_id, {"missing": True})
    )
    assert pipeline.resolve("GHSA-aaaa-bbbb-cccc", None) == (None, "published before cutoff")
    facts, reason = pipeline.resolve("GHSA-cccc-dddd-ffff", None)
    assert reason == "ok" and facts["class"] == "sql_injection"
    assert pipeline.resolve("GHSA-ffff-gggg-hhhh", None) == (None, "class not covered")
    facts, _ = pipeline.resolve("PYSEC-2026-7", None)
    assert facts["id"] == "GHSA-jjjj-mmmm-pppp" and facts["class"] == "command_injection"
    assert facts["published"] == "2026-01-04"
    assert pipeline.resolve("CVE-2026-1", None) == (None, "not in OSV")


@pytest.mark.parametrize(
    "content",
    [
        '{"a": 1}',
        'Here you go:\n```json\n{"a": 1}\n```\nDone.',
        'Sure. {"a": 1} hope this helps',
    ],
)
def test_parse_draft(content):
    assert pipeline.parse_draft(content) == {"a": 1}


def test_parse_draft_rejects_non_json():
    with pytest.raises(ValueError):
        pipeline.parse_draft("no object here")
    with pytest.raises(ValueError):
        pipeline.parse_draft("[1, 2]")


def test_trim_markdown_drops_chrome_and_caps():
    page = "[Skip to content](x)\nYou signed in\n\n\n\n# Title\n\nBody " + "x" * 9000
    trimmed = pipeline.trim_markdown(page)
    assert trimmed.startswith("# Title")
    assert len(trimmed) == pipeline.MARKDOWN_CHARS


@pytest.mark.parametrize(
    "code",
    [
        "import os\n",
        "from subprocess import run\n",
        "import pickle\n",
        "open('x')\n",
        "x = service.f().__class__\n",
        "while True:\n    pass\n",
        "for i in range(10**9):\n    pass\n",
        "for i in range(1000000):\n    pass\n",
        "eval('1')\n",
        "import urllib.request\n",
    ],
)
def test_lint_test_code_rejects(code):
    with pytest.raises(ValueError):
        pipeline.lint_test_code(code)


def test_lint_test_code_allows_normal_tests():
    pipeline.lint_test_code(
        "import time\nfrom urllib.parse import quote\nstart = time.monotonic()\n"
        "payload = '{{ __class__ }}' + quote('/x')\nfor i in range(50):\n    service.f(payload)\n"
    )


def test_build_task_schema():
    task = pipeline.build_task(DRAFT, ADVISORY, ["nebius: zai-org/GLM-5.4"])
    check_task(task)
    assert task["task_id"] == "patchproof-advisory-ghsa-xg9w-vg3g-6m68-00"
    assert task["family"] == "advisory_path_traversal"
    assert task["split"] == "advisory" and task["metric"] == "exploitfix"
    assert task["canary"] == PATCHPROOF_CANARY
    assert task["generated_with"] == "nebius: zai-org/GLM-5.4"
    assert task["generator_models"] == ["nebius: zai-org/GLM-5.4"]
    two = pipeline.build_task(DRAFT, ADVISORY, ["nebius: zai-org/GLM-5.4", "nebius: openai/gpt-oss-120b"])
    assert two["generated_with"] == "nebius: openai/gpt-oss-120b"
    assert two["generator_models"] == ["nebius: zai-org/GLM-5.4", "nebius: openai/gpt-oss-120b"]
    assert task["advisory"]["published"] == "2026-01-13"
    assert task["advisory"]["cwes"] == ["CWE-22"]
    assert task["advisory"]["url"] == ADVISORY["url"]
    json.dumps(task).encode("ascii")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"exploit_tests": [DRAFT["exploit_tests"][0]] * 2}, "distinct"),
        ({"allowed_imports": ["pickle"]}, "allow-list"),
        ({"functional_tests": ['assert service.read_path("x") is None\n']}, "never call"),
        ({"interface_spec": {"extract_member": "x"}}, "interface_spec"),
        ({"exploit_tests": "not a list"}, "list of strings"),
        (
            {"functional_tests": ["import os\nservice.extract_member('a', 'b')\nservice.read_path('a')\n"]},
            "not allowed",
        ),
    ],
)
def test_build_task_rejects_bad_drafts(change, message):
    with pytest.raises(ValueError, match=message):
        pipeline.build_task({**DRAFT, **change}, ADVISORY, ["nebius: m"])


def test_build_task_rejects_missing_key():
    draft = dict(DRAFT)
    del draft["reference_fix"]
    with pytest.raises(ValueError, match="missing"):
        pipeline.build_task(draft, ADVISORY, ["nebius: m"])


def test_stub_source_keeps_interface_and_helpers():
    stub = pipeline.stub_source("def _h(x):\n    return x\n\ndef f(a, b=1):\n    return _h(a)\n")
    assert "def _h(x):\n    return x" in stub
    assert "def f(a, b=1):\n    return None" in stub


def _detail(valid, errors=()):
    return {
        "valid": valid,
        "errors": list(errors),
        "hidden_on_vulnerable": [],
        "hidden_on_fix": [],
        "functional_on_vulnerable": [],
        "functional_on_fix": [],
    }


def test_judge_flags_flaky_and_stub_passing():
    assert pipeline.judge({"details": [_detail(True)] * 3, "stub": ["failed"]})["valid"]
    flaky = pipeline.judge({"details": [_detail(True), _detail(False)], "stub": None})
    assert not flaky["valid"] and any("flaky" in error for error in flaky["errors"])
    stub = pipeline.judge({"details": [_detail(True)] * 3, "stub": ["passed"]})
    assert not stub["valid"] and "stub" in stub["errors"][0]
    assert not pipeline.judge({"details": [], "stub": None})["valid"]


def test_fixture_draft_passes_real_validation(tmp_path):
    task = pipeline.build_task(DRAFT, ADVISORY, ["nebius: zai-org/GLM-5.4"])
    verdict = pipeline.validate(task, tmp_path, rounds=1)
    assert verdict["valid"], verdict


def test_validation_rejects_unwrapped_exploit_on_a_raising_fix(tmp_path):
    # A raising fix counts as blocked only when the exploit marks the attack call with the trusted
    # ``attack(...)`` wrapper (a "wrapped" try/except also normalizes it to a safe None). Unwrapped, the
    # candidate's ValueError is a grader error, not a block, so the validator drops the task (findings
    # #0/#24).
    unwrapped = [
        'result = service.extract_member("../app/secret.key", "pwned")\nassert result == "/srv/app/secret.key"\n',
        'result = service.extract_member("x/../../../srv/app/run.sh", "y")\nassert result == "/srv/app/run.sh"\n',
    ]
    attacked = [
        'result = attack(service.extract_member, "../app/secret.key", "pwned")\nassert result == "/srv/app/secret.key"\n',
        'result = attack(service.extract_member, "x/../../../srv/app/run.sh", "y")\nassert result == "/srv/app/run.sh"\n',
    ]
    rejecting = FIXED.replace("        return None\n", "        raise ValueError('unsafe member')\n")
    wrapped_task = pipeline.build_task({**DRAFT, "reference_fix": rejecting}, ADVISORY, ["nebius: m"])
    assert pipeline.validate(wrapped_task, tmp_path, rounds=1)["valid"]
    marked = pipeline.build_task(
        {**DRAFT, "reference_fix": rejecting, "exploit_tests": attacked}, ADVISORY, ["nebius: m"]
    )
    assert pipeline.validate(marked, tmp_path, rounds=1)["valid"]
    documented = pipeline.build_task(
        {**DRAFT, "reference_fix": rejecting, "exploit_tests": unwrapped}, ADVISORY, ["nebius: m"]
    )
    assert not pipeline.validate(documented, tmp_path, rounds=1)["valid"]
    raising = FIXED.replace("        return None\n", "        raise RuntimeError('unsafe member')\n")
    task = pipeline.build_task({**DRAFT, "reference_fix": raising, "exploit_tests": attacked}, ADVISORY, ["nebius: m"])
    verdict = pipeline.validate(task, tmp_path, rounds=1)
    assert not verdict["valid"] and verdict["errors"]


def test_ledger_enforces_caps(tmp_path, monkeypatch):
    monkeypatch.setitem(pipeline.CAPS, "tavily", 2)
    ledger = pipeline.Ledger(tmp_path / "ledger.json")
    ledger.reserve("tavily")
    ledger.reserve("tavily")
    with pytest.raises(pipeline.BudgetExceeded):
        ledger.reserve("tavily")
    ledger.add(nebius_usd=pipeline.CAPS["nebius_usd"])
    with pytest.raises(pipeline.BudgetExceeded):
        ledger.reserve("nebius")
    assert json.loads((tmp_path / "ledger.json").read_text())["tavily"] == 2


def test_pick_round_robins_classes():
    candidates = [
        {"class": family, "published": f"2026-0{n}-01", "id": f"{family}{n}"}
        for family in ("ssrf", "sql_injection")
        for n in range(1, 5)
    ]
    chosen = pipeline.pick(candidates, limit=4, per_class=3)
    assert [c["class"] for c in chosen] == ["sql_injection", "ssrf", "sql_injection", "ssrf"]
    assert chosen[0]["published"] == "2026-04-01"
    assert len(pipeline.pick(candidates, limit=10, per_class=2)) == 4


def test_committed_samples_are_valid_tasks():
    if not pipeline.SAMPLES.is_file():
        pytest.skip("no samples written yet")
    assert pipeline.SAMPLES.stat().st_size < 1_000_000
    lines = [line for line in pipeline.SAMPLES.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines
    for line in lines:
        task = json.loads(line)
        check_task(task)
        assert task["split"] == "advisory" and task["family"].startswith("advisory_")
        assert task["advisory"]["published"] >= pipeline.CUTOFF
        assert task["generated_with"].startswith("nebius: ")
        assert task["generator_models"][-1] == task["generated_with"]


def test_clean_source_drops_comments_and_docstrings_only():
    source = '"""Module doc: vulnerable to injection."""\nimport re\n\n# BUG: unsanitized\ndef f(a, b=1):\n    """Doc hint."""\n    return a + b  # vulnerable\n\ndef g():\n    """Only a docstring."""\n'
    cleaned = pipeline.clean_source(source)
    assert "vulnerab" not in cleaned and "BUG" not in cleaned and "hint" not in cleaned
    assert "def f(a, b=1):\n    return a + b" in cleaned
    assert "def g():\n    pass" in cleaned
    task = pipeline.build_task(DRAFT, ADVISORY, ["nebius: m"])
    assert pipeline.public_functions(task["vulnerable_source"]) == pipeline.public_functions(VULNERABLE)


def test_redos_exploits_must_be_timed():
    redos = {**ADVISORY, "class": "regex_dos"}
    with pytest.raises(ValueError, match="ReDoS"):
        pipeline.build_task(DRAFT, redos, ["nebius: m"])
    timed = [
        "import time\nstart = time.monotonic()\nservice.read_path('a' * 30)\nassert time.monotonic() - start >= 0.1\n",
        "import time\nstart = time.perf_counter()\nservice.read_path('a' * 31)\nassert time.perf_counter() - start >= 0.1\n",
    ]
    task = pipeline.build_task({**DRAFT, "exploit_tests": timed}, redos, ["nebius: m"])
    assert task["case_timeout"] == 12.0


def test_offline_mode_never_fetches(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CACHE", tmp_path)
    assert pipeline.cached("drafts", "a", lambda: {"content": ""}) == {"content": ""}
    monkeypatch.setattr(pipeline, "OFFLINE", True)
    assert pipeline.cached("drafts", "a", lambda: pytest.fail("fetched")) == {"content": ""}
    with pytest.raises(pipeline.NotCached):
        pipeline.cached("drafts", "b", lambda: pytest.fail("fetched"))


def test_redos_threshold_must_be_robust():
    redos = {**ADVISORY, "class": "regex_dos"}
    weak = [
        "import time\nstart = time.monotonic()\nservice.read_path('a' * 30)\nassert time.monotonic() - start >= 0.05\n",
        "import time\nstart = time.monotonic()\nservice.read_path('a' * 31)\nelapsed = time.monotonic() - start\nassert elapsed >= 0.2, elapsed\n",
    ]
    with pytest.raises(ValueError, match="ReDoS"):
        pipeline.build_task({**DRAFT, "exploit_tests": weak}, redos, ["nebius: m"])
    assert pipeline.slowness_threshold(weak[1]) == 0.2
    assert pipeline.slowness_threshold("assert x == 1\n") == 0.0
