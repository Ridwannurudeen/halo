"""Mechanical CVE selection funnel for the PatchProof real-world CVE trial (see DECLARATION.md).

Pulls reviewed PyPI advisories from the GitHub Advisory Database, drops every advisory that a PatchProof
dataset already used (by advisory ID, alias or package), and keeps those that pass the declared public
criteria in a fixed order. The dataset comparison runs in memory: no excluded ID, package or count is
printed or written. Stage counts are measured on the set left after that comparison.

Run from the worktree root (needs the gh CLI and the wt-final checkout for the dataset history):
    python -m competition.patchproof.cve_trial.funnel --final ../wt-final --out competition/patchproof/cve_trial/funnel.json
"""

import argparse
import hashlib
import json
import sys
import re
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from competition.patchproof.advisory.pipeline import classify

PUBLISHED_SINCE = "2025-08-06"
MIN_STARS = 1000
MAX_SOURCE_BYTES = 16000
MAX_PER_CLASS = 3
# Dataset files whose advisory provenance must not overlap the trial: (commit-ish, path) in the wt-final history.
EXCLUSION_SOURCES = (
    ("54b8abde^", "competition/patchproof/data/advisory-fresh.jsonl"),
    ("7a6a6534^", "competition/patchproof/data/advisory.jsonl"),
)
CACHE = Path(__file__).resolve().parents[4] / ".cve-trial-cache" / "gh"
COMMIT_URL = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+)/(?:pull/\d+/)?commits?/([0-9a-f]{7,40})")
TEST_DIRS = {"test", "tests", "testing", "unittests"}
NON_SOURCE_DIRS = {"docs", "doc", "examples", "example", "scripts", "benchmarks", "bench", ".github"}


def gh_json(path: str) -> object:
    """A GitHub API GET, cached on disk outside the checkout (commits and contents at a SHA never change)."""
    key = hashlib.sha256(path.encode("utf-8")).hexdigest()
    cached = CACHE / f"{key}.json"
    if cached.is_file():
        return json.loads(cached.read_text(encoding="utf-8"))
    out = subprocess.run(["gh", "api", path], check=True, capture_output=True, text=True, encoding="utf-8").stdout
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_text(out, encoding="utf-8")
    return json.loads(out)


def advisories() -> list[dict]:
    """Every page, following the Link headers (the endpoint is cursor-paginated and ignores ``page``)."""
    out = subprocess.run(
        [
            "gh",
            "api",
            "--paginate",
            "--slurp",
            f"/advisories?ecosystem=pip&type=reviewed&published=%3E%3D{PUBLISHED_SINCE}&per_page=100",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    return [row for page in json.loads(out) for row in page]


def excluded_keys(final: Path) -> tuple[set[str], set[str]]:
    ids, packages = set(), set()
    for ref, path in EXCLUSION_SOURCES:
        text = subprocess.run(
            ["git", "show", f"{ref}:{path}"], cwd=final, check=True, capture_output=True, text=True, encoding="utf-8"
        ).stdout
        for line in text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            task = row.get("task", row)
            task = json.loads(task) if isinstance(task, str) else task
            advisory = task["advisory"]
            ids.update(value.upper() for value in [advisory["id"], *advisory.get("aliases", [])])
            packages.update(normalize(name) for name in advisory.get("packages", []))
    return ids, packages


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def advisory_ids(row: dict) -> set[str]:
    values = {row["ghsa_id"]}
    if row.get("cve_id"):
        values.add(row["cve_id"])
    values.update(item["value"] for item in row.get("identifiers") or [])
    return {value.upper() for value in values}


def is_test_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    name = parts[-1]
    return (
        bool(TEST_DIRS & set(parts[:-1]))
        or name.startswith("test_")
        or name.endswith("_test.py")
        or (name == "conftest.py")
    )


def is_source_path(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return (
        path.endswith(".py")
        and not is_test_path(path)
        and not (NON_SOURCE_DIRS & set(parts[:-1]))
        and (parts[-1] != "setup.py")
    )


def commit_refs(row: dict) -> list[tuple[str, str, str]]:
    refs = []
    for url in row.get("references") or []:
        match = COMMIT_URL.match(url)
        if match and match.groups() not in refs:
            refs.append(match.groups())
    return refs


def single_file_fix(owner: str, repo: str, sha: str) -> dict | None:
    commit = gh_json(f"/repos/{owner}/{repo}/commits/{sha}")
    files = commit.get("files") or []
    sources = [item for item in files if is_source_path(item["filename"])]
    tests = [item for item in files if item["filename"].endswith(".py") and is_test_path(item["filename"])]
    if len(sources) != 1 or not tests or len(commit.get("parents") or []) != 1:
        return None
    source = sources[0]
    if source["status"] != "modified":
        return None
    parent = commit["parents"][0]["sha"]
    sizes = []
    for ref in (parent, commit["sha"]):
        meta = gh_json(f"/repos/{owner}/{repo}/contents/{source['filename']}?ref={ref}")
        sizes.append(meta["size"])
    if max(sizes) > MAX_SOURCE_BYTES:
        return None
    return {
        "repo": f"{owner}/{repo}",
        "fix_commit": commit["sha"],
        "vulnerable_commit": parent,
        "source_file": source["filename"],
        "source_bytes_vulnerable": sizes[0],
        "source_bytes_fixed": sizes[1],
        "test_files": [item["filename"] for item in tests],
    }


def pure_python(package: str, version: str | None) -> bool:
    url = f"https://pypi.org/pypi/{package}/json" if not version else f"https://pypi.org/pypi/{package}/{version}/json"
    request = urllib.request.Request(url, headers={"User-Agent": "cve-trial-funnel"})
    with urllib.request.urlopen(request, timeout=30) as response:
        data = json.load(response)
    wheels = [item["filename"] for item in data.get("urls") or [] if item["filename"].endswith(".whl")]
    return bool(wheels) and all(name.endswith("-none-any.whl") for name in wheels)


STAGES = ("class", "commit_ref", "stars", "single_file_fix", "pure_python")


def evaluate(row: dict) -> tuple[int, dict | None]:
    """How many public criteria (STAGES, in order) the advisory passes, and its survivor fields if it passes all."""
    cwes = {int(item["cwe_id"].split("-")[1]) for item in row.get("cwes") or [] if item.get("cwe_id")}
    family = classify(cwes, f"{row.get('summary') or ''}\n{row.get('description') or ''}")
    if family is None:
        return 0, None
    refs = commit_refs(row)
    if not refs:
        return 1, None
    stars = gh_json(f"/repos/{refs[0][0]}/{refs[0][1]}")["stargazers_count"]
    if stars < MIN_STARS:
        return 2, None
    fix = None
    for owner, repo, sha in refs:
        fix = single_file_fix(owner, repo, sha)
        if fix:
            break
    if fix is None:
        return 3, None
    vulnerability = next(item for item in row["vulnerabilities"] if item.get("package"))
    package = vulnerability["package"]["name"]
    if not pure_python(package, vulnerability.get("first_patched_version")):
        return 4, None
    return 5, {
        "ghsa_id": row["ghsa_id"],
        "cve_id": row.get("cve_id"),
        "published_at": row["published_at"],
        "summary": row.get("summary"),
        "class": family,
        "cwes": sorted(cwes),
        "package": package,
        "vulnerable_range": vulnerability.get("vulnerable_version_range"),
        "first_patched_version": vulnerability.get("first_patched_version"),
        "stars": stars,
        **fix,
    }


def run(final: Path, limit: int, chunk: int = 48) -> dict:
    blocked_ids, blocked_packages = excluded_keys(final)
    rows = []
    for row in advisories():
        packages = {
            normalize(item["package"]["name"]) for item in row.get("vulnerabilities") or [] if item.get("package")
        }
        if row.get("withdrawn_at") or advisory_ids(row) & blocked_ids or packages & blocked_packages:
            continue
        rows.append(row)
    rows.sort(key=lambda row: (row["published_at"], row["ghsa_id"]), reverse=True)
    stage = dict.fromkeys((*STAGES, "class_cap"), 0)
    per_class: dict[str, int] = {}
    survivors = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for start in range(0, len(rows), chunk):
            if len(survivors) >= limit:
                break
            print(f"scanned {start}, survivors {len(survivors)}", file=sys.stderr, flush=True)
            for reached, fields in pool.map(evaluate, rows[start : start + chunk]):
                if len(survivors) >= limit:
                    break
                for name in STAGES[:reached]:
                    stage[name] += 1
                if fields is None or per_class.get(fields["class"], 0) >= MAX_PER_CLASS:
                    continue
                stage["class_cap"] += 1
                per_class[fields["class"]] = per_class.get(fields["class"], 0) + 1
                survivors.append({"rank": len(survivors) + 1, **fields})
    return {
        "criteria": {
            "published_since": PUBLISHED_SINCE,
            "min_stars": MIN_STARS,
            "max_source_bytes": MAX_SOURCE_BYTES,
            "max_per_class": MAX_PER_CLASS,
            "order": "published_at descending, then GHSA ID descending",
            "limit": limit,
        },
        "counts_after_exclusion": {f"passed_{name}": value for name, value in stage.items()},
        "survivors": survivors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--final", type=Path, required=True, help="wt-final checkout holding the dataset history")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()
    result = run(args.final, args.limit)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps({"counts_after_exclusion": result["counts_after_exclusion"], "survivors": len(result["survivors"])})
    )


if __name__ == "__main__":
    main()
