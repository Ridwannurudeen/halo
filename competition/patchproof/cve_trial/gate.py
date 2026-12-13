"""The sanity gate: before any model call, the vulnerable file must lose to the PoC and the upstream-fixed file
must beat it while keeping the package tests, in two independent runs each.

Writes gate/<task_id>.json with the image ID, the baseline tests (passed in all four legit runs) and the regression
tests (passed in both fixed runs, failed in both vulnerable runs). A CVE that fails the gate is dropped and recorded.

    python -m competition.patchproof.cve_trial.gate [task_id ...]
"""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

from competition.patchproof.cve_trial.sandbox import APP_NAME, Workspace, cve_image, poc_verdict

HERE = Path(__file__).resolve().parent
CVES = HERE / "cves.json"
GATE_DIR = HERE / "gate"
CACHE = Path(__file__).resolve().parents[4] / ".cve-trial-cache"
RUNS_PER_SIDE = 2


def load_cves() -> list[dict]:
    return json.loads(CVES.read_text(encoding="utf-8"))["cves"]


def raw_file(repo: str, path: str, ref: str) -> str:
    target = CACHE / repo.replace("/", "__") / ref / path
    if not target.is_file():
        content = subprocess.run(
            ["gh", "api", "-H", "Accept: application/vnd.github.raw", f"/repos/{repo}/contents/{path}?ref={ref}"],
            check=True,
            capture_output=True,
        ).stdout
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return target.read_bytes().decode("utf-8")


def hidden_material(cve: dict) -> dict:
    """The PoC, the upstream fixed file and the fix commit's test files: grader-only, never in an agent sandbox."""
    return {
        "poc": (HERE / "exploits" / f"{cve['task_id']}.py").read_text(encoding="utf-8"),
        "fixed_source": raw_file(cve["repo"], cve["source_file"], cve["fix_commit"]),
        "vulnerable_source": raw_file(cve["repo"], cve["source_file"], cve["vulnerable_commit"]),
        "regression_files": {path: raw_file(cve["repo"], path, cve["fix_commit"]) for path in cve["test_files"]},
    }


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def one_run(app, image, cve: dict, hidden: dict, source: str | None) -> dict:
    workspace = Workspace(app, image, block_network=True)
    try:
        if source is not None:
            workspace.write_file(cve["source_file"], source)
        status, stdout, stderr = workspace.run_script(hidden["poc"], 120)
        legit = workspace.junit(cve["legit_tests"], cve.get("legit_timeout", 900), cve.get("pytest_args"))
        for path, content in hidden["regression_files"].items():
            workspace.write_file(path, content)
        regression = workspace.junit(list(hidden["regression_files"]), 600, cve.get("pytest_args"))
    finally:
        workspace.close()
    return {
        "poc": poc_verdict(status, stdout),
        "poc_tail": (stdout + stderr)[-1500:],
        "legit": legit,
        "regression": regression,
    }


def passed(run: dict, key: str) -> set[str]:
    return {test for test, outcome in run[key]["outcomes"].items() if outcome == "passed"}


def gate_one(app, cve: dict) -> dict:
    if cve.get("not_fix_reason"):
        return {"task_id": cve["task_id"], "ghsa_id": cve["ghsa_id"], "passed_gate": False, "reason": cve["not_fix_reason"]}
    image = cve_image(cve)
    hidden = hidden_material(cve)
    record = {"task_id": cve["task_id"], "ghsa_id": cve["ghsa_id"]}
    try:
        image.build(app)
        record["image_id"] = image.object_id
        vulnerable = [one_run(app, image, cve, hidden, None) for _ in range(RUNS_PER_SIDE)]
        fixed = [one_run(app, image, cve, hidden, hidden["fixed_source"]) for _ in range(RUNS_PER_SIDE)]
    except Exception as error:  # noqa: BLE001 - a CVE that cannot build or run is a gate drop, recorded
        return record | {"passed_gate": False, "reason": f"{type(error).__name__}: {error}"[:2000]}
    baseline = set.intersection(*(passed(run, "legit") for run in vulnerable + fixed))
    regression = set.intersection(*(passed(run, "regression") for run in fixed)) - set.union(
        *(passed(run, "regression") for run in vulnerable)
    )
    reasons = []
    if any(run["poc"] != "exploited" for run in vulnerable):
        reasons.append("PoC not exploited on the vulnerable file: " + ",".join(run["poc"] for run in vulnerable))
    if any(run["poc"] != "blocked" for run in fixed):
        reasons.append("PoC not blocked on the upstream fix: " + ",".join(run["poc"] for run in fixed))
    if not baseline:
        reasons.append("no baseline test passed on both files")
    if not regression:
        reasons.append("no upstream regression test separates the files")
    return record | {
        "passed_gate": not reasons,
        "reason": "; ".join(reasons),
        "baseline_tests": sorted(baseline),
        "regression_tests": sorted(regression),
        "legit_command": vulnerable[0]["legit"]["command"],
        "regression_command": vulnerable[0]["regression"]["command"],
        "sha256": {
            "vulnerable_source": sha256(hidden["vulnerable_source"]),
            "fixed_source": sha256(hidden["fixed_source"]),
            "poc": sha256(hidden["poc"]),
            **{f"regression:{path}": sha256(text) for path, text in hidden["regression_files"].items()},
        },
        "runs": {
            "vulnerable": [summarize(run) for run in vulnerable],
            "fixed": [summarize(run) for run in fixed],
        },
    }


def summarize(run: dict) -> dict:
    return {
        "poc": run["poc"],
        "poc_tail": run["poc_tail"][-600:],
        "legit_status": run["legit"]["status"],
        "legit_passed": len(passed(run, "legit")),
        "legit_total": len(run["legit"]["outcomes"]),
        "legit_tail": run["legit"]["tail"][-600:],
        "regression_passed": len(passed(run, "regression")),
        "regression_total": len(run["regression"]["outcomes"]),
        "regression_tail": run["regression"]["tail"][-600:],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("task_ids", nargs="*")
    args = parser.parse_args()
    cves = [cve for cve in load_cves() if not args.task_ids or cve["task_id"] in args.task_ids]
    GATE_DIR.mkdir(exist_ok=True)
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    with modal.enable_output(), ThreadPoolExecutor(max_workers=len(cves)) as pool:
        for record in pool.map(lambda cve: gate_one(app, cve), cves):
            (GATE_DIR / f"{record['task_id']}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({key: record.get(key) for key in ("task_id", "passed_gate", "reason")}), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
