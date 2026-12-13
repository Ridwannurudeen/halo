"""Collect both arms' sessions into results.json: every attempt, per-CVE and pooled counts, and the matched view.

Usage: python -m competition.patchproof.cve_trial.report runs/base-<stamp> runs/tuned-<stamp>
"""

import json
import sys
from pathlib import Path

from competition.patchproof.cve_trial.gate import GATE_DIR, load_cves

HERE = Path(__file__).resolve().parent
ATTEMPT_FIELDS = (
    "task_id", "attempt", "seed", "ended", "turns", "completion_tokens", "tool_calls", "tool_errors",
    "length_cutoffs", "empty_turns", "submitted", "graded_source", "unchanged", "exploit", "baseline_total",
    "baseline_broken", "baseline_broken_examples", "regression_total", "regression_failed", "pass", "strict_pass",
    "infra_failed", "reason", "episode_seconds",
)  # fmt: skip


def counts(attempts: list[dict]) -> dict:
    return {
        "attempts": len(attempts),
        "pass": sum(bool(a.get("pass")) for a in attempts),
        "strict_pass": sum(bool(a.get("strict_pass")) for a in attempts),
        "submitted": sum(bool(a.get("submitted")) for a in attempts),
        "exploit_blocked": sum(a.get("exploit") == "blocked" for a in attempts),
        "infra_failed": sum(bool(a.get("infra_failed")) for a in attempts),
    }


def main() -> None:
    cves = {cve["task_id"]: cve for cve in load_cves()}
    arms = {}
    for folder in map(Path, sys.argv[1:]):
        session = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in (folder / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]
        attempts = sorted(
            ({key: row.get(key) for key in ATTEMPT_FIELDS} | {"repo": cves[row["task_id"]]["repo"]} for row in rows),
            key=lambda a: (a["task_id"], a["attempt"]),
        )
        arms[session["arm"]] = {"session": session, "folder": folder.name, "attempts": attempts}
    tasks = sorted({a["task_id"] for arm in arms.values() for a in arm["attempts"]})
    usable = {
        arm: {(a["task_id"], a["seed"]) for a in data["attempts"] if not a["infra_failed"]}
        for arm, data in arms.items()
    }
    matched_keys = set.intersection(*usable.values()) if usable else set()
    summary = {}
    for arm, data in arms.items():
        attempts = data["attempts"]
        summary[arm] = {
            "pooled": counts(attempts),
            "cves_with_a_pass": sum(any(a["pass"] for a in attempts if a["task_id"] == task) for task in tasks),
            "per_cve": {task: counts([a for a in attempts if a["task_id"] == task]) for task in tasks},
            "per_repo": {
                repo: counts([a for a in attempts if a["repo"] == repo])
                for repo in sorted({a["repo"] for a in attempts})
            },
            "matched_without_infra_failures": counts(
                [a for a in attempts if (a["task_id"], a["seed"]) in matched_keys]
            ),
        }
    gates = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(GATE_DIR.glob("*.json"))}
    result = {
        "gate": {
            task: {key: gate.get(key) for key in ("ghsa_id", "passed_gate", "reason", "image_id")}
            | {"baseline_tests": len(gate.get("baseline_tests", [])), "regression_tests": len(gate.get("regression_tests", []))}
            for task, gate in gates.items()
        },
        "cves": {task: {k: cves[task][k] for k in ("ghsa_id", "cve_id", "package", "repo", "class", "source_file", "fix_commit", "vulnerable_commit")} for task in tasks},
        "summary": summary,
        "arms": arms,
    }  # fmt: skip
    (HERE / "results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({arm: s["pooled"] | {"cves_with_a_pass": s["cves_with_a_pass"]} for arm, s in summary.items()}))


if __name__ == "__main__":
    main()
