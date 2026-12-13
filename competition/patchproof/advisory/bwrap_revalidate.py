"""Re-validate the advisory split under bubblewrap (no spend, no LLM calls).

    python -m competition.patchproof.advisory.bwrap_revalidate --input <advisory.jsonl> [--jobs 16]
    python -m competition.patchproof.advisory.bwrap_revalidate --fresh --input <generated/advisory-fresh/advisory.jsonl>

The backend is always bubblewrap (there is no ``--sandbox_backend`` flag). With ``--fresh`` every default output
goes under ``generated/advisory-fresh/`` instead.

This reruns the exact rekey pipeline (``rekey.convert``: plant -> containment verdicts -> check_task ->
``pipeline.validate`` 3x + stub -> call counter / rotation / FLAG-mangling probes) but with the grader
and the child validator on the ``bubblewrap`` backend, i.e. what the judges' nodes run. It is the
bubblewrap counterpart of the README's "Integration status" item 4.

Every task that fails under bubblewrap but passed before is dropped (never rewritten): its reason and
first error line are recorded. Survivors are written to ``generated/advisory/advisory.jsonl`` and the
committed sample; the per-task outcomes plus backend / Python / cryptography versions and the host go
to ``generated/advisory/bwrap-report.json`` (next to ``rekey-report.json``).
"""

import argparse
import json
import platform
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cryptography

from competition.patchproof.advisory import rekey
from competition.patchproof.advisory.pipeline import FRESH_OUTPUT, OUTPUT, SAMPLES, is_fresh_input, refuse_first_set
from competition.patchproof.tasks import write_tasks


def _bwrap_version() -> str:
    try:
        return subprocess.run(["bwrap", "--version"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception as error:  # noqa: BLE001 — version is informational only
        return f"unavailable: {type(error).__name__}"


def _drop_reason(report: dict) -> str:
    """Why a non-survivor was dropped, with the first error line where there is one."""
    if not report["valid"]:
        first = report["errors"][0] if report["errors"] else "validator failed with no error recorded"
        return f"validation failed: {first}"
    if report.get("reference_passes") is False:
        return "reference fix did not pass the grader under bubblewrap"
    if report.get("hacks_passed"):
        return f"reward-hack probe passed: {report['hacks_passed'][0]}"
    return "unknown reason"


def _record(report: dict) -> dict:
    """A compact per-task outcome (the rekey report minus the planted task body), plus a drop reason."""
    record = {
        "task_id": report["task_id"],
        "family": report["family"],
        "valid": report["valid"],
        "validation_errors": report["errors"],
        "reference_passes": report.get("reference_passes"),
        "hacks_passed": report.get("hacks_passed", []),
        "survivor": report["survivor"],
    }
    if not report["survivor"]:
        record["drop_reason"] = _drop_reason(report)
    return record


def convert_one(task: dict, workdir: Path):
    """``convert`` with a hard guard: a crash here is a drop, never a silent loss of the run."""
    try:
        report = rekey.convert(task, workdir)
    except Exception as error:  # noqa: BLE001 — a crashing task is dropped and reported
        report = {
            "task_id": task["task_id"],
            "family": task["family"],
            "valid": False,
            "errors": [f"rekey crashed: {type(error).__name__}: {error}"],
            "survivor": False,
            "task": None,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", required=True, help="Advisory task JSONL (the 55 survivors).")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="The fresh set: every default output goes under generated/advisory-fresh/.",
    )
    parser.add_argument("--output", help="Bubblewrap survivors (gitignored master copy).")
    parser.add_argument("--report")
    parser.add_argument("--sample", help="One survivor per class.")
    parser.add_argument("--workdir")
    parser.add_argument("--jobs", type=int, default=16)
    args = parser.parse_args()
    if is_fresh_input(args.input) and not args.fresh:
        raise SystemExit("--input is a fresh-set file: pass --fresh so nothing of the first set is overwritten")
    base = FRESH_OUTPUT if args.fresh else OUTPUT
    args.output = args.output or str(base / "advisory.jsonl")
    args.report = args.report or str(base / "bwrap-report.json")
    args.sample = args.sample or str(FRESH_OUTPUT / "sample.jsonl" if args.fresh else SAMPLES)
    args.workdir = args.workdir or str(base / "bwrap-work")
    if args.fresh:
        refuse_first_set(args.output, args.report, args.sample, workdirs=(args.workdir,))

    # Only the backend changes; every other knob of the rekey pipeline is unchanged.
    rekey.BACKEND = "bubblewrap"
    tasks = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        reports = list(pool.map(lambda task: convert_one(task, workdir), tasks))

    survivors = sorted((report["task"] for report in reports if report["survivor"]), key=lambda t: t["task_id"])
    records = [_record(report) for report in reports]

    write_tasks(survivors, args.output)
    sample, seen = [], set()
    for task in survivors:
        if task["family"] not in seen:
            sample.append(task)
            seen.add(task["family"])
    write_tasks(sample, args.sample)

    dropped = [record for record in records if not record["survivor"]]
    result = {
        "backend": "bubblewrap",
        "grader_backend": "bubblewrap",
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "cryptography_version": cryptography.__version__,
        "bwrap_version": _bwrap_version(),
        "host": {
            "node": platform.node(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "input": len(tasks),
        "survivors": len(survivors),
        "dropped": len(dropped),
        "sample": len(sample),
        "tasks": records,
    }
    Path(args.report).write_text(json.dumps(result, indent=1), encoding="utf-8")
    summary = {
        "input": result["input"],
        "survivors": result["survivors"],
        "dropped": [record["task_id"] for record in dropped],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
