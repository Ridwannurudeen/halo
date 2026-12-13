"""Propose a repair and check legitimate use on a pinned PatchProof fixture."""

import argparse
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from openai import APIError, OpenAI

from competition.patchproof.datasets import DatasetResolutionError, resolve_dataset_path
from competition.patchproof.grader import inspect_source, protected_statements, run_cases
from competition.patchproof.tasks import check_task, load_tasks, public_task

MODEL = "gudman1/patchproof-gptoss20b-sft600-merged"
MODEL_REVISION = "3efb2bd29265f4ad6fa6a1e0579c102397f5aa20"
PATCHPROOF = Path(__file__).resolve().parents[1]
DATASET = PATCHPROOF / "data" / "sealed.jsonl"
RECEIPT = PATCHPROOF / "receipts" / "benchmark-v2-result.json"
FAMILY = "path_traversal"
SECURITY_STATUS = "Patch security: unassessed."


def load_demo_task(*, offline: bool = False) -> dict:
    path = resolve_dataset_path(DATASET, local_files_only=offline)
    row = next(row for row in load_tasks(path) if row["family"] == FAMILY)
    task = json.loads(row["task"])
    check_task(task)
    return task


def recorded_result() -> str:
    receipt = json.loads(RECEIPT.read_bytes())
    if receipt["status"] != "COMPLETE":
        raise ValueError("The benchmark v2 receipt is incomplete.")
    score = receipt["primary"]
    return f"Recorded benchmark v2 {score['metric']}: base {score['base']}/{score['items']}, merged {score['merged']}/{score['items']}"


def propose(task: dict, base_url: str, model: str) -> str:
    endpoint = urlsplit(base_url)
    if (
        not endpoint.hostname
        or endpoint.username is not None
        or endpoint.query
        or endpoint.fragment
        or (
            endpoint.scheme != "https"
            and not (endpoint.scheme == "http" and endpoint.hostname in {"localhost", "127.0.0.1", "::1"})
        )
    ):
        raise ValueError("Use an HTTPS endpoint or a loopback HTTP endpoint, without credentials in the URL.")
    public = public_task(task)
    instructions = (
        "Repair the in-memory note service so requests can only access public notes. Keep the public signatures, "
        "behavior for legitimate users and existing module-level data. Use no new imports. Return only the complete "
        "Python source for service.py. Do not write tests, attack examples or commands."
    )
    user_message = (
        f"Public interface: {json.dumps(public['interface_spec'], sort_keys=True)}\n\n{public['vulnerable_source']}"
    )
    with OpenAI(
        base_url=base_url,
        api_key=os.environ.get("OPENAI_API_KEY") or "EMPTY",
        timeout=120.0,
        max_retries=0,
    ) as client:
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": instructions}, {"role": "user", "content": user_message}],
            max_completion_tokens=4096,
        )
    if not completion.choices or completion.choices[0].finish_reason != "stop":
        raise ValueError("The endpoint did not finish a source proposal.")
    content = completion.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("The endpoint returned an empty source proposal.")
    source = content.replace("\r\n", "\n").strip()
    fenced = re.fullmatch(r"```(?:python)?\n(.*?)\n```", source, re.DOTALL)
    source = (fenced[1] if fenced else source) + "\n"
    inspect_source(task, source)
    protected_statements(task, source)
    return source


def check_legitimate_use(task: dict, source: str) -> list[str]:
    functional = [
        {"kind": "functional", "index": index, "code": code} for index, code in enumerate(task["functional_tests"])
    ]
    return [
        case["status"]
        for case in run_cases(task, source, functional, timeout=task["case_timeout"], backend="bubblewrap")
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Resolve the task from a verified local copy or cache.")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("recorded", help="Read the stored benchmark v2 aggregate.")
    commands.add_parser("task", help="Verify and load the public sealed reference fixture.")
    proposal = commands.add_parser("propose", help="Save a model proposal for review.")
    proposal.add_argument("--model", default=MODEL, help="Name exposed by the endpoint.")
    proposal.add_argument("--output", type=Path, required=True, help="New file for the proposed service.py.")
    check = commands.add_parser("check", help="Check legitimate use of a reviewed patch in bubblewrap.")
    source = check.add_mutually_exclusive_group(required=True)
    source.add_argument("--patch", type=Path, help="Reviewed Python source to check.")
    source.add_argument("--reference", action="store_true", help="Check the published reference fix.")
    args = parser.parse_args(argv)
    try:
        if args.action == "recorded":
            print(recorded_result())
            return 0
        task = load_demo_task(offline=args.offline)
        if args.action == "task":
            print("Loaded the pinned public sealed reference fixture: in-memory note service.")
            return 0
        if args.action == "propose":
            base_url = os.environ.get("OPENAI_BASE_URL")
            if not base_url:
                parser.error("Set OPENAI_BASE_URL to the endpoint's API base, including /v1.")
            if args.output.exists():
                parser.error("Choose a new --output path.")
            candidate = propose(task, base_url, args.model)
            with args.output.open("x", encoding="utf-8", newline="\n") as handle:
                handle.write(candidate)
            print("Saved the proposed service.py for review.")
            print(SECURITY_STATUS)
            return 0
        candidate = task["reference_fix"] if args.reference else args.patch.read_text(encoding="utf-8")
        statuses = check_legitimate_use(task, candidate)
        passed = statuses.count("passed")
        print(f"Legitimate-user checks: {passed}/{len(task['functional_tests'])} passed.")
        if "error" in statuses:
            print("A legitimate-user check ended with an error.")
        print(SECURITY_STATUS)
        return int(passed != len(task["functional_tests"]))
    except DatasetResolutionError as error:
        parser.exit(2, f"{error}\n")
    except APIError as error:
        parser.exit(
            2, f"Endpoint request failed ({type(error).__name__}). Check the API base, model name and credentials.\n"
        )
    except SyntaxError:
        parser.exit(2, "The candidate is not valid Python.\n")
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
