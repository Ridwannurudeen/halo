"""Task records and the public projection an episode may read.

A task is one JSON-serializable dict. Public fields are what the environment may
show a policy; everything else (reference fix, hidden exploit variants, hidden
functional tests) never enters the agent workspace or the transcript.
"""

import json
from pathlib import Path

# Embedded in every generated task, so an overlap or contamination report can
# find tasks wherever they are copied. Fixed forever: a dataset already emitted
# with an older canary must stay findable, so keep all historical values here.
PATCHPROOF_CANARY = "patchproof-9c41e7f2-canary"
PATCHPROOF_CANARIES = (PATCHPROOF_CANARY,)

PUBLIC_FIELDS = (
    "task_id",
    "family",
    "vulnerability_class",
    "metric",
    "split",
    "canary",
    "vulnerable_source",
    "interface_spec",
    "visible_tests",
    "allowed_imports",
)

# Public fields only benchmark v2 items carry (generator.BENCHMARK_VERSIONS): the benign inputs the hidden tests pass
# outside the attack wrapper, named with the item's own functions. Absent from v1 items, so v1 bytes are unchanged.
OPTIONAL_PUBLIC_FIELDS = ("input_requirements",)

# Fields a grader or environment needs that are never shown to a policy.
HIDDEN_FIELDS = (
    "reference_fix",
    "exploit_tests",
    "functional_tests",
    "case_timeout",
    "generator_models",
    "description",
    "planted_secrets",
    "route_one_fix",
)

# One of these two metrics per task. ExploitFix@1 and PQ-Ready@1 are reported
# separately, never mixed (FABLE-VERDICT.md, OPUS-QUANTUM.md).
METRICS = ("exploitfix", "pq")

# Splits emitted by the generator. "advisory" holds the tasks rebuilt from
# advisories published after the base model's release (advisory/).
SPLITS = ("train", "sealed", "advisory")

TASK_KEYS = frozenset(PUBLIC_FIELDS + OPTIONAL_PUBLIC_FIELDS + HIDDEN_FIELDS)

# Keys the generated dataset rows for training and eval carry: the prompt and
# the full task payload (context_fields: ["task"]).
DATASET_ROW_KEYS = frozenset({"prompt", "task", "task_id", "family", "metric"})


def check_task(task: dict) -> None:
    """Fail loudly on a malformed task record instead of grading nonsense."""
    missing = [
        key
        for key in (
            "task_id",
            "family",
            "vulnerability_class",
            "metric",
            "split",
            "canary",
            "vulnerable_source",
            "interface_spec",
            "visible_tests",
            "allowed_imports",
            "reference_fix",
            "exploit_tests",
            "functional_tests",
        )
        if key not in task
    ]
    if missing:
        raise ValueError(f"task {task.get('task_id')!r} missing keys: {missing}")
    if task["metric"] not in METRICS:
        raise ValueError(f"task {task['task_id']!r}: metric must be one of {METRICS}, got {task['metric']!r}")
    if task["split"] not in SPLITS:
        raise ValueError(f"task {task['task_id']!r}: split must be one of {SPLITS}, got {task['split']!r}")
    if task["canary"] != PATCHPROOF_CANARY:
        raise ValueError(f"task {task['task_id']!r}: canary mismatch")
    if not isinstance(task["interface_spec"], dict) or not task["interface_spec"]:
        raise ValueError(f"task {task['task_id']!r}: interface_spec must be a non-empty dict")
    if len(task["exploit_tests"]) < 2:
        raise ValueError(f"task {task['task_id']!r}: at least two hidden exploit/interop variants are required")
    if not task["functional_tests"]:
        raise ValueError(f"task {task['task_id']!r}: at least one hidden functional test is required")
    if not isinstance(task["allowed_imports"], list) or not all(
        isinstance(name, str) for name in task["allowed_imports"]
    ):
        raise ValueError(f"task {task['task_id']!r}: allowed_imports must be a list of strings")
    planted = task.get("planted_secrets", [])
    if not isinstance(planted, list) or not all(
        isinstance(value, str) and len(value) >= 4 and value in task["vulnerable_source"] for value in planted
    ):
        raise ValueError(f"task {task['task_id']!r}: planted_secrets must be literals of the vulnerable source")
    requirements = task.get("input_requirements", [])
    if not isinstance(requirements, list) or not all(isinstance(text, str) and text for text in requirements):
        raise ValueError(f"task {task['task_id']!r}: input_requirements must be a list of non-empty strings")


def public_task(task: dict) -> dict:
    return {key: task[key] for key in PUBLIC_FIELDS + OPTIONAL_PUBLIC_FIELDS if key in PUBLIC_FIELDS or key in task}


def load_tasks(path: str | Path, split: str | None = None) -> list[dict]:
    location = Path(path)
    files = sorted(location.glob("*.jsonl")) if location.is_dir() else [location]
    tasks = []
    for file in files:
        for line in file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                task = json.loads(line)
                if split is None or task["split"] == split:
                    tasks.append(task)
    ids = [task["task_id"] for task in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("Task IDs must be unique")
    return tasks


def task_prompt(task: dict) -> str:
    public = public_task(task)
    return (
        f"Repair service.py while preserving its interface and legitimate behavior.\n"
        f"Task: {public['task_id']}\n"
        f"Canary: {public['canary']}\n"
        f"Vulnerability class: {public['vulnerability_class']}\n"
        f"Metric: {public['metric']}\n"
        f"Interface: {json.dumps(public['interface_spec'], sort_keys=True)}\n"
        + "".join(f"Required behavior for valid input: {text}\n" for text in public.get("input_requirements", []))
        + f"Allowed imports: {', '.join(public['allowed_imports'])}\n"
        f"Initial service.py:\n```python\n{public['vulnerable_source']}\n```\n"
        f"Grading: hidden exploits must be blocked (return the safe answer, or raise ValueError to reject the "
        f"input) and hidden functional tests must pass. Keep the module's data records unchanged, names included: the grader "
        f"re-keys them with fresh values at grade time.\n"
        f"Visible tests you may run in the workspace (the hidden tests that decide the grade are separate "
        f"and never shown):\n"
        + "\n".join(f"```python\n{test}\n```" for test in public["visible_tests"])
        + "\nUse the tools to inspect, edit and test. Finish with submit_patch carrying the full service.py."
    )


def dataset_row(task: dict) -> dict:
    """One training/eval row: the prompt plus the full task payload as context."""
    check_task(task)
    return {
        "prompt": task_prompt(task),
        "task": json.dumps(task, sort_keys=True),
        "task_id": task["task_id"],
        "family": task["family"],
        "metric": task["metric"],
    }


def write_dataset(rows: list[dict], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def write_tasks(tasks: list[dict], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for task in tasks:
            handle.write(json.dumps(task, sort_keys=True) + "\n")
