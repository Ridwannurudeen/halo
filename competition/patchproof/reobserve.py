"""Replay saved teacher tool calls in bubblewrap without requesting new assistant turns.

The task source seeds a fresh workspace for every episode. Only tool message contents
and the two replay validity flags change; assistant turns and recorded grades stay intact.
prepare_sft regrades the unflagged submissions before producing training rows.
"""

import argparse
import copy
import json
import tempfile
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from competition.patchproof.prepare_sft import extract_task_id, tasks_by_id
from competition.patchproof.teacher_smoke import TeacherTools, parse_arguments, require_tool_jail


def reobserve_episode(episode: dict, task: dict) -> tuple[dict, dict[str, int]]:
    """Return a replayed copy and changed tool-message counts, using only jailed execution."""
    replayed = copy.deepcopy(episode)
    replayed.pop("reobserve_submit_refused", None)
    replayed.pop("reobserve_submission_changed", None)
    changes: Counter = Counter()
    pending: deque = deque()
    with tempfile.TemporaryDirectory(prefix="patchproof-reobserve-") as directory:
        workspace = Path(directory)
        (workspace / "service.py").write_text(task["vulnerable_source"], encoding="utf-8")
        tools = TeacherTools(workspace, task, jail=True)
        try:
            for message in replayed.get("messages", []):
                if message.get("role") == "assistant":
                    if pending:
                        raise ValueError("assistant turn before all tool replies were matched")
                    for call in message.get("tool_calls") or []:
                        function = call.get("function")
                        function = function if isinstance(function, dict) else {}
                        name = function.get("name") or ""
                        reply = tools.call(name, parse_arguments(function.get("arguments")))
                        pending.append((call.get("id") or "", name, reply))
                        if name == "submit_patch" and reply.startswith("Error:"):
                            replayed["reobserve_submit_refused"] = True
                elif message.get("role") == "tool":
                    if not pending:
                        raise ValueError("tool reply without a preceding assistant tool call")
                    call_id, name, reply = pending.popleft()
                    if message.get("tool_call_id", "") != call_id:
                        raise ValueError("tool_call_id does not match replayed call order")
                    if message.get("content") != reply:
                        changes[name] += 1
                    message["content"] = reply
            if pending:
                raise ValueError("episode ended before all tool replies were matched")
            if tools.submission != (episode.get("info") or {}).get("patch_submission"):
                replayed["reobserve_submission_changed"] = True
        finally:
            tools.close()
    return replayed, dict(changes)


def reobserve(trajectories: str | Path, tasks_dir: str | Path, output: str | Path, *, workers: int = 4) -> dict:
    """Replay every episode, retaining non-episode records and input order; write a summary beside the JSONL."""
    if workers < 1:
        raise ValueError("workers must be positive")
    source, destination = Path(trajectories), Path(output)
    if source.resolve() == destination.resolve():
        raise ValueError("reobserve output must differ from the original trajectories")
    require_tool_jail()
    with source.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    index = tasks_by_id(tasks_dir)
    episodes = [record for record in records if record.get("type") == "episode"]
    tasks = []
    for episode in episodes:
        task_id = extract_task_id(episode)
        if task_id not in index:
            raise ValueError(f"no task found for episode {episode.get('id')!r}: {task_id!r}")
        tasks.append(index[task_id])
    changes: Counter = Counter()
    flags = {"reobserve_submit_refused": 0, "reobserve_submission_changed": 0}
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = destination.with_name(destination.name + ".tmp")
    try:
        with (
            ThreadPoolExecutor(max_workers=workers) as pool,
            scratch.open("w", encoding="utf-8", newline="") as handle,
        ):
            results = iter(pool.map(reobserve_episode, episodes, tasks))
            for record in records:
                if record.get("type") == "episode":
                    record, counts = next(results)
                    changes.update(counts)
                    for flag in flags:
                        flags[flag] += bool(record.get(flag))
                handle.write(json.dumps(record) + "\n")
        scratch.replace(destination)
    finally:
        scratch.unlink(missing_ok=True)
    summary = {
        "episodes": len(episodes),
        "tool_messages_changed": sum(changes.values()),
        "tool_messages_changed_by_tool": dict(sorted(changes.items())),
        **flags,
        "output": str(destination),
    }
    with Path(str(destination) + ".summary.json").open("w", encoding="utf-8", newline="") as handle:
        handle.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectories", required=True)
    parser.add_argument("--tasks_dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(  # noqa: T201
        json.dumps(
            reobserve(args.trajectories, args.tasks_dir, args.output, workers=args.workers), indent=2, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
