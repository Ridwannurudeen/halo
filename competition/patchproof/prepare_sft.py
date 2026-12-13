"""Teacher trajectories to SFT conversational rows.

    python competition/patchproof/prepare_sft.py \\
        --trajectories results/teacher/trajectories.jsonl \\
        --tasks_dir competition/patchproof/generated/tasks \\
        --output patchproof-sft/train.jsonl

A teacher (an OpenAI-compatible endpoint, e.g. Nebius ``openai/gpt-oss-120b``) plays the
PatchProof environment through ``eval_env.py --save_trajectories --save_reasoning``; the resulting
JSONL has a ``meta`` line then one ``episode`` line per sample, and the reasoning is read from each
turn's ``thinking`` / ``reasoning_content``. This script turns the episodes that
the hidden grader scores as a pass, in at most ``--max_turns`` assistant turns (default 10), into
the conversational ``messages`` rows the SFT warm-start config reads (``conversation_field:
messages``), so the model learns a concise ``submit_patch`` loop from execution-verified
episodes only. Every row opens with the environment's own system prompt, never one the
trajectory recorded, so a teacher-only addendum cannot reach the student.

The hidden grader is re-run here on each episode's submitted patch against the full task
(which the trajectory deliberately omits, exposing only the public prompt), so "passes" are
decided by the same grader that will score the trained policy — never by the teacher's own
confidence, never by raw reward. Each grade runs in its own process, several at once. A row whose target is
a final plain-text turn with no reasoning is dropped (``final_turn_no_reasoning``): it would teach an empty
analysis channel. Trajectories
with no submission, no matching task, too many turns, a turn with more than one tool call (the
harmony template renders one call per turn), or a grader failure are dropped and counted.
Every kept row carries a ``tools`` column holding the
environment's exact tool schemas (OpenAI function form, from ``tool_schemas.py``), so the
SFT warm-start's ``tools_field: tools`` renders the same ``<tools>`` block the GRPO rollouts
and the eval do.
"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path

from competition.patchproof.grader import grade_in_process
from competition.patchproof.split import split_for_family
from competition.patchproof.tasks import load_tasks
from competition.patchproof.teacher_smoke import SYSTEM_PROMPT, bind_tool_call
from competition.patchproof.tool_schemas import PATCHPROOF_TOOL_SCHEMAS

_TASK_ID_PATTERN = re.compile(r"Task:\s*(\S+)")
_REASONING_KEYS = ("thinking", "reasoning_content")
# Concise passes only: a long teacher loop teaches the student episodes the eval's time budget cuts.
DEFAULT_MAX_TURNS = 10


def load_episodes(path: str | Path) -> tuple[dict, list[dict]]:
    """Return the meta line and every episode line (in file order)."""
    meta: dict = {}
    episodes: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("type") == "meta":
                meta = record
            elif record.get("type") == "episode":
                episodes.append(record)
    return meta, episodes


def tasks_by_id(tasks_dir: str | Path) -> dict[str, dict]:
    """Index the full tasks (hidden fields included) across all per-split files."""
    index: dict[str, dict] = {}
    for split_file in sorted(Path(tasks_dir).glob("*.jsonl")):
        for task in load_tasks(split_file):
            index[task["task_id"]] = task
    return index


def extract_task_id(episode: dict) -> str | None:
    """The task id from the episode's prompt; the dataset row carries it as text only."""
    for message in episode.get("messages", []):
        match = _TASK_ID_PATTERN.search(str(message.get("content", "")))
        if match:
            return match.group(1)
    return None


def submission_of(episode: dict) -> str | None:
    info = episode.get("info") or {}
    submission = info.get("patch_submission")
    return submission if isinstance(submission, str) and submission.strip() else None


def hidden_grader_passes(task: dict, submission: str, backend: str = "bubblewrap") -> bool:
    """The hidden grader's verdict, graded in a fresh process so concurrent grades do not share one GIL."""
    if task["metric"] == "pq":
        return bool(grade_in_process("pq_grade", task, submission, backend=backend)["pq_ready"])
    return bool(grade_in_process("grade", task, submission, backend=backend)["passed"])


def assistant_turns(episode: dict) -> int:
    return sum(1 for message in episode.get("messages", []) if message.get("role") == "assistant")


def to_sft_messages(episode: dict, system_prompt: str) -> list[dict]:
    """The episode's messages as SFT conversational rows after ``system_prompt``, with the teacher's
    reasoning where the harmony template renders it. On a tool-call turn the template renders only
    ``content``, as the analysis channel, so the reasoning moves there. A last plain answer keeps it
    as ``thinking`` ("" for none), so it renders on the final channel and ends in ``<|return|>``.
    The template drops the reasoning of any other turn, so it is not kept."""
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    reasoning = ""
    for message in episode.get("messages", []):
        if message.get("role") not in ("user", "assistant", "tool"):
            continue
        row = {key: value for key, value in message.items() if key not in _REASONING_KEYS}
        reasoning = next((message[key] for key in _REASONING_KEYS if message.get(key)), "")
        if row["role"] == "assistant" and row.get("tool_calls"):
            row["content"] = "\n\n".join(part for part in (reasoning, row.get("content")) if part)
        messages.append(row)
    last = messages[-1]
    if last["role"] == "assistant" and not last.get("tool_calls"):
        last["thinking"] = reasoning
    return messages


def to_sft_rows(episode: dict, system_prompt: str) -> list[list[dict]]:
    """One SFT conversational row per assistant turn (D1).

    At inference the engine strips every earlier turn's reasoning (``carry_reasoning`` is False), so a whole-trajectory
    row would train turns 2..K on prior-analysis context that never exists at test time. Each row is the trajectory
    truncated at one assistant turn: earlier turns are bare (a tool-call turn keeps its call but drops its content and
    reasoning, so it renders as only the call), and the row's target — its last assistant turn — keeps its reasoning
    where the harmony template renders it: the analysis channel (``content``) on a tool-call turn, ``thinking`` on a
    plain final answer. The collator's ``train_on_last_assistant_only`` then trains exactly that turn.
    """
    source = [m for m in episode.get("messages", []) if m.get("role") in ("user", "assistant", "tool")]
    assistant_positions = [index for index, message in enumerate(source) if message["role"] == "assistant"]
    rows: list[list[dict]] = []
    for position in assistant_positions:
        target = source[position]
        with_tools = bool(target.get("tool_calls"))
        # A tool-call target is followed by its tool reply; a final answer is the last message.
        end = position + (2 if with_tools else 1)
        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        for index, message in enumerate(source[:end]):
            bare = {key: value for key, value in message.items() if key not in _REASONING_KEYS}
            if message["role"] != "assistant":
                messages.append(bare)
                continue
            if index == position:
                reasoning = next((message[key] for key in _REASONING_KEYS if message.get(key)), "")
                if with_tools:
                    bare["content"] = "\n\n".join(part for part in (reasoning, bare.get("content")) if part)
                else:
                    bare["thinking"] = reasoning
            else:
                # An earlier tool-call turn renders as a bare call: no analysis channel, no reasoning.
                bare["content"] = ""
            messages.append(bare)
        rows.append(messages)
    return rows


def prepare(
    trajectories_path: str | Path,
    tasks_dir: str | Path,
    output_path: str | Path,
    *,
    backend: str = "bubblewrap",
    include_unsubmitted: bool = False,
    max_turns: int = DEFAULT_MAX_TURNS,
) -> dict:
    episodes = load_episodes(trajectories_path)[1]
    index = tasks_by_id(tasks_dir)
    candidates: list[tuple[str, dict, dict, str]] = []
    no_task = no_submission = over_max_turns = multi_call = recovered = grader_fail = sealed_leak = 0
    replay_flags = {"reobserve_submit_refused": 0, "reobserve_submission_changed": 0}
    for episode in episodes:
        flagged = False
        for flag in replay_flags:
            if episode.get(flag):
                replay_flags[flag] += 1
                flagged = True
        if flagged:
            continue
        task_id = extract_task_id(episode)
        task = index.get(task_id) if task_id else None
        if task is None:
            no_task += 1
            continue
        if task["split"] != "train" or split_for_family(task["family"]) != "train":
            # A trajectory that reached a sealed/advisory task is a contamination leak:
            # it must never become an SFT row. The family is checked against the current
            # split plan too, so a task record written before a family was sealed cannot leak.
            sealed_leak += 1
            continue
        submission = submission_of(episode)
        if submission is None:
            no_submission += 1
            continue
        if assistant_turns(episode) > max_turns:
            over_max_turns += 1
            continue
        if any(len(message.get("tool_calls") or ()) > 1 for message in episode.get("messages", [])):
            # The harmony template renders one call per turn: a second call would vanish and its reply would
            # render under the first call's name.
            multi_call += 1
            continue
        # A recovered cut/empty turn (a non-final assistant message without a tool call) and the recovery nudge
        # (an extra user turn past the prompt) are training noise: at inference carry_reasoning is off, so the ragged
        # history they leave in a row is a context the model is never served. Drop the episode.
        assistant_messages = [m for m in episode.get("messages", []) if m.get("role") == "assistant"]
        if any(not message.get("tool_calls") for message in assistant_messages[:-1]):
            recovered += 1
            continue
        if sum(1 for message in episode.get("messages", []) if message.get("role") == "user") > 1:
            recovered += 1
            continue
        candidates.append((task_id, task, episode, submission))
    # grade_in_process holds at most one grade per CPU at a time; map keeps the rows in file order.
    with ThreadPoolExecutor() as pool:
        verdicts = list(
            pool.map(
                hidden_grader_passes,
                [task for _, task, _, _ in candidates],
                [submission for _, _, _, submission in candidates],
                repeat(backend),
            )
        )
    rows: list[dict] = []
    kept_episodes = final_turn_no_reasoning = malformed_tool_call = 0
    for (task_id, task, episode, _), passed in zip(candidates, verdicts, strict=True):
        if not passed:
            grader_fail += 1
            continue
        kept_episodes += 1
        for turn_index, messages in enumerate(to_sft_rows(episode, SYSTEM_PROMPT)):
            target = messages[-2] if messages[-1]["role"] == "tool" else messages[-1]
            if target.get("tool_calls"):
                call = target["tool_calls"][0]
                function = call.get("function") if isinstance(call, dict) else None
                arguments = function.get("arguments") if isinstance(function, dict) else None
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError:
                        arguments = None
                if (
                    not isinstance(function, dict)
                    or not isinstance(arguments, dict)
                    or not isinstance(function.get("name"), str)
                    or bind_tool_call(function["name"], arguments)[1] is not None
                ):
                    malformed_tool_call += 1
                    continue
            if (
                target["role"] == "assistant"
                and not target.get("tool_calls")
                and not (target.get("thinking") or "").strip()
            ):
                final_turn_no_reasoning += 1
                continue
            row = {
                "messages": messages,
                "tools": PATCHPROOF_TOOL_SCHEMAS,
                "task_id": task_id,
                "family": task["family"],
                "metric": task["metric"],
                "turn_index": turn_index,
            }
            if include_unsubmitted:
                row["reference_fix"] = task["reference_fix"]
            rows.append(row)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return {
        "episodes": len(episodes),
        "kept": len(rows),
        "dropped": len(episodes) - kept_episodes,
        "no_task": no_task,
        "no_submission": no_submission,
        "over_max_turns": over_max_turns,
        "multi_call": multi_call,
        "recovered": recovered,
        "grader_fail": grader_fail,
        "final_turn_no_reasoning": final_turn_no_reasoning,
        "sealed_leak": sealed_leak,
        "malformed_tool_call": malformed_tool_call,
        **replay_flags,
        "output": str(destination),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--trajectories",
        required=True,
        help="Teacher trajectory JSONL from eval_env.py --save_trajectories --save_reasoning.",
    )
    parser.add_argument("--tasks_dir", required=True, help="Directory of per-split task JSONL files (hidden fields).")
    parser.add_argument("--output", default="patchproof-sft/train.jsonl", help="SFT conversational rows output.")
    parser.add_argument(
        "--grader_backend",
        default="bubblewrap",
        choices=["unsafe-local", "bubblewrap"],
        help="Backend for the re-run grader. The default is the jail: the patches are written by a "
        "model. unsafe-local runs them on this host and exists for trusted tests only (K6 #23).",
    )
    parser.add_argument(
        "--max_turns",
        type=int,
        default=DEFAULT_MAX_TURNS,
        help="Drop passes with more assistant turns than this (default: %(default)s).",
    )
    parser.add_argument(
        "--include_unsubmitted", action="store_true", help="DEBUG: keep the reference fix beside each row."
    )
    args = parser.parse_args()
    if args.grader_backend == "unsafe-local":
        print("WARNING: --grader_backend unsafe-local runs model-written patches on this host.", file=sys.stderr)
    summary = prepare(
        args.trajectories,
        args.tasks_dir,
        args.output,
        backend=args.grader_backend,
        include_unsubmitted=args.include_unsubmitted,
        max_turns=args.max_turns,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
