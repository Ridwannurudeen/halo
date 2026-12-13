"""Training data for the protected-data fix: a short SFT continuation on passing episodes (KIRO-26).

    python competition/patchproof/build_fix_data.py \\
        --harvest_dir <run>/adapter_sweep/base/eval --harvest_tasks competition/patchproof/data/harvest-protected.jsonl \\
        --output_dir ../patchproof-sft/fix

The design is pre-declared in ``halo-private/competition/FIX-DECLARATION.md``. The SFT model rewrites the planted
seed-data statement of a task's ``service.py``; this builds the rows of the continuation that teaches it to keep that
statement. Four sources are mixed into ``train_fix.jsonl``:

* **harvest**: SFT rollouts on fresh protected-family tasks (``eval_patchproof.py`` output: ``trajectories.jsonl`` and
  ``public_verdicts.jsonl``), fully passing episodes only;
* **grpo**: GRPO run 1 transcripts (parquet, rendered text), ``reward/objective == 1.0`` only, parsed back into messages;
* **anchor**: ``train_v2.jsonl`` rows, all crypto and PQ rows plus a seeded 25% of the rest;
* **replay**: ``replay_v2.jsonl`` rows, so replay is about 30% of the total.

Every episode becomes rows through ``prepare_sft.to_sft_rows`` (one row per assistant turn, earlier turns bare), wrapped
the way ``prepare_sft.prepare`` wraps them, so a row here is structurally a ``train_v2`` row. Two rules are asserted in
code and fail loudly (``ContaminationError``): no row from a held-out family, and no row whose vulnerable source
matches (whitespace-normalised) any task of an advisory, sealed, headroom, diag, confirm, gate or fresh-sealed set.
Each kept harvest/GRPO episode's final ``service.py`` also goes through ``grader.protected_statements``.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import re
import sys
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from competition.patchproof.datasets import resolve_dataset_path
from competition.patchproof.grader import protected_statements
from competition.patchproof.prepare_sft import DEFAULT_MAX_TURNS, load_episodes, to_sft_rows
from competition.patchproof.split import split_for_family
from competition.patchproof.teacher_smoke import SYSTEM_PROMPT, bind_tool_call
from competition.patchproof.tool_schemas import PATCHPROOF_TOOL_SCHEMAS

REPO_ROOT = Path(__file__).resolve().parents[3]
PATCHPROOF_DIR = Path(__file__).resolve().parent

SEED = 20270601
PER_TASK_CAP = 3
ANCHOR_FRACTION = 0.25
REPLAY_SHARE = 0.30
EXCLUDED_FAMILIES = ("path_traversal", "insecure_deserialization", "ssrf", "crypto_ecb", "pq_dsa_ecdsa")
FORBIDDEN_DATA_FILES = ("advisory", "sealed", "headroom", "diag-sqli", "confirm-sqli")
ANCHOR_ALWAYS_PREFIXES = ("crypto_", "pq_")
ROW_KEYS = ("messages", "tools", "task_id", "family", "metric", "turn_index")
PASS_STATUSES = ("blocked", "passed")

_SOURCE_PATTERN = re.compile(r"Initial service\.py:\n```python\n(.*?)\n```\nGrading:", re.DOTALL)
_ROLE_PATTERN = re.compile(r"(?m)^\[(user|assistant|tool)\]")
_MARKER_PATTERN = re.compile(r"\n  <(reasoning|tool_call ([^>\n]*))> ?")
_RUN_CODE_WRITES_SERVICE = re.compile(
    r"open\(\s*['\"](?:\./)?service\.py['\"]\s*,\s*['\"][wax]|Path\(\s*['\"]service\.py['\"]\s*\)\.write_|"
    r"os\.(?:remove|rename|replace|unlink)\(\s*['\"]service\.py"
)


class ContaminationError(AssertionError):
    """A row that must never reach training: a held-out family or an eval-set source."""


# --------------------------------------------------------------------------------------------------------------
# Contamination rules
# --------------------------------------------------------------------------------------------------------------


def normalize_source(source: str) -> str:
    """Whitespace-normalised source: every run of whitespace is one space."""
    return " ".join(source.split())


def extract_vulnerable_source(prompt: str) -> str | None:
    match = _SOURCE_PATTERN.search(prompt)
    return match.group(1) if match else None


def _dataset_sources(path: Path) -> list[str]:
    sources = []
    for line in resolve_dataset_path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task = json.loads(row["task"]) if isinstance(row["task"], str) else row["task"]
        sources.append(task["vulnerable_source"])
    if not sources:
        raise ValueError(f"{path}: no tasks")
    return sources


def load_forbidden_sources(data_dir: Path, runs_dir: Path) -> dict[str, str]:
    """Normalised vulnerable source to the file it came from, for every set the fix must never train on.

    The five named data files must exist, and at least one gate file and one fresh sealed file must be found: a
    missing set would silently weaken the guard, so it raises instead.
    """
    forbidden: dict[str, str] = {}

    def add(path: Path) -> None:
        for source in _dataset_sources(path):
            forbidden.setdefault(normalize_source(source), str(path))

    for name in FORBIDDEN_DATA_FILES:
        path = data_dir / f"{name}.jsonl"
        try:
            path = resolve_dataset_path(path)
        except FileNotFoundError:
            raise FileNotFoundError(f"forbidden-set file missing, refusing to continue: {path}") from None
        add(path)
    gates = sorted(glob.glob(str(runs_dir / "h200-2026120*" / "gate" / "gate.jsonl")))
    fresh = sorted(glob.glob(str(runs_dir / "*" / "eval_sweep" / "*" / "fresh" / "datasets" / "sealed.jsonl")))
    if not gates or not fresh:
        raise FileNotFoundError(f"no gate files ({len(gates)}) or fresh sealed files ({len(fresh)}) under {runs_dir}")
    for path in (*gates, *fresh):
        add(Path(path))
    return forbidden


def contamination_reason(family: str, vulnerable_source: str | None, forbidden: dict[str, str]) -> str | None:
    """Why a task may not be trained on, or None. An unknown family or a missing source is a reason too."""
    if family in EXCLUDED_FAMILIES or family.startswith("advisory_"):
        return f"family:{family}"
    try:
        if split_for_family(family) != "train":
            return f"family_not_train:{family}"
    except ValueError:
        return f"unknown_family:{family}"
    if vulnerable_source is None:
        return "no_vulnerable_source"
    origin = forbidden.get(normalize_source(vulnerable_source))
    return f"source_match:{origin}" if origin else None


def assert_clean(rows: list[dict], forbidden: dict[str, str]) -> None:
    """The hard rule: raise on any non-replay row from a held-out family or with an eval-set source."""
    bad = []
    for number, row in enumerate(rows):
        if row.get("metric") == "replay":
            continue
        prompt = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
        reason = contamination_reason(row["family"], extract_vulnerable_source(prompt), forbidden)
        if reason:
            bad.append((number, row.get("task_id"), reason))
    if bad:
        raise ContaminationError(f"{len(bad)} contaminated row(s), first: {bad[:5]}")


# --------------------------------------------------------------------------------------------------------------
# Episodes to rows
# --------------------------------------------------------------------------------------------------------------


def clean_reasoning(text: str | None) -> str:
    """Strip the channel names the serving stack glued onto the reasoning text.

    The vLLM reasoning parser leaves a leading ``analysis`` and, before a tool call, a trailing ``assistant`` (the
    harmony header of the next turn). ``train_v2`` reasoning has neither, and the template adds its own channel tags.
    """
    text = (text or "").strip()
    if text.startswith("analysis"):
        text = text[len("analysis") :]
    if text.endswith("assistant"):
        text = text[: -len("assistant")]
    return text.strip()


def _call_arguments(call: dict) -> dict | None:
    function = call.get("function") if isinstance(call, dict) else None
    arguments = function.get("arguments") if isinstance(function, dict) else None
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    return arguments if isinstance(arguments, dict) else None


def episode_rejection(messages: list[dict], max_turns: int = DEFAULT_MAX_TURNS) -> str | None:
    """The reason an episode may not become rows, mirroring ``prepare_sft.prepare``'s filters, else None."""
    assistants = [m for m in messages if m["role"] == "assistant"]
    if sum(1 for m in messages if m["role"] == "user") != 1:
        return "recovered"
    if any(not m.get("tool_calls") for m in assistants[:-1]):
        return "recovered"
    if len(assistants) > max_turns:
        return "over_max_turns"
    for index, message in enumerate(messages):
        calls = message.get("tool_calls") or ()
        if len(calls) > 1:
            return "multi_call"
        if not calls:
            continue
        arguments = _call_arguments(calls[0])
        name = calls[0].get("function", {}).get("name")
        if arguments is None or not isinstance(name, str) or bind_tool_call(name, arguments)[1] is not None:
            return "malformed_tool_call"
        reply = messages[index + 1] if index + 1 < len(messages) else None
        if reply is None or reply["role"] != "tool" or reply.get("tool_call_id") != calls[0].get("id"):
            return "orphan_tool_call"
    return None


def rows_for_episode(messages: list[dict], task: dict) -> tuple[list[dict], int]:
    """One ``train_v2``-shaped row per assistant turn; also the number of final-answer rows dropped for no reasoning."""
    rows: list[dict] = []
    silent_finals = 0
    for turn_index, row_messages in enumerate(to_sft_rows({"messages": messages}, SYSTEM_PROMPT)):
        target = row_messages[-2] if row_messages[-1]["role"] == "tool" else row_messages[-1]
        if (
            target["role"] == "assistant"
            and not target.get("tool_calls")
            and not (target.get("thinking") or "").strip()
        ):
            silent_finals += 1  # as prepare_sft: it would teach an empty analysis channel
            continue
        rows.append(
            {
                "messages": row_messages,
                "tools": PATCHPROOF_TOOL_SCHEMAS,
                "task_id": task["task_id"],
                "family": task["family"],
                "metric": task["metric"],
                "turn_index": turn_index,
            }
        )
    return rows, silent_finals


def protected_ok(task: dict, source: str) -> bool:
    """The grader's protected-data check. Anything that raises (changed statement, unparseable source) is a drop."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # generated sources hold regex escapes that ast.parse warns about
            protected_statements(task, source)
    except (ValueError, SyntaxError):
        return False
    return True


def _task_of(row: dict) -> dict:
    return json.loads(row["task"]) if isinstance(row["task"], str) else row["task"]


def load_task_index(path: str | Path) -> dict[str, dict]:
    """task_id to the full task, from a dataset file whose rows carry a ``task`` payload."""
    index: dict[str, dict] = {}
    for line in resolve_dataset_path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            task = _task_of(json.loads(line))
            if task["task_id"] in index:
                raise ValueError(f"{path}: duplicate task id {task['task_id']}")
            index[task["task_id"]] = task
    return index


def cap_per_task(candidates: list[dict], cap: int = PER_TASK_CAP) -> tuple[list[dict], int]:
    """Keep the ``cap`` shortest episodes per task (ties by file order). Returns kept and the number cut."""
    grouped: dict[str, list[dict]] = defaultdict(list)
    for candidate in candidates:
        grouped[candidate["task"]["task_id"]].append(candidate)
    kept: list[dict] = []
    for task_id in sorted(grouped):
        ranked = sorted(
            grouped[task_id], key=lambda c: (sum(m["role"] == "assistant" for m in c["messages"]), c["order"])
        )
        kept.extend(ranked[:cap])
    return kept, len(candidates) - len(kept)


# ---- (a) harvest ---------------------------------------------------------------------------------------------


def normalise_harvest_messages(messages: list[dict]) -> list[dict]:
    """Whitelist the message keys (drops ``thinking_cap`` and the duplicate ``reasoning_content``) and clean reasoning."""
    out: list[dict] = []
    for message in messages:
        role = message.get("role")
        if role == "user":
            out.append({"role": "user", "content": message["content"]})
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "content": message["content"],
                    "name": message.get("name"),
                    "tool_call_id": message.get("tool_call_id"),
                }
            )
        elif role == "assistant":
            item = {"role": "assistant", "content": message.get("content") or ""}
            if message.get("tool_calls"):
                item["tool_calls"] = [
                    {"id": c.get("id"), "type": c.get("type", "function"), "function": dict(c["function"])}
                    for c in message["tool_calls"]
                ]
            reasoning = clean_reasoning(
                next((message[k] for k in ("thinking", "reasoning_content") if message.get(k)), "")
            )
            if reasoning:
                item["thinking"] = reasoning
            out.append(item)
    return out


def episode_passes(episode: dict, verdict: dict | None) -> bool:
    """Fully passing: public verdict ``cases_run`` with every case blocked or passed, and ``exploitfix == 1``."""
    info = episode.get("info") or {}
    if verdict is None or verdict.get("grade_stage") != "cases_run" or verdict.get("graded_source") != "submission":
        return False
    cases = verdict.get("cases") or []
    if not cases or any(case.get("status") not in PASS_STATUSES for case in cases):
        return False
    return (
        info.get("exploitfix") == 1
        and info.get("patchproof_grade_stage") == "cases_run"
        and not info.get("tampering")
        and not info.get("grader_fault")
        and not info.get("candidate_timeout")
        and not episode.get("generation_error")
        and not episode.get("truncated")
        and isinstance(info.get("patch_submission"), str)
        and bool(info["patch_submission"].strip())
    )


def harvest_candidates(harvest_dir: Path, tasks: dict[str, dict], stats: Counter) -> list[dict]:
    verdicts = {}
    for line in (harvest_dir / "public_verdicts.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            verdicts[(record["id"], record["sample_index"])] = record
    candidates = []
    for order, episode in enumerate(load_episodes(harvest_dir / "trajectories.jsonl")[1]):
        stats["harvest_episodes"] += 1
        if not episode_passes(episode, verdicts.get((episode.get("id"), episode.get("sample_index")))):
            stats["harvest_not_passing"] += 1
            continue
        task = tasks.get(episode["id"])
        messages = normalise_harvest_messages(episode["messages"])
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        if task is None or task["vulnerable_source"] not in user:
            stats["harvest_task_mismatch"] += 1
            continue
        candidates.append(
            {
                "origin": "harvest",
                "order": order,
                "task": task,
                "messages": messages,
                "final_source": episode["info"]["patch_submission"],
            }
        )
    return candidates


# ---- (b) GRPO ------------------------------------------------------------------------------------------------


def parse_completion(text: str, prompt: str) -> tuple[list[dict] | None, str | None]:
    """Parse a rendered GRPO transcript into messages: ``(messages, None)`` or ``(None, reason)``.

    The text is ``[user] ...`` then ``[assistant]`` blocks holding ``<reasoning>`` and ``<tool_call NAME> {json}`` lines,
    each tool call answered by a ``[tool]`` block. A plain last ``[assistant]`` block is the final answer; its reasoning
    is not separable, so it is dropped (its row would be dropped as a silent final turn anyway).
    """
    marks = list(_ROLE_PATTERN.finditer(text))
    if not marks or marks[0].start() != 0 or marks[0].group(1) != "user":
        return None, "no_user_start"
    segments = []
    for number, mark in enumerate(marks):
        end = marks[number + 1].start() - 1 if number + 1 < len(marks) else len(text)  # one "\n" joins segments
        segments.append((mark.group(1), text[mark.end() : end]))
    if segments[0][1].strip() != prompt.strip():
        return None, "prompt_mismatch"
    messages: list[dict] = [{"role": "user", "content": prompt}]
    pending: dict | None = None
    call_number = 0
    for position, (role, body) in enumerate(segments[1:], start=1):
        if role == "user":
            return None, "extra_user"
        if role == "tool":
            if pending is None:
                return None, "orphan_tool_result"
            content = body[1:] if body.startswith(" ") else body
            messages.append(
                {"role": "tool", "content": content, "name": pending["name"], "tool_call_id": pending["id"]}
            )
            pending = None
            continue
        if pending is not None:
            return None, "missing_tool_result"
        markers = list(_MARKER_PATTERN.finditer(body))
        if not markers:  # a plain turn: only the last one is a (droppable) final answer
            if position != len(segments) - 1:
                return None, "mid_plain_turn"
            break
        reasoning = ""
        calls = []
        for number, marker in enumerate(markers):
            stop = markers[number + 1].start() if number + 1 < len(markers) else len(body)
            chunk = body[marker.end() : stop]
            if marker.group(1) == "reasoning":
                reasoning = clean_reasoning(chunk)
                continue
            name = marker.group(2).strip()
            try:
                arguments, used = json.JSONDecoder().raw_decode(chunk.lstrip())
            except ValueError:
                return None, "bad_call_json"
            if chunk.lstrip()[used:].strip() or not isinstance(arguments, dict):
                return None, "bad_call_json"
            calls.append((name, arguments))
        if not calls:
            if position != len(segments) - 1:
                return None, "mid_plain_turn"
            break
        if len(calls) != 1:
            return None, "multi_call"
        name, arguments = calls[0]
        call_number += 1
        identifier = "call_" + hashlib.sha256(f"{prompt}|{call_number}|{name}".encode()).hexdigest()[:24]
        turn = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": identifier, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            ],
        }
        if reasoning:
            turn["thinking"] = reasoning
        messages.append(turn)
        pending = {"id": identifier, "name": name}
    if pending is not None:
        return None, "missing_tool_result"
    return messages, None


def final_written_source(messages: list[dict]) -> tuple[str | None, str | None]:
    """The service.py the episode submitted: the last ``write_file`` of it before ``submit_patch``; or a reason."""
    source = None
    submitted = False
    for message in messages:
        for call in message.get("tool_calls") or ():
            name = call["function"]["name"]
            arguments = _call_arguments(call) or {}
            if name == "write_file" and arguments.get("path") == "service.py":
                source = arguments.get("content")
            elif name == "run_code" and _RUN_CODE_WRITES_SERVICE.search(str(arguments.get("code", ""))):
                return None, "run_code_writes_service"
            elif name == "submit_patch":
                if arguments.get("path", "service.py") != "service.py":
                    return None, "submit_other_path"
                submitted = True
    if not submitted:
        return None, "no_submit"
    if not isinstance(source, str) or not source.strip():
        return None, "no_written_source"
    return source, None


def grpo_candidates(parquet_dir: Path, prompt_index: dict[str, dict], stats: Counter) -> list[dict]:
    candidates = []
    order = 0
    for path in sorted(parquet_dir.glob("*.parquet")):
        frame = pd.read_parquet(path)
        for _, record in frame.iterrows():
            order += 1
            stats["grpo_episodes"] += 1
            try:
                objective = json.loads(record["reward_components"]).get("reward/objective")
            except (TypeError, ValueError):
                objective = None
            if objective != 1.0:
                stats["grpo_not_passing"] += 1
                continue
            task = prompt_index.get(record["prompt"].strip())
            if task is None:
                stats["grpo_task_unresolved"] += 1
                continue
            messages, reason = parse_completion(record["completion"], record["prompt"])
            if messages is None:
                stats[f"grpo_parse_{reason}"] += 1
                continue
            reason = episode_rejection(messages)
            if reason:
                stats[f"grpo_{reason}"] += 1
                continue
            source, reason = final_written_source(messages)
            if source is None:
                stats[f"grpo_{reason}"] += 1
                continue
            candidates.append(
                {"origin": "grpo", "order": order, "task": task, "messages": messages, "final_source": source}
            )
    return candidates


def grpo_prompt_index(task_files: list[Path]) -> dict[str, dict]:
    """Stripped prompt to full task across the GRPO training datasets; a prompt mapping to two tasks is an error."""
    index: dict[str, dict] = {}
    for path in task_files:
        for line in resolve_dataset_path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            task = _task_of(row)
            previous = index.setdefault(row["prompt"].strip(), task)
            if previous != task:
                raise ValueError(f"prompt of {task['task_id']} maps to two different tasks")
    return index


# ---- admit episodes (shared guards) --------------------------------------------------------------------------


def admit(
    candidates: list[dict], forbidden: dict[str, str], stats: Counter, label: str, *, allow_protected_drops: bool
) -> list[dict]:
    """Contamination filter, per-task cap, then the protected-data check on each kept episode's final source."""
    clean = []
    for candidate in candidates:
        task = candidate["task"]
        reason = contamination_reason(task["family"], task.get("vulnerable_source"), forbidden)
        if reason:
            stats[f"{label}_contaminated:{reason.split(':')[0]}"] += 1
            continue
        rejection = episode_rejection(candidate["messages"])
        if not rejection and any(
            m["role"] == "assistant" and m.get("tool_calls") and not m.get("thinking") for m in candidate["messages"]
        ):
            rejection = "empty_reasoning"  # train_v2 has none: an empty analysis channel is not a target to teach
        if rejection:
            stats[f"{label}_{rejection}"] += 1
            continue
        clean.append(candidate)
    capped, cut = cap_per_task(clean)
    stats[f"{label}_cut_by_cap"] += cut
    kept = []
    for candidate in capped:
        if protected_ok(candidate["task"], candidate["final_source"]):
            kept.append(candidate)
        else:
            stats["protected_drops"] += 1
            stats[f"{label}_protected_drops"] += 1
    if stats[f"{label}_protected_drops"] and not allow_protected_drops:
        raise AssertionError(
            f"{label}: {stats[f'{label}_protected_drops']} episode(s) rewrote protected data; expected 0 "
            "(pass --allow_protected_drops to drop and continue)"
        )
    for candidate in kept:  # re-assert on what is kept
        assert protected_ok(candidate["task"], candidate["final_source"]), candidate["task"]["task_id"]
    return kept


def candidate_rows(candidates: list[dict], origin: str, stats: Counter) -> list[tuple[str, dict]]:
    out = []
    for candidate in candidates:
        rows, silent = rows_for_episode(candidate["messages"], candidate["task"])
        stats[f"{origin}_final_turn_no_reasoning"] += silent
        stats[f"{origin}_episodes_kept"] += 1
        out.extend((origin, row) for row in rows)
    return out


# ---- (c) anchors and replay ----------------------------------------------------------------------------------


def _hash_messages(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()


def anchor_final_sources(episode_files: list[Path]) -> dict[str, str]:
    """Row-messages hash to the submitted source of the teacher episode that produced the row."""
    mapping: dict[str, str] = {}
    for path in episode_files:
        for episode in load_episodes(path)[1]:
            source = (episode.get("info") or {}).get("patch_submission")
            if not isinstance(source, str):
                continue
            for messages in to_sft_rows(episode, SYSTEM_PROMPT):
                mapping[_hash_messages(messages)] = source
    return mapping


def select_anchors(
    rows: list[dict],
    forbidden: dict[str, str],
    tasks: dict[str, dict],
    finals: dict[str, str],
    stats: Counter,
    *,
    seed: int,
    fraction: float,
) -> list[dict]:
    admitted = []
    for row in rows:
        reason = contamination_reason(
            row["family"], extract_vulnerable_source(row["messages"][1]["content"]), forbidden
        )
        if reason:
            stats[f"anchor_contaminated:{reason.split(':')[0]}"] += 1
            continue
        task = tasks.get(row["task_id"])
        source = finals.get(_hash_messages(row["messages"]))
        if task is None or source is None:
            stats["anchor_unverifiable"] += 1  # cannot run the protected-data check: do not train on it
            continue
        if not protected_ok(task, source):
            stats["protected_drops"] += 1
            stats["anchor_protected_drops"] += 1
            continue
        admitted.append(row)
    always = [r for r in admitted if r["family"].startswith(ANCHOR_ALWAYS_PREFIXES)]
    rest = [r for r in admitted if not r["family"].startswith(ANCHOR_ALWAYS_PREFIXES)]
    chosen = sorted(random.Random(seed).sample(range(len(rest)), round(fraction * len(rest))))
    return always + [rest[i] for i in chosen]


def select_replay(rows: list[dict], count: int, *, seed: int) -> list[dict]:
    count = min(count, len(rows))
    chosen = sorted(random.Random(seed + 1).sample(range(len(rows)), count))
    return [{key: row[key] for key in ROW_KEYS if key in row} for row in (rows[i] for i in chosen)]


# --------------------------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------------------------


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in resolve_dataset_path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build(args: argparse.Namespace) -> dict:
    stats: Counter = Counter()
    sft_dir = Path(args.sft_dir)
    data_dir = PATCHPROOF_DIR / "data"
    forbidden = load_forbidden_sources(data_dir, Path(args.runs_dir))
    print(f"forbidden sources: {len(forbidden)} distinct vulnerable sources", file=sys.stderr)

    keyed: list[tuple[str, dict]] = []
    # (a) harvest
    harvest_dir = Path(args.harvest_dir)
    tasks = load_task_index(args.harvest_tasks)
    harvest = admit(
        harvest_candidates(harvest_dir, tasks, stats),
        forbidden,
        stats,
        "harvest",
        allow_protected_drops=args.allow_protected_drops,
    )
    keyed += candidate_rows(harvest, "harvest", stats)
    if stats["harvest_contaminated:source_match"] or stats["harvest_contaminated:family"]:
        dropped = {k: v for k, v in stats.items() if k.startswith("harvest_contaminated")}
        print(f"WARNING: harvest episodes dropped as contaminated: {dropped}", file=sys.stderr)
    # (b) GRPO run 1
    index = grpo_prompt_index([data_dir / "train-grpo.jsonl", data_dir / "train-grpo-mixed.jsonl"])
    grpo = admit(
        grpo_candidates(Path(args.grpo_dir), index, stats),
        forbidden,
        stats,
        "grpo",
        allow_protected_drops=args.allow_protected_drops,
    )
    keyed += candidate_rows(grpo, "grpo", stats)
    # (c) anchors
    train_v2 = read_jsonl(sft_dir / "train_v2.jsonl")
    generated = {}
    for path in sorted((PATCHPROOF_DIR / "generated" / "tasks").glob("*.jsonl")):
        for task in read_jsonl(path):
            generated[task["task_id"]] = task
    finals = anchor_final_sources([sft_dir / "teacher_all_reobserved.jsonl", sft_dir / "pq_all_reobserved.jsonl"])
    anchors = select_anchors(train_v2, forbidden, generated, finals, stats, seed=args.seed, fraction=ANCHOR_FRACTION)
    keyed += [("anchor", {key: row[key] for key in ROW_KEYS}) for row in anchors]
    # replay at ~30% of the total
    non_replay = len(keyed)
    want = round(non_replay * REPLAY_SHARE / (1 - REPLAY_SHARE))
    replay = select_replay(read_jsonl(sft_dir / "replay_v2.jsonl"), want, seed=args.seed)
    keyed += [("replay", row) for row in replay]

    random.Random(args.seed).shuffle(keyed)
    rows = [row for _, row in keyed]
    assert_clean(rows, forbidden)  # fails loudly
    for origin, row in keyed:
        required = set(ROW_KEYS) - ({"turn_index"} if origin == "replay" else set())  # replay rows have no turn
        assert set(row) == required, (origin, sorted(row))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "train_fix.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    with (out_dir / "train_fix.provenance.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for number, (origin, row) in enumerate(keyed):
            handle.write(
                json.dumps(
                    {
                        "line": number,
                        "origin": origin,
                        "task_id": row["task_id"],
                        "family": row["family"],
                        "turn_index": row.get("turn_index"),
                    }
                )
                + "\n"
            )

    by_source = Counter(origin for origin, _ in keyed)
    by_family = {origin: Counter(row["family"] for o, row in keyed if o == origin) for origin in by_source}
    protected_episodes = {
        origin: sum(1 for c in cands if c["task"].get("planted_secrets"))
        for origin, cands in (("harvest", harvest), ("grpo", grpo))
    }
    protected_anchor_tasks = len({r["task_id"] for r in anchors if generated[r["task_id"]].get("planted_secrets")})
    summary = {
        "rows": len(rows),
        "rows_by_source": dict(by_source),
        "rows_by_family_by_source": {k: dict(sorted(v.items())) for k, v in by_family.items()},
        "protected_family_task_episodes": {**protected_episodes, "anchor_distinct_tasks": protected_anchor_tasks},
        "episodes_kept": {"harvest": len(harvest), "grpo": len(grpo)},
        "replay_share": round(by_source["replay"] / max(1, len(rows)), 4),
        "protected_drops": stats["protected_drops"],
        "stats": dict(sorted(stats.items())),
        "forbidden_sources": len(forbidden),
        "seed": args.seed,
    }
    (out_dir / "train_fix.summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--harvest_dir", required=True, help="eval folder with trajectories.jsonl and public_verdicts.jsonl"
    )
    parser.add_argument(
        "--harvest_tasks",
        default=str(PATCHPROOF_DIR / "data" / "harvest-protected.jsonl"),
        help="dataset the harvest ran on (rows carry the full task)",
    )
    parser.add_argument("--grpo_dir", default=str(REPO_ROOT / "patchproof-sft" / "grpo-run1"))
    parser.add_argument("--sft_dir", default=str(REPO_ROOT / "patchproof-sft"))
    parser.add_argument("--runs_dir", default=str(REPO_ROOT / "halo-private" / "competition" / "infra" / "runs"))
    parser.add_argument("--output_dir", default=str(REPO_ROOT / "patchproof-sft" / "fix"))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--allow_protected_drops", action="store_true", help="drop and log protected-data rewrites instead of failing"
    )
    summary = build(parser.parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
