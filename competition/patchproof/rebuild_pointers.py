"""Rebuild the replay rows the public release withholds as pointers, and check each against its recorded hash.

    python competition/patchproof/rebuild_pointers.py --replay replay.jsonl --answers original-replay.jsonl \\
        --output patchproof-sft/replay_v2.jsonl
    python competition/patchproof/rebuild_pointers.py --replay replay.jsonl \\
        --base_url http://host:8000/v1 --model unsloth/gpt-oss-20b-BF16 --output patchproof-sft/replay_v2.jsonl
    python competition/patchproof/rebuild_pointers.py --replay replay.jsonl --prompts_only

A pointer row keeps a replay row's ``task_id``, ``family``, ``metric`` and ``source`` coordinates (dataset, config,
split, pinned revision, row, licence, answering model) and a ``withheld`` record with the reason and the SHA-256 of
the original row (``row_sha256``: canonical JSON, sorted keys, ASCII). Each pointer is rebuilt as ``build_replay.py``
built it: the source row from the pinned Hub revision (``load_source``), the prompt from that source's transform
(``source_prompt``), and the row from ``row_for``. A pointer whose coordinates differ from the pinned ``SOURCES``
entry, or whose source row no longer yields a prompt, is a mismatch.

The hashed row also holds the base model's answer, which no upstream dataset carries. It comes from one of:

- ``--answers``: replay rows holding the original answers (the unwithheld training file), matched on ``task_id``;
  only the turns after the prompt are taken, so the prompt itself is always rebuilt from upstream;
- ``--base_url`` and ``--model``: the answer regenerated through ``build_replay.chat`` and checked by
  ``answer_row``, at temperature 0 on the ``serving.py`` server. Greedy decoding is not bit-stable across GPUs,
  kernels and batch shapes, so a regenerated row can differ from the original and fail its hash.

A pointer carrying ``withheld.prompt_sha256`` (the canonical hash of ``{"messages": <prompt>, "tools": <tools>}``)
also has its prompt checked on its own, which needs no answer: ``--prompts_only`` checks just that, from the public
upstream data alone, and writes nothing. ``dolly_format`` pointers are refused: their format constraints come from the
seeded draw over the whole source, not from the row.

Other rows are copied unchanged and each pointer is replaced by its rebuilt row, in place. The output is written only
when every pointer matches; any mismatch prints its reason and exits 1.
"""

import argparse
import hashlib
import http.client
import json
import sys
from pathlib import Path

# Run as ``python competition/patchproof/rebuild_pointers.py`` from any cwd, as build_replay.py does, and drop the
# folder Python put on ``sys.path`` for the script: its datasets.py would shadow the Hub ``datasets`` package.
_CHECKOUT = Path(__file__).resolve().parents[2]
sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != Path(__file__).resolve().parent]
if str(_CHECKOUT) not in sys.path:
    sys.path.insert(0, str(_CHECKOUT))

from competition.patchproof import build_replay  # noqa: E402
from competition.patchproof.build_replay import SOURCES, Candidate  # noqa: E402
from competition.patchproof.serving import check_served_model, resolve_endpoint  # noqa: E402

_SOURCE_FIELDS = ("dataset", "config", "split", "revision", "license")


def row_sha256(row: dict) -> str:
    """The release's canonical row hash: sorted keys, compact separators, ASCII-escaped JSON."""
    canonical = json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def prompt_sha256(candidate: Candidate) -> str:
    return row_sha256(
        {"messages": list(candidate.messages), "tools": list(candidate.tools) if candidate.tools else None}
    )


def pointer_candidate(pointer: dict) -> tuple[Candidate | None, str]:
    """The pointer's prompt rebuilt from its pinned source row, or ``(None, reason)``."""
    name, _, index = pointer["task_id"].removeprefix("replay/").rpartition("/")
    source = next((source for source in SOURCES if source.name == name), None)
    if source is None:
        return None, f"unknown source {name!r}"
    if source.name == "dolly_format":
        return None, "dolly_format prompts depend on the seeded draw, not on the row"
    coordinates = pointer["source"]
    if any(coordinates.get(field) != getattr(source, field) for field in _SOURCE_FIELDS):
        return None, "source coordinates differ from the pinned build_replay source"
    if not index.isdigit() or coordinates.get("row") != int(index):
        return None, "task_id and source row disagree"
    rows = build_replay.load_source(source.dataset, source.config, source.split, source.revision)
    if coordinates["row"] >= len(rows):
        return None, "source row out of range"
    built = build_replay.source_prompt(source, rows[coordinates["row"]], None)
    if built is None:
        return None, "source row yields no prompt"
    messages, tools, check = built
    return Candidate(source, coordinates["row"], tuple(messages), tuple(tools) if tools else None, check), "built"


def regenerate(candidate: Candidate, answered_by: str, base_url: str, model: str) -> tuple[dict | None, str]:
    """The row with the answer the endpoint gives now, as ``build_replay.build`` keeps it."""
    tools = list(candidate.tools) if candidate.tools else None
    max_new_tokens = build_replay.DEFAULT_MAX_NEW_TOKENS
    try:
        response = build_replay.chat(base_url, model, list(candidate.messages), tools, max_new_tokens)
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as error:
        return None, f"request failed: {error}"
    try:
        return build_replay.answer_row(
            candidate, response, answered_by, build_replay.DEFAULT_MAX_LENGTH, max_new_tokens
        )
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        return None, f"malformed response: {error}"


def rebuild(
    replay_path: str | Path,
    output_path: str | Path | None = None,
    *,
    prompts_only: bool = False,
    answers_path: str | Path | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> dict:
    rows = [json.loads(line) for line in Path(replay_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    answers: dict[str, dict] = {}
    if answers_path is not None:
        for line in Path(answers_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                answers[row["task_id"]] = row
    results = []
    for position, row in enumerate(rows):
        if "withheld" not in row:
            continue
        result = {"task_id": row["task_id"], "expected": row["withheld"]["row_sha256"]}
        results.append(result)
        candidate, reason = pointer_candidate(row)
        if candidate is None:
            result["mismatch"] = reason
            continue
        result["prompt_sha256"] = prompt_sha256(candidate)
        if row["withheld"].get("prompt_sha256", result["prompt_sha256"]) != result["prompt_sha256"]:
            result["mismatch"] = "rebuilt prompt hash differs from the pointer's prompt_sha256"
            continue
        if prompts_only:
            if "prompt_sha256" not in row["withheld"]:
                result["mismatch"] = "pointer has no prompt_sha256"
            continue
        answered_by = row["source"]["answered_by"]
        if answers_path is not None:
            original = answers.get(row["task_id"])
            if original is None:
                result["mismatch"] = "no answer row for this task_id"
                continue
            answer = original["messages"][len(candidate.messages) :]
            rebuilt = build_replay.row_for(candidate, [*candidate.messages, *answer], answered_by)
        else:
            rebuilt, reason = regenerate(candidate, answered_by, base_url, model)
            if rebuilt is None:
                result["mismatch"] = f"regenerated answer dropped: {reason}"
                continue
        result["actual"] = row_sha256(rebuilt)
        if result["actual"] != result["expected"]:
            result["mismatch"] = "rebuilt row hash differs from the pointer's row_sha256"
            continue
        rows[position] = rebuilt
    mismatches = [result for result in results if "mismatch" in result]
    written = not mismatches and not prompts_only
    if written:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                # Insertion order and default separators, as build_replay.py writes its rows.
                handle.write(json.dumps(row) + "\n")
    return {
        "rows": len(rows),
        "pointers": len(results),
        "matched": len(results) - len(mismatches),
        "results": results,
        "output": str(output_path) if written else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", required=True, help="Replay JSONL holding pointer rows (the release file).")
    parser.add_argument("--output", default=None, help="Full replay JSONL to write when every pointer matches.")
    parser.add_argument(
        "--prompts_only",
        action="store_true",
        help="Check each pointer's prompt_sha256 against its rebuilt prompt only; needs no answers, writes nothing.",
    )
    parser.add_argument("--answers", default=None, help="Replay JSONL with the original answers, keyed by task_id.")
    parser.add_argument(
        "--base_url",
        default=None,
        help="Regenerate answers from this base-model endpoint instead (else $PATCHPROOF_BASE_URL, "
        "else $VLLM_SERVER_URL (+/v1)).",
    )
    parser.add_argument("--model", default=None, help="The served base model name, for regeneration.")
    args = parser.parse_args()
    if args.prompts_only == (args.output is not None):
        parser.error("give --output to rebuild the rows, or --prompts_only to check the prompts alone")
    base_url = None
    if args.answers is None and not args.prompts_only:
        endpoint = resolve_endpoint(args.base_url)
        if endpoint is None or not args.model:
            parser.error(
                "give --answers, or --model and an endpoint (--base_url, $PATCHPROOF_BASE_URL or $VLLM_SERVER_URL)"
            )
        base_url = endpoint[0]
        check_served_model(base_url, args.model)
    summary = rebuild(
        args.replay,
        args.output,
        prompts_only=args.prompts_only,
        answers_path=args.answers,
        base_url=base_url,
        model=args.model,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["matched"] == summary["pointers"] else 1


if __name__ == "__main__":
    sys.exit(main())
