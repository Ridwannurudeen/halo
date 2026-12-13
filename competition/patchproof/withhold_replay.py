"""Replace the replay rows whose redistribution rights are restricted or unverified with text-free pointers.

    python competition/patchproof/withhold_replay.py --replay patchproof-sft/replay_v2.jsonl \\
        --provenance competition/patchproof/receipts/mmlu-aux-provenance.json --output replay.jsonl

``--provenance`` is the row-level receipt that names each ``cais/mmlu`` auxiliary_train replay row's upstream set. Rows
of an upstream set in ``WITHHELD_SETS`` become pointers in place, as ``rebuild_pointers.py`` reads them: the row's
``task_id``, ``family``, ``metric`` and source coordinates, and a ``withheld`` record with the reason, the SHA-256 of the
original row and the SHA-256 of its prompt (the messages before the first assistant turn, plus the tools). A pointer
holds no message, prompt or answer text. Every other row is copied unchanged. The split, the counts and the hashes are
printed as JSON.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

# Run as "python competition/patchproof/withhold_replay.py" from any cwd, as rebuild_pointers.py does.
_CHECKOUT = Path(__file__).resolve().parents[2]
sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != Path(__file__).resolve().parent]
if str(_CHECKOUT) not in sys.path:
    sys.path.insert(0, str(_CHECKOUT))

from competition.patchproof.rebuild_pointers import row_sha256  # noqa: E402

WITHHELD_SETS = {
    "OBQA": "OpenBookQA has no published data licence (Hub card: license unknown).",
    "RACE": "RACE's non-commercial research licence.",
    "aux_law_90s": "Unverified redistribution rights for aux_law_90s.csv.",
}
_POINTER_SOURCE_FIELDS = ("dataset", "config", "split", "revision", "row", "license", "answered_by")
REGENERATE = "competition/patchproof/rebuild_pointers.py"


def prompt_of(row: dict) -> dict:
    """The row's prompt: the messages before its first assistant turn, and its tools, as ``prompt_sha256`` hashes them."""
    messages = []
    for message in row["messages"]:
        if message["role"] == "assistant":
            break
        messages.append(message)
    return {"messages": messages, "tools": row["tools"] or None}


def pointer_for(row: dict, upstream_set: str) -> dict:
    return {
        "task_id": row["task_id"],
        "family": row["family"],
        "metric": row["metric"],
        "source": {field: row["source"][field] for field in _POINTER_SOURCE_FIELDS},
        "withheld": {
            "reason": WITHHELD_SETS[upstream_set],
            "row_sha256": row_sha256(row),
            "prompt_sha256": row_sha256(prompt_of(row)),
            "regenerate": REGENERATE,
        },
    }


def withhold(rows: list[dict], upstream_sets: dict[str, str]) -> tuple[list[dict], Counter]:
    """``rows`` with each row of a withheld upstream set replaced by its pointer, and the count per set."""
    out, counts = [], Counter()
    for row in rows:
        upstream_set = upstream_sets.get(row["task_id"])
        if upstream_set in WITHHELD_SETS:
            counts[upstream_set] += 1
            out.append(pointer_for(row, upstream_set))
        else:
            out.append(row)
    return out, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", required=True, help="The full replay JSONL (no pointers).")
    parser.add_argument(
        "--provenance", required=True, help="mmlu-aux-provenance.json, the row-level upstream receipt."
    )
    parser.add_argument("--output", required=True, help="The release replay JSONL to write.")
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.replay).read_text(encoding="utf-8").splitlines() if line.strip()]
    if any("withheld" in row for row in rows):
        parser.error("--replay already holds pointers; give the full replay file")
    entries = json.loads(Path(args.provenance).read_text(encoding="utf-8"))["entries"]
    upstream_sets = {entry["row_id"]: entry["upstream_set"] for entry in entries}
    released, counts = withhold(rows, upstream_sets)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for row in released:
            handle.write(json.dumps(row) + "\n")
    print(
        json.dumps({"rows": len(released), "pointers": sum(counts.values()), "per_set": dict(counts)}, sort_keys=True)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
