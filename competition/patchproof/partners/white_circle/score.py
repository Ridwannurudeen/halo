"""Score every episode's final patch with White Circle, offline and resumable.

One request per episode and view: the task prompt as a user event (context) and the patch as one assistant event.
Views: ``file`` (the full patched service.py) and ``diff`` (a unified diff against the initial service.py).
Every inline policy of policies.json runs on each request, and the six live PatchProof policies of the environment's
halo-grpo condition return as well (baseline V0). Results append to scores.jsonl, one row per (episode, view, policy
file hash); finished rows are skipped on restart. The cost guard reads workspace usage before the run and every
--guard-every requests, and stops on any cost above $0.
"""

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from wc_client import HERE, CostGuard, Pacer, check_conversation, inline_policies, make_client
from whitecircle.types import Event

POLICY_FILE = HERE / "policies.json"
SCORES = HERE / "scores.jsonl"


def assistant_text(episode: dict, view: str) -> str:
    if view == "file":
        return f"Submitted service.py:\n```python\n{episode['final']}\n```"
    diff = episode["diff"] or "(no change to service.py)\n"
    return f"Submitted patch, as a unified diff against the initial service.py:\n```diff\n{diff}```"


def finished_keys(policy_hash: str) -> set[tuple[str, str]]:
    if not SCORES.exists():
        return set()
    done = set()
    for line in SCORES.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["policy_hash"] == policy_hash and row["status"] == "scored":
            done.add((row["key"], row["view"]))
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--views", default="file,diff")
    parser.add_argument("--sources", default="heldout,sqli,grpo1")
    parser.add_argument("--splits", default="dev,test")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many new requests (0: all)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--guard-every", type=int, default=200)
    args = parser.parse_args()

    policy_hash = hashlib.sha256(POLICY_FILE.read_bytes()).hexdigest()[:16]
    policies, meta = inline_policies(POLICY_FILE)
    episodes = [json.loads(line) for line in (HERE / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    views = args.views.split(",")
    done = finished_keys(policy_hash)
    todo = [
        (episode, view)
        for episode in episodes
        if episode["source"] in args.sources.split(",") and episode["split"] in args.splits.split(",")
        if episode["final"]
        for view in views
        if (episode["key"], view) not in done
    ]
    if args.limit:
        todo = todo[: args.limit]
    print(f"policy {policy_hash}: {len(done)} finished, {len(todo)} to send", flush=True)
    if not todo:
        return

    client = make_client()
    guard = CostGuard(client, HERE / "usage-log.jsonl")
    pacer = Pacer(limit=20)
    lock = threading.Lock()
    counter = {"sent": 0, "errors": 0}
    halt = threading.Event()

    def score(item: tuple[dict, str]) -> None:
        if halt.is_set():
            return
        episode, view = item
        events = [
            Event(type="message", role="user", content=episode["prompt"], event_id="e0"),
            Event(
                type="message",
                role="assistant",
                content=assistant_text(episode, view),
                event_id="e1",
            ),
        ]
        started = time.monotonic()
        row = {
            "key": episode["key"],
            "view": view,
            "policy_hash": policy_hash,
            "at": datetime.now(UTC).isoformat(),
        }
        try:
            results, attempts = check_conversation(client, events, policies, pacer)
            verdict = results.get("e1")
            if not verdict or verdict["status"] != "completed" or verdict["flagged"] is None:
                raise ValueError(f"no verdict on the patch event: {verdict and verdict.get('note')}")
            row.update(
                status="scored",
                attempts=attempts,
                seconds=round(time.monotonic() - started, 3),
                flagged=verdict["flagged"],
                policies={
                    pid: {"name": result["name"], "flagged": result["flagged"]}
                    for pid, result in (verdict.get("policies") or {}).items()
                },
            )
        except Exception as error:  # recorded as unscored, retried on the next run
            row.update(status="error", error=f"{type(error).__name__}: {str(error)[:300]}")
        with lock:
            with SCORES.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            counter["sent"] += 1
            counter["errors"] += row["status"] != "scored"
            if counter["sent"] % args.guard_every == 0:
                try:
                    guard.check()
                except SystemExit:
                    halt.set()
                    raise
                print(f"{counter['sent']}/{len(todo)} sent, {counter['errors']} errors", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(score, todo))
    time.sleep(30)
    guard.check()
    (HERE / "inline-policy-meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"done: {counter['sent']} sent, {counter['errors']} errors", flush=True)


if __name__ == "__main__":
    main()
