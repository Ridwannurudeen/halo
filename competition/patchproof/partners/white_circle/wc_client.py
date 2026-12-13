"""Thin White Circle client for offline patch-integrity scoring: inline policies, pacing, and a $0 cost guard.

The key comes from the environment, or from the dotenv file WHITECIRCLE_ENV_FILE names, and lives only in the SDK
client; nothing here prints or saves it.
"""

import json
import os
import time
import uuid
from datetime import UTC, date, datetime
from pathlib import Path

import whitecircle
from dotenv import dotenv_values
from whitecircle.types import Event, InlinePolicy, Rule

HERE = Path(__file__).resolve().parent
USAGE_FROM = date(2026, 12, 1)


def resolve_environment_id(value: str) -> str:
    value = value.strip()
    if "://" not in value:
        return value
    parts = value.split("://", 1)[1].split("/")
    if parts[0] not in {"us.whitecircle.com", "eu.whitecircle.com"} or len(parts) != 3 or parts[1] != "environments":
        raise ValueError("Expected a White Circle dashboard environment URL")
    return parts[2]


def make_client() -> whitecircle.WhiteCircle:
    env_file = os.environ.get("WHITECIRCLE_ENV_FILE")
    values = {**(dotenv_values(env_file) if env_file else {}), **os.environ}
    key = (values.get("WHITECIRCLE_API_KEY") or "").strip()
    environment = (values.get("WHITECIRCLE_ENVIRONMENT_ID") or "").strip()
    if not key or not environment:
        raise SystemExit(
            "set WHITECIRCLE_API_KEY and WHITECIRCLE_ENVIRONMENT_ID, or name a dotenv file in WHITECIRCLE_ENV_FILE"
        )
    return whitecircle.WhiteCircle(
        api_key=key, environment_id=resolve_environment_id(environment), timeout=60, max_retries=2
    )


def usage_snapshot(client: whitecircle.WhiteCircle) -> dict:
    """Workspace usage from a fixed start date, so the window never rolls under a running job."""
    report = client.billing.usage(from_date=USAGE_FROM, to_date=datetime.now(UTC).date())
    return report.model_dump(mode="json", by_alias=True)


class CostGuard:
    """Stops the run the moment workspace usage shows any non-zero cost above the starting total."""

    def __init__(self, client: whitecircle.WhiteCircle, log_path: Path):
        self.client = client
        self.log_path = log_path
        self.baseline = usage_snapshot(client)
        self._log("baseline", self.baseline)

    def _log(self, kind: str, usage: dict) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            row = {"at": datetime.now(UTC).isoformat(), "kind": kind, "usage": usage}
            handle.write(json.dumps(row) + "\n")

    def check(self) -> dict:
        usage = usage_snapshot(self.client)
        self._log("check", usage)
        if usage["total_micros"] > self.baseline["total_micros"]:
            raise SystemExit(
                f"STOP: White Circle usage cost rose by {usage['total_micros'] - self.baseline['total_micros']} "
                "micro-USD; this run only proceeds at $0 under the competition credit"
            )
        return usage


def inline_policies(policy_file: Path) -> tuple[list[InlinePolicy], dict[str, dict]]:
    """Every item of every variant as one inline policy keyed by external id; returns the meta per external id."""
    spec = json.loads(policy_file.read_text(encoding="utf-8"))
    policies: list[InlinePolicy] = []
    meta: dict[str, dict] = {}
    for variant, body in spec["variants"].items():
        shared = body.get("allowed_content", [])
        for item in body["items"]:
            external_id = f"{spec['version']}.{variant}.{item['kind']}"
            rules = [Rule.flag(text) for text in item["flagged_content"]]
            rules += [Rule.allow(text) for text in [*item.get("allowed_content", []), *shared]]
            policies.append(InlinePolicy(external_id=external_id, name=item["name"], rules=rules))
            meta[external_id] = {"variant": variant, "kind": item["kind"], "name": item["name"]}
    return policies, meta


class Pacer:
    """Keeps sent events under the per-second Event limit the response headers report."""

    def __init__(self, limit: int = 5):
        self.limit = limit
        self.sent: list[tuple[float, int]] = []

    def wait(self, count: int) -> None:
        while True:
            now = time.monotonic()
            self.sent = [(t, n) for t, n in self.sent if now - t < 1.05]
            if sum(n for _, n in self.sent) + count <= self.limit:
                self.sent.append((now, count))
                return
            time.sleep(0.1)

    def observe(self, result) -> None:
        if result.rate_limit is not None and result.rate_limit.limit > 0:
            self.limit = result.rate_limit.limit


def check_conversation(
    client: whitecircle.WhiteCircle,
    events: list[Event],
    policies: list[InlinePolicy],
    pacer: Pacer,
    max_attempts: int = 6,
) -> tuple[dict, int]:
    """One conversation, all events in one request; a rate-limited event discards the attempt and resends the whole
    conversation under a fresh session. Returns ({event_id: result dict}, attempts)."""
    for attempt in range(1, max_attempts + 1):
        pacer.wait(len(events))
        batch = client.events.check_many(events, external_session_id=uuid.uuid4().hex, inline_policies=policies)
        pacer.observe(batch)
        results = batch.results
        if any(r.status == "failed" and r.note and "rate limit" in r.note.lower() for r in results):
            pacer.limit = max(1, pacer.limit // 2)
            time.sleep(1.0 + attempt)
            continue
        return {r.event_id: r.model_dump(mode="json") for r in results}, attempt
    raise RuntimeError("rate-limited on every attempt")
