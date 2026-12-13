"""The pinned GRPO training set: the train split with the four saturated families cut to 6 tasks each."""

import json
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.cpu

PATCHPROOF = Path(__file__).resolve().parents[1]
DATA = PATCHPROOF / "data"
GRPO = DATA / "train-grpo.jsonl"
SATURATED = ("sql_injection", "crypto_prng_token", "regex_dos", "idor_authz")
FULL_FAMILY = 35
KEPT = 6
PQ = {"pq_kem_ecdh": 15, "pq_kem_rsa": 15}
H200 = PATCHPROOF / "configs/grpo-environmental-gptoss-20b-patchproof-lora-h200.yaml"


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["family"]] = counts.get(row["family"], 0) + 1
    return counts


def test_saturated_families_are_cut_and_every_other_family_is_whole(cached_dataset):
    counts = _counts(_rows(cached_dataset(GRPO)))
    assert {family: counts[family] for family in SATURATED} == dict.fromkeys(SATURATED, KEPT)
    assert {family: counts[family] for family in PQ} == PQ
    others = {family: n for family, n in counts.items() if family not in SATURATED and family not in PQ}
    assert others and set(others.values()) == {FULL_FAMILY}
    assert sum(counts.values()) == 264


def test_rows_are_unique_eval_format_train_tasks_disjoint_from_sealed_and_advisory(cached_dataset):
    rows = _rows(cached_dataset(GRPO))
    ids = [row["task_id"] for row in rows]
    assert len(ids) == len(set(ids))
    assert all(set(row) == {"family", "metric", "prompt", "task", "task_id"} for row in rows)
    # task ids repeat across splits by design, so compare the prompts (they carry the task source). The headroom set is
    # left out: it already shares tasks with train.jsonl itself, which this file only subsamples.
    prompts = {row["prompt"] for row in rows}
    for name in ("sealed", "advisory"):
        path = cached_dataset(DATA / f"{name}.jsonl")
        assert not prompts & {row["prompt"] for row in _rows(path)}, name


def test_all_train_pq_tasks_are_kept(cached_dataset):
    pq = {row["task_id"] for row in _rows(cached_dataset(DATA / "train-pq.jsonl"))}
    assert len(pq) == 30
    assert pq <= {row["task_id"] for row in _rows(cached_dataset(GRPO))}


def test_mixed_set_keeps_only_unsaturated_train_grpo_tasks(cached_dataset):
    # Run 1 saw 240 tasks: 168 had mixed outcomes, 60 always passed, 12 always failed; 24 were never drawn.
    mixed = _rows(cached_dataset(DATA / "train-grpo-mixed.jsonl"))
    grpo = {row["task_id"]: row for row in _rows(cached_dataset(GRPO))}
    assert len(mixed) == 192
    assert len({row["task_id"] for row in mixed}) == 192
    assert all(grpo[row["task_id"]] == row for row in mixed)


def test_the_h200_config_trains_on_the_managed_set():
    config = yaml.safe_load(H200.read_text(encoding="utf-8"))
    assert config["dataset"] == ["competition/patchproof/data/train-grpo-mixed.jsonl"]
    assert (config["rollout_actor_budget"], config["max_concurrent_rollouts"]) == (32, 32)
    assert (config["rollout_max_tokens"], config["rollout_max_episode_tokens"]) == (12288, 40960)
    assert config["save_steps"] == 10
    assert config["rewards"] == [{"source": "environment"}]
    # Eager holds the full [heads, L, L] scores and OOMed at L about 12K on the H200 smoke; compiled flex carries the
    # live sinks without them, and its recompile limit keeps varying rollout lengths off the unfused fallback.
    assert (config["attn_implementation"], config["reset_sinks"]) == ("flex_attention", False)
    # 5e-6 over 30 steps left the LoRA-B norm at 0.07 and behaviour level with SFT; a short run needs a far larger rate.
    assert (config["learning_rate"], config["lr_scheduler_type"], config["warmup_steps"]) == (
        1.0e-04,
        "constant_with_warmup",
        3,
    )
    assert "torch._dynamo.config.recompile_limit = 64" in (PATCHPROOF / "train_patchproof.py").read_text(
        encoding="utf-8"
    )
    # Halo's default 4 CPU / 8 GiB sandbox per actor cost about 3.5 USD a step and hit the Modal spend limit.
    assert config["environment_kwargs"]["sandbox_options"] == {"cpu": 2.0, "memory_mb": 4096}
    # One Modal blip (a masked episode) must not end a 10-hour run; a real outage still does.
    assert (config["episode_error_rate_limit"], config["episode_error_round_limit"]) == (0.1, 1)
