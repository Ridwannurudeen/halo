"""One-command PatchProof eval through Halo's env eval tooling, sized for the judged rerun.

    PATCHPROOF_BASE_URL=http://host:8000/v1 \\
    python competition/patchproof/eval_patchproof.py \\
        --model unsloth/gpt-oss-20b-BF16 [--adapter <lora-repo>] [--seed 20270101]

Judged mode (the default) regenerates the whole sealed plan from ``--seed``: 35 fresh
items from each ExploitFix family and 12 PQ items, 152 items total, one sample each.
One ``eval_env`` process runs a rolling pool at ``--concurrency 32``. ``--wave_size``
can split a diagnostic run into separate processes; it is unset for the judged run.

Hard time budget. A run owns ``--time_budget`` seconds (default 6000), leaving twenty
minutes of the two-hour allowance. Every budgeted episode has an 1800 s stall guard,
shortened when the process timeout cannot fit startup and the closing grade reserve.
At the deadline the request is cancelled; partial trajectories preserve episodes that
finished before the process budget. The summary names every skipped item.

Eval contract. ``--training_config`` (default ``configs/eval-contract-gptoss-20b.yaml``) fixes what
an episode runs under: the turn budget, the grading options, the token caps, the stop token and the
sampling, a frozen copy of the hero GRPO run's that a test keeps equal to it. The score is the
environment's own grade (``reward_terms`` is pinned in ``--env_kwargs``). Each client attempt of a request
times out after ``REQUEST_TIMEOUT_S`` (600 s); the 1800 s stall guard bounds repeated attempts
in a budgeted run. ``--training_config none`` runs
under ``eval_env``'s own defaults. Under the default contract an explicit ``--model`` of another known
model family is refused.

Endpoint. The organizers start the model server themselves; this script only finds it:
``--base_url``, else ``$PATCHPROOF_BASE_URL``, else ``$VLLM_SERVER_URL`` (+``/v1``). With none of
them it starts the pinned vLLM compose service when docker and the compose file exist (a dev box),
and otherwise stops with a message. It never assumes localhost. ``--adapter <repo>`` serves a LoRA
beside the base under the served name ``patchproof`` when it manages the server; ``--served_name`` names a
model or adapter the organizers' server serves under another name. Before scoring, the run checks that the
endpoint's ``/v1/models`` lists the served name. Generation errors count as failed attempts in the metrics
and invalidate the run (exit code 3). Partial runs also fail acceptance (exit code 4).

Offline. Managed datasets are resolved from verified local copies or pinned Hugging Face snapshots; private
snapshots require Hub authentication until published. Cache them before an offline run. The eval also calls the
model endpoint (and, for ``/health``, its host) and may make the bounded Hub fetch described below. The OpenAI client
uses the keyless-server placeholder, and the eval installs nothing. The contract's model config and tokenizer (its stop token and
reasoning cap) are read from the local Hugging Face cache with the Hub switched off when they are all
there, whether or not ``HF_HUB_OFFLINE`` is set. Otherwise, unless the Hub is switched off, they are
fetched once for at most ``HUB_FETCH_TIMEOUT_S``, and the waves then run with the Hub off.
If the files are unavailable the run exits non-zero, keeping the contract's stop token and reasoning cap.
The summary's ``tokenizer_source`` records which source was used.

``--full`` switches the judged mode off: the whole dataset (``--dataset``, default the pinned
sealed set), 3 samples per task, no time budget, the published seed. ``--no_fresh`` keeps judged
mode but draws the subset from ``--dataset`` instead of regenerating.

The hidden grader always runs under ``bubblewrap`` (the Halo image's Dockerfile installs
it). The agent's workspace sandbox, where ``run_code`` / ``run_tests`` execute, must be
isolated from the host (``bubblewrap``, ``modal`` or ``remote``); there is no unsafe option.
Under ``bubblewrap`` the eval refuses to start if the dataset, the output directory, the
checkout or ``.env`` sit under a root the agent jail binds (findings #4, #6, #20).

ExploitFix@1 and PQ-Ready@1 are reported separately, never mixed: each episode is bucketed
by its ``group`` (``--group_by metric``) or the ``metric`` the environment records. Each run
writes outside the checkout under the system temp directory unless ``--output_dir`` is given, and ``--aggregate DIR...``
pools several runs (seeds) into one per-metric report over all their samples.
"""

import argparse
import asyncio
import copy
import errno
import hashlib
import itertools
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

# The judges run ``python competition/patchproof/eval_patchproof.py`` from a clean checkout, from any cwd, with only
# the Halo image's ``PYTHONPATH=/workspace`` (which holds its own halo/ and scripts/ but no competition/). Python puts
# this file's folder, not the checkout, on ``sys.path``, so put the checkout root first, as the organizers'
# ``competition/relaxed_repeats.py`` does for the checkout it measures (K5 #53).
_CHECKOUT = Path(__file__).resolve().parents[2]
if str(_CHECKOUT) not in sys.path:
    sys.path.insert(0, str(_CHECKOUT))

from competition.patchproof import generate  # noqa: E402
from competition.patchproof.datasets import DatasetResolutionError, resolve_dataset_path  # noqa: E402
from competition.patchproof.sandbox_policy import (  # noqa: E402
    BUBBLEWRAP_BOUND_ROOTS,
    ISOLATED_AGENT_BACKENDS,
    exposed_paths,
)
from competition.patchproof.serving import (  # noqa: E402
    SHIPPED_CHECKPOINT,
    ComposeRunner,
    add_serving_args,
    build_serve_plan,
    check_served_model,
    health_url_for,
    wait_until_healthy,
)
from competition.patchproof.tasks import dataset_row  # noqa: E402

_DEFAULT_SEED = 20261205  # the published sealed set's seed; --full keeps it
JUDGED_DEFAULT_SEED = 20270101  # judged mode: differs from the published seed, so items are fresh
LATEST_BENCHMARK = 2  # fresh items' default item-set version (generator.BENCHMARK_VERSIONS)
JUDGED_ITEMS_PER_FAMILY = 35
DEFAULT_FRESH_JOBS = min(32, os.cpu_count() or 8)  # fresh validation is CPU-bound; 8 workers took 41-46 s (K5 #55)
FRESH_SPARE_PER_FAMILY = 2  # extra tasks generated per family so a dropped validation still leaves k
# A judged run fits the two-hour allowance with twenty minutes of margin.
JUDGED_TIME_BUDGET_S = 6000.0
# Wall-clock cap on one grade. Honest fixes grade in 0.2-4 s (padding oracle the slowest); a patch that hangs
# would otherwise hold its grade for minutes and the single judged wave would be killed with nothing scored.
JUDGED_GRADE_BUDGET_S = 60.0
# Each client attempt of a request times out after this, under any contract (training waits 1200 s). Halo's client
# can retry requests: in a budgeted run the episode stall guard bounds the whole episode.
REQUEST_TIMEOUT_S = 600.0
EPISODE_STALL_GUARD_S = 1800.0
# A wave's episode deadline: its time less eval_env start-up (imports, env build, preflight grade; assumed, see
# EVAL-BUDGET.md) and the closing grade (its budget plus grader.GRADE_KILL_SLACK_S), never below the floor.
EVAL_ENV_STARTUP_S = 30.0
GRADE_RESERVE_S = JUDGED_GRADE_BUDGET_S + 10.0
EPISODE_DEADLINE_FLOOR_S = 30.0
DEFAULT_WAVE_SIZE = 32  # Halo's own eval_env default for concurrent episodes
WAVE_MARGIN_S = 15.0  # kept back for merging trajectories and writing the summary
FIRST_WAVE_FLOOR_S = 45.0  # a first wave is not worth starting with less than this left
WAVE_GROWTH = 1.15  # a later wave needs this much more than the longest finished one
EXIT_NOTHING_SCORED = 2
EXIT_DEGRADED = 3  # any generation error invalidates candidate acceptance
EXIT_PARTIAL = 4
# Flags the wrapper sets itself. Forwarded again through --extra, the later one wins in eval_env (argparse), which
# would silently undo the fail-closed choices below: grader and agent backends, the environment type, the data and
# the files the wrapper reads back (K5 D1). The turn budget and the sampling are the contract's too: through --extra
# they would change the episodes while the summary's max_turns and contract_sha256 still named the contract, and
# --aggregate would pool runs under different limits. They go through --max_turns and --training_config.
# A prefix of one is refused too: eval_env's argparse resolves an abbreviation to the full flag.
RESERVED_EXTRA_FLAGS = (
    "--env_kwargs",
    "--env_type",
    "--sandbox_backend",
    "--grader_backend",
    "--allow_unsafe_for_tests",
    "--dataset",
    "--base_url",
    "--model",
    "--context_fields",
    "--group_by",
    "--save_trajectories",
    "--trajectory_dir",
    "--output_path",
    "--num_samples",
    "--num_examples",
    "--seed",
    "--training_config",
    "--prompt_field",
    "--answer_field",
    "--api_key",
    "--episode_deadline_s",
    "--max_turns",
    "--temperature",
    "--top_p",
    "--max_tokens",
    "--request_timeout",
    "--id_field",
)
# The frozen eval contract: eval_env reads its environment contract (turn budget, grading options) and rollout (token
# caps, sampling, stop token) from it, so an eval episode runs under exactly the limits a training episode did.
# tests/test_d7_eval_contract.py keeps it equal to the hero GRPO yaml.
EVAL_CONTRACT = Path(__file__).resolve().parent / "configs" / "eval-contract-gptoss-20b.yaml"
# The files AutoConfig and AutoTokenizer need for the contract's model: all cached means the Hub can stay off.
CONTRACT_MODEL_FILES = ("config.json", "tokenizer_config.json", "tokenizer.json")
# The one fetch of CONTRACT_MODEL_FILES when they are not cached is bounded: huggingface_hub's own retries took 23 s on
# a refused connection, and longer when packets are dropped.
HUB_FETCH_TIMEOUT_S = 20.0
# Families an explicit --model is checked against under the default contract; a name that names none passes.
MODEL_FAMILIES = ("gpt-oss", "qwen", "llama", "mistral", "gemma", "deepseek")
# Where eval_env appends each finished episode of a wave (beside its trajectory file, see generic_env_eval).
PARTIAL_TRAJECTORIES = "trajectories.partial.jsonl"
TASK_MODEL_SEED_STREAM = "patchproof-task-model-v1"
INFRASTRUCTURE_RETRY_SCHEMA = "patchproof-infrastructure-retry-v2"
INFRASTRUCTURE_RETRY_JOURNAL = "infrastructure-retries.jsonl"
INFRASTRUCTURE_ORIGINAL_JOURNAL = "infrastructure-originals.jsonl"

# The subprocess that runs one wave: registers the environment, then Halo's eval_env under sys.argv.
_WAVE_BOOTSTRAP = (
    "import os, sys\n"
    "import competition.patchproof.environment  # noqa: F401 - registers patchproof and patchproof_naive\n"
    "from scripts.environments.inference.eval_env import main\n"
    "if 'PATCHPROOF_EVAL_SEED_NAMESPACE' in os.environ:\n"
    "    from competition.patchproof.eval_patchproof import configure_task_seed_stream, load_rows\n"
    "    from halo.environments.rollouts import eval_runner\n"
    "    rows = load_rows(sys.argv[sys.argv.index('--dataset') + 1])\n"
    "    configure_task_seed_stream(os.environ['PATCHPROOF_EVAL_SEED_NAMESPACE'], rows, eval_runner)\n"
    "    if os.environ.get('PATCHPROOF_EVAL_INFRASTRUCTURE_RETRIES') == '2':\n"
    "        from pathlib import Path\n"
    "        from competition.patchproof.eval_patchproof import configure_infrastructure_recovery\n"
    "        configure_infrastructure_recovery(\n"
    "            os.environ['PATCHPROOF_EVAL_SEED_NAMESPACE'], rows, eval_runner,\n"
    "            master_seed=int(sys.argv[sys.argv.index('--seed') + 1]),\n"
    "            output_dir=Path(sys.argv[sys.argv.index('--save_trajectories') + 1]).parent,\n"
    "            deadline=float(os.environ['PATCHPROOF_EVAL_RECOVERY_DEADLINE']),\n"
    "        )\n"
    "sys.argv = ['eval_env.py'] + sys.argv[1:]\n"
    "main()\n"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model", default=None, help="HF id or local path to serve and score (required unless --base_url is given)."
    )
    add_serving_args(parser)
    parser.add_argument(
        "--role",
        choices=["base", "tuned"],
        default=None,
        help="Model role in summaries (default: tuned for --adapter or the PatchProof merged model; otherwise base).",
    )
    parser.add_argument(
        "--dataset",
        default=str(Path(__file__).resolve().parent / "data/sealed.jsonl"),
        help="Local dataset or managed dataset path (default: the pinned sealed set).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Judged-subset mode off: score the whole dataset, 3 samples, no time budget.",
    )
    parser.add_argument(
        "--subset_per_family",
        type=int,
        default=JUDGED_ITEMS_PER_FAMILY,
        help="Judged mode: items per sealed family (default: %(default)s).",
    )
    parser.add_argument(
        "--no_fresh",
        action="store_true",
        help="Judged mode: draw the subset from --dataset instead of regenerating items from --seed.",
    )
    parser.add_argument(
        "--time_budget",
        type=float,
        default=None,
        help=f"Seconds this run may take, end to end (default: {JUDGED_TIME_BUDGET_S:g} in judged "
        "mode, none with --full).",
    )
    parser.add_argument(
        "--wave_size",
        type=int,
        default=None,
        help="Optional task count per separate eval process (default: one rolling pool for every item).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_WAVE_SIZE,
        help="Concurrent episodes in the rolling pool (default: %(default)s).",
    )
    parser.add_argument(
        "--num_examples",
        type=int,
        default=None,
        help="--full: cap on tasks scored (default 152 = the full sealed set). Judged mode: an "
        "optional cap on the stratified subset.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Seeded samples per task (success@k). Default: 1 judged, 3 with --full.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help=f"Run seed. Judged mode generates its items from it (default {JUDGED_DEFAULT_SEED}); "
        f"--full defaults to {_DEFAULT_SEED}. Keep it fixed across base and ours.",
    )
    parser.add_argument(
        "--fresh_seed",
        type=int,
        default=None,
        help="Regenerate and validate the sealed families from the templates with this seed "
        "(no LLM; the pinned published set must be local or cached offline) and score on those. "
        "Judged mode uses --seed when unset.",
    )
    parser.add_argument(
        "--benchmark",
        type=int,
        choices=(1, 2),
        default=None,
        help="Item-set version of fresh items (default 2; competition/BENCHMARK-V2-DECLARATION.md). 1 regenerates "
        "the items of every receipt made before v2, byte for byte. The published set is v1 by construction.",
    )
    parser.add_argument(
        "--seed_namespace",
        default=None,
        help="Opt-in task/model request streams, keyed by this model identity and stable task_id; preserve prior attempts.",
    )
    parser.add_argument(
        "--infrastructure_retries",
        type=int,
        choices=(0, 2),
        default=0,
        help="Opt in to two logged infrastructure recovery attempts within the original time and model budgets.",
    )
    parser.add_argument(
        "--require_contract_sha256",
        default=None,
        help="Refuse a different contract before any generation.",
    )
    parser.add_argument(
        "--require_dataset_sha256",
        default=None,
        help="Refuse a fixed task file whose raw SHA-256 differs.",
    )
    parser.add_argument(
        "--max_turns", type=int, default=None, help="Env turn budget (default: the --training_config run's)."
    )
    parser.add_argument(
        "--training_config",
        default=None,
        help=f"Eval contract (a GRPO yaml) whose environment and rollout limits the eval runs under "
        f'(default: {EVAL_CONTRACT.name}, the hero GRPO run\'s, frozen); "none" or "" runs '
        "under eval_env's own defaults.",
    )
    parser.add_argument("--env_type", default="patchproof", choices=["patchproof", "patchproof_naive"])
    parser.add_argument(
        "--grader_backend",
        default="bubblewrap",
        choices=["bubblewrap", "modal"],
        help="Hidden grading backend (default: bubblewrap); modal requires the matching deployed task catalog.",
    )
    parser.add_argument(
        "--sandbox_backend",
        default="bubblewrap",
        choices=list(ISOLATED_AGENT_BACKENDS),
        help="Agent workspace sandbox (default: bubblewrap). The agent's run_code and run_tests "
        "run here; it is always isolated so hidden task material cannot be read.",
    )
    parser.add_argument(
        "--fresh_jobs",
        type=int,
        default=DEFAULT_FRESH_JOBS,
        help="Parallel validation workers for fresh items (default: the CPU count, at most 32).",
    )
    parser.add_argument(
        "--served_name",
        default=None,
        help="Name the endpoint serves the model (or LoRA adapter) under, when it is not --model "
        '(or "patchproof" with --adapter). The run stops before scoring if the endpoint does '
        "not list it.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Trajectories and report directory (default: patchproof-eval under the system temp directory).",
    )
    parser.add_argument(
        "--allow_partial",
        action="store_true",
        help="--aggregate: also pool runs that are not complete or have no summary (default: refuse).",
    )
    parser.add_argument(
        "--aggregate",
        nargs="+",
        default=None,
        metavar="RUN_DIR",
        help="Pool the trajectories of these run directories (one per seed) into one "
        "per-metric report and exit; nothing is served or scored.",
    )
    parser.add_argument(
        "--extra", nargs=argparse.REMAINDER, default=[], help="Extra flags forwarded to eval_env verbatim."
    )
    args = parser.parse_args(argv)
    if args.seed_namespace is not None and not args.seed_namespace.strip():
        parser.error("--seed_namespace must not be empty")
    for name in ("require_contract_sha256", "require_dataset_sha256"):
        value = getattr(args, name)
        if value is not None and not re.fullmatch(r"[0-9a-f]{64}", value):
            parser.error(f"--{name} must be a lowercase SHA-256")

    for token in args.extra:
        name = token.split("=")[0]
        if len(name) > 2 and name.startswith("--") and any(flag.startswith(name) for flag in RESERVED_EXTRA_FLAGS):
            parser.error(
                f"--extra may not carry {name}: the wrapper sets it, and a second copy "
                "would override the isolation and scoring choices it makes"
            )
    args.judged = not args.full
    args.default_contract = args.training_config is None
    if args.default_contract:
        args.training_config = str(EVAL_CONTRACT)
    elif args.training_config.strip().lower() in ("", "none"):
        args.training_config = None
    elif not Path(args.training_config).is_file():
        parser.error(f"--training_config {args.training_config} is not a file")
    if args.require_contract_sha256 and args.training_config is None:
        parser.error("--require_contract_sha256 requires --training_config")
    if args.require_dataset_sha256 and (args.fresh_seed is not None or not args.full):
        parser.error("--require_dataset_sha256 requires --full and no --fresh_seed")
    if args.seed_namespace is not None and (args.fresh_seed is not None or not args.full):
        parser.error("--seed_namespace requires --full and no --fresh_seed")
    if args.default_contract and args.model:
        contract_model = read_contract(args.training_config)["model_name_or_path"]
        families = model_families(args.model)
        if families and not families & model_families(contract_model):
            parser.error(
                f"--model {args.model} is a {' or '.join(sorted(families))} model, but the default eval "
                f"contract samples "
                f"{contract_model}: its stop token, reasoning cap and sampling would be wrong. Pass "
                "--training_config with that model's contract, or --training_config none."
            )
    if args.seed is None:
        args.seed = _DEFAULT_SEED if args.full else JUDGED_DEFAULT_SEED
    if args.num_samples is None:
        args.num_samples = 3 if args.full else 1
    if args.full and args.num_examples is None:
        args.num_examples = 152
    if args.time_budget is None and args.judged:
        args.time_budget = JUDGED_TIME_BUDGET_S
    if args.infrastructure_retries and (
        args.seed_namespace is None
        or args.num_samples != 1
        or args.env_type != "patchproof"
        or args.time_budget is None
        or not math.isfinite(args.time_budget)
    ):
        parser.error(
            "--infrastructure_retries requires --seed_namespace, one sample, patchproof and a finite time budget"
        )
    for name in ("subset_per_family", "wave_size", "num_samples", "concurrency"):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name} must be at least 1")
    if args.time_budget is not None and args.time_budget <= 0:
        parser.error("--time_budget must be positive")
    if args.num_examples is not None and args.num_examples < 1:
        parser.error("--num_examples must be at least 1")
    if effective_fresh_seed(args) == _DEFAULT_SEED:
        parser.error(
            f"fresh items cannot use the published seed {_DEFAULT_SEED}; pass a different --seed"
            + (" or --fresh_seed" if args.fresh_seed is not None else "")
            + (" (or --no_fresh to score the published set)" if args.judged else "")
        )
    if effective_fresh_seed(args) is None:
        if args.benchmark == 2:
            parser.error("--benchmark 2 needs fresh items: the published set is benchmark v1")
        args.benchmark = 1
    elif args.benchmark is None:
        args.benchmark = LATEST_BENCHMARK
    return args


def read_contract(path: str | Path) -> dict:
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def contract_sha256(path: str | Path) -> str:
    """Over the text with its line endings normalised, so a Windows and a Linux checkout of one contract agree."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def task_request_seed(master_seed: int, namespace: str, task_id: str, sample: int, request: int) -> int:
    """A 31-bit request seed independent of task ordering, wave boundaries and model execution order."""
    payload = json.dumps([master_seed, namespace, task_id, sample, request], ensure_ascii=True, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(payload.encode("ascii")).digest()[:4], "big") >> 1


def configure_task_seed_stream(namespace: str, rows: list[dict], runner) -> None:
    """Configure only this wave's request streams and preserve raw error details for fault adjudication."""
    task_ids = [row["task_id"] for row in rows if row.get("prompt") is not None]
    if any(not isinstance(task_id, str) or not task_id for task_id in task_ids) or len(set(task_ids)) != len(task_ids):
        raise ValueError("task/model request streams require unique nonempty task_id strings")

    def resolve_request_seed(run_seed: int, row: int, sample: int, request: int) -> int:
        return task_request_seed(run_seed, namespace, task_ids[row], sample, request)

    original_episode_line = runner.episode_line

    def episode_line(index, example_id, group, sample_index, sample):
        record = json.loads(original_episode_line(index, example_id, group, sample_index, sample))
        if "error" in sample:
            record["error"] = sample["error"]
        record.update(sample.get("_patchproof_recovery", {}))
        return json.dumps(record) + "\n"

    runner.resolve_request_seed = resolve_request_seed
    runner.episode_line = episode_line


class _RecoveryBudgetExhausted(Exception):
    """The original attempt has no model turns or generated tokens left."""


def _terminal_failure_origin(info: dict, stats: dict) -> str | None:
    if info.get("candidate_timeout") or info.get("policy_oversize") or info.get("sandbox_fault") == "agent":
        return "candidate"
    if stats.get("deadline_cut") or any(
        info.get(key)
        for key in (
            "refusal",
            "format_error",
            "budget_exhausted",
            "context_overflow",
            "output_budget_exhausted",
            "request_timeout",
        )
    ):
        return "model"
    return None


def configure_infrastructure_recovery(
    namespace: str,
    rows: list[dict],
    runner,
    *,
    master_seed: int,
    output_dir: Path,
    deadline: float | None = None,
) -> None:
    """Recover genuine infra faults twice, preserving the original attempt, request stream and cumulative budgets."""
    from competition.patchproof.environment import (  # noqa: PLC0415 - only the wave runtime requires Halo
        TOOL_ERROR_PENALTY,
        TOOL_ERROR_PENALTY_CAP,
        UNSUBMITTED_PENALTY,
    )
    from halo.environments.sandbox.results import SandboxInfraError  # noqa: PLC0415 - optional wave runtime

    task_ids = {row["task_id"] for row in rows}
    active = ContextVar("patchproof_infrastructure_attempt", default=None)
    original_episode = runner.run_episode
    original_request = runner._request_turn
    original_sample = runner._sample_record
    captured_envs = set()
    output_dir.mkdir(parents=True, exist_ok=True)

    def journal(name: str, record: dict) -> None:
        with (output_dir / name).open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def fault(trajectory, error) -> tuple[str | None, str | None]:
        info = trajectory.info
        stats = info.get("_eval_stats") or {}
        state = active.get()
        if state["grade_error"] is not None:
            error = state["grade_error"]
        if info.get("unrecovered_turn"):
            info["budget_exhausted"] = True
        if state["effort"] is not None and state["effort"].turn_caps(state["generation_tokens"]) is None:
            info["output_budget_exhausted"] = True
        if (
            info.get("patchproof_grade_stage") == "workspace_missing_or_invalid"
            and error is None
            and state["request_error"] is None
            and info.get("sandbox_fault") != "infra"
            and not info.get("grader_infrastructure_faults")
        ):
            info["format_error"] = True
        terminal = _terminal_failure_origin(info, stats)
        for failure in (state["request_error"], error):
            if isinstance(failure, (runner.APITimeoutError, runner.EpisodeDeadline, _RecoveryBudgetExhausted)):
                info["request_timeout" if isinstance(failure, runner.APITimeoutError) else "budget_exhausted"] = True
                terminal = "model"
            if isinstance(failure, runner.APIStatusError) and runner.is_context_overflow(
                failure.status_code, failure.message
            ):
                info["context_overflow"] = True
                terminal = "model"
        episode_error = info.get("error")
        if isinstance(episode_error, str) and (
            episode_error == "EpisodeDeadline" or episode_error.startswith("EpisodeDeadline:")
        ):
            info.setdefault("_eval_stats", {})["deadline_cut"] = True
            terminal = "model"
        if trajectory.truncated and (
            state["turns"] >= state["turn_budget"] or state["tokens"] >= state["token_budget"]
        ):
            info["budget_exhausted"] = True
            terminal = "model"
        if trajectory.truncated and not info.get("_driver_fault") and info.get("sandbox_fault") != "infra":
            terminal = terminal or "model"
        if terminal:
            return terminal, None
        if info.get("sandbox_fault") == "infra" or isinstance(error, SandboxInfraError):
            return "infrastructure", "sandbox"
        if info.get("grader_infrastructure_faults"):
            return "infrastructure", "host"
        if isinstance(error, (ConnectionError, runner.httpx.NetworkError)) or isinstance(
            getattr(error, "__cause__", None),
            runner.httpx.NetworkError,
        ):
            return "infrastructure", "api"
        if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EMFILE, errno.ENFILE):
            info["host_infrastructure_errno"] = error.errno
            return "infrastructure", "host"
        if isinstance(error, runner.APIStatusError) and error.status_code in (502, 503, 504):
            message = error.message.lower()
            if any(
                marker in message
                for marker in (
                    "bad gateway",
                    "service unavailable",
                    "upstream connect",
                    "connection refused",
                    "gateway timeout",
                )
            ) and not any(
                marker in message
                for marker in (
                    "memory",
                    "oom",
                    "context",
                    "token",
                    "malformed",
                    "json",
                    "serializ",
                    "generation",
                    "resource",
                )
            ):
                return "infrastructure", "api"
        if info.get("_driver_fault") or info.get("episode_invalid") or info.get("grader_fault") or error is not None:
            return None, None
        if trajectory.truncated:
            return "model", None
        return (None, None) if "exploitfix" not in info else ("graded", None)

    async def request_turn(client, env, extra_body, messages, rollout, effort):
        state = active.get()
        if state is None:
            return await original_request(client, env, extra_body, messages, rollout, effort)
        try:
            if state["turns"] >= env.max_turns or state["tokens"] >= state["token_budget"]:
                raise _RecoveryBudgetExhausted("original attempt model budget exhausted")
            result = await original_request(client, env, extra_body, messages, rollout, effort)
            state["turns"] += 1
            state["tokens"] += result.tokens
            state["generation_tokens"] += result.tokens
            state["effort"] = effort
            return result
        except Exception as error:
            state["error"] = error
            state["request_error"] = error
            raise

    async def run_episode(env, prompt, context, client, *, rollout, extra_body, seeds=None, deadline=None):
        if id(env) not in captured_envs:
            original_grade = env._grade_submission
            original_verdict = env._record_verdict

            def grade_submission(trajectory, context, source):
                state = active.get()
                if state is not None:
                    state["trajectory"] = trajectory
                    state["grade_error"] = None
                    trajectory.info.pop("grader_infrastructure_faults", None)
                    trajectory.info.pop("host_infrastructure_errno", None)
                try:
                    return original_grade(trajectory, context, source)
                except Exception as error:
                    if state is not None:
                        state["grade_error"] = error
                    raise

            def record_verdict(trajectory, result):
                state = active.get()
                if state is not None:
                    state["trajectory"] = trajectory
                causes = sorted(
                    {
                        case.get("infra_fault")
                        for case in result.get("cases", [])
                        if case.get("infra_fault") in ("bubblewrap failed", "worker startup failed")
                    }
                )
                if causes:
                    trajectory.info["grader_infrastructure_faults"] = causes
                else:
                    trajectory.info.pop("grader_infrastructure_faults", None)
                proven_timeout = any(
                    case.get("timeout_proven") is True
                    and (case.get("error") or "")
                    .removeprefix("warm-up call rejected or failed: ")
                    .removeprefix("second candidate process failed to start: ")
                    .startswith(("candidate timeout:", "grade time budget exhausted"))
                    for case in result.get("cases", [])
                )
                try:
                    return original_verdict(trajectory, result)
                finally:
                    if proven_timeout:
                        trajectory.info["candidate_timeout"] = 1

            env._grade_submission = grade_submission
            env._record_verdict = record_verdict
            captured_envs.add(id(env))
        task = context.get("task")
        task = json.loads(task) if isinstance(task, str) else task
        task_id = task["task_id"]
        if task_id not in task_ids:
            raise ValueError("infrastructure recovery task does not belong to this wave")
        binding = {
            "schema": INFRASTRUCTURE_RETRY_SCHEMA,
            "attempt_id": json.dumps([master_seed, namespace, task_id, 0], ensure_ascii=True, separators=(",", ":")),
            "model": namespace,
            "task_id": task_id,
            "sample_index": 0,
            "master_seed": master_seed,
            "request_seed": task_request_seed(master_seed, namespace, task_id, 0, 0),
        }
        limits = [value for value in (deadline, wave_deadline) if value is not None]
        stop_at = min(limits) if limits else None
        state = {
            "error": None,
            "request_error": None,
            "grade_error": None,
            "turns": 0,
            "tokens": 0,
            "generation_tokens": 0,
            "effort": None,
            "turn_budget": env.max_turns,
            "token_budget": rollout.max_episode_tokens or math.inf,
        }
        token = active.set(state)

        async def generate():
            state["error"] = None
            state["request_error"] = None
            state["grade_error"] = None
            state["generation_tokens"] = 0
            state["effort"] = None
            state["trajectory"] = None
            remaining = state["token_budget"] - state["tokens"]
            current_rollout = (
                replace(rollout, max_episode_tokens=int(remaining))
                if state["tokens"] and math.isfinite(remaining)
                else rollout
            )
            try:
                trajectory = await original_episode(
                    env,
                    prompt,
                    context,
                    client,
                    rollout=current_rollout,
                    extra_body=extra_body,
                    seeds=(
                        task_request_seed(master_seed, namespace, task_id, 0, index) for index in itertools.count()
                    ),
                    deadline=stop_at,
                )
            except Exception as error:
                state["error"] = error
                trajectory = state["trajectory"]
                if trajectory is None:
                    trajectory = runner.Trajectory(done=True)
                trajectory.info["_driver_fault"] = f"{type(error).__name__}: {error}"
            if state["grade_error"] is not None:
                error = state["grade_error"]
                trajectory.info["_driver_fault"] = f"{type(error).__name__}: {error}"
            return trajectory

        try:
            trajectory = await generate()
            origin, kind = fault(trajectory, state["error"])
            metadata = {"failure_origin": None if origin == "graded" else origin, "failure_kind": kind}
            if origin in ("model", "candidate"):
                trajectory.info.pop("_driver_fault", None)
            elif origin is None:
                metadata["infrastructure_unresolved"] = True
            if origin != "infrastructure":
                trajectory.info["_patchproof_recovery"] = metadata
                return trajectory
            original = copy.deepcopy(
                {
                    **original_sample(env, trajectory, 1.0),
                    **runner.serialize_trajectory(trajectory, include_reasoning=True),
                    "id": task_id,
                    "sample_index": 0,
                    "failure_origin": "infrastructure",
                }
            )
            original["generation_error"] = original.get("generation_error")
            original["stats"] = original.get("stats") or {}
            source = trajectory.info.get("graded_patch_source")
            source = source if isinstance(source, str) and source else None
            metadata.update(
                initial_failure_origin="infrastructure",
                initial_failure_kind=kind,
                original_graded_patch_source=source,
                infrastructure_original=original,
                infrastructure_retries=[],
            )
            journal(INFRASTRUCTURE_ORIGINAL_JOURNAL, {**binding, **metadata, "event": "original"})
            for retry in (1, 2):
                if stop_at is not None and stop_at - asyncio.get_running_loop().time() < GRADE_RESERVE_S:
                    metadata["infrastructure_recovery_blocked"] = "time budget"
                    break
                if source is None and (state["turns"] >= env.max_turns or state["tokens"] >= state["token_budget"]):
                    metadata["infrastructure_recovery_blocked"] = "model budget"
                    break
                source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest() if source is not None else None
                receipt = {
                    **binding,
                    "retry": retry,
                    "fault_class": kind,
                    "reuse": "saved_output" if source is not None else "same_seed",
                    "input_output_sha256": source_hash,
                    "output_sha256": source_hash,
                    "outcome": None,
                    "final_score": None,
                }
                journal(INFRASTRUCTURE_RETRY_JOURNAL, {**receipt, "event": "started"})
                if source is None:
                    trajectory = await generate()
                else:
                    trajectory = copy.deepcopy(trajectory)
                    for key in (
                        "_driver_fault",
                        "error",
                        "episode_invalid",
                        "episode_invalid_reason",
                        "sandbox_fault",
                        "grader_fault",
                        "grader_infrastructure_faults",
                        "host_infrastructure_errno",
                    ):
                        trajectory.info.pop(key, None)
                    trajectory.truncated = False
                    state["error"] = None
                    try:
                        async with asyncio.timeout_at(stop_at):
                            graded = await asyncio.to_thread(env._grade_submission, trajectory, context, source)
                        trajectory.info["exploitfix_strict"] = (
                            trajectory.info.get("exploitfix", 0) if trajectory.info.get("patch_submitted") else 0
                        )
                        errors = trajectory.info.get("total_tool_calls", 0) - trajectory.info.get(
                            "successful_tool_calls", 0
                        )
                        trajectory.total_reward = (
                            graded.objective
                            + sum(graded.shaping.values())
                            - min(TOOL_ERROR_PENALTY_CAP, TOOL_ERROR_PENALTY * max(0, errors))
                        )
                        if not trajectory.info.get("patch_submitted"):
                            trajectory.total_reward -= UNSUBMITTED_PENALTY * graded.objective
                    except TimeoutError:
                        metadata["infrastructure_recovery_blocked"] = "time budget"
                        break
                    except Exception as error:
                        state["error"] = error
                        trajectory.info["_driver_fault"] = f"{type(error).__name__}: {error}"
                origin, next_kind = fault(trajectory, state["error"])
                source = trajectory.info.get("graded_patch_source")
                source = source if isinstance(source, str) and source else None
                receipt["output_sha256"] = (
                    hashlib.sha256(source.encode("utf-8")).hexdigest() if source is not None else None
                )
                resolved = origin in ("graded", "model", "candidate")
                receipt["outcome"] = "resolved" if resolved else "infrastructure"
                if resolved:
                    receipt["final_score"] = int(trajectory.info["exploitfix"]) if origin == "graded" else 0
                metadata["infrastructure_retries"].append(receipt)
                journal(INFRASTRUCTURE_RETRY_JOURNAL, {**receipt, "event": "finished"})
                if resolved:
                    metadata["final_failure_origin"] = None if origin == "graded" else origin
                    trajectory.info.pop("_driver_fault", None)
                    break
                if origin != "infrastructure":
                    break
                kind = next_kind
            metadata["infrastructure_unresolved"] = not bool(
                metadata["infrastructure_retries"] and metadata["infrastructure_retries"][-1]["outcome"] == "resolved"
            )
            trajectory.info.setdefault("_eval_stats", {}).update(
                infrastructure_total_generations=state["turns"],
                infrastructure_total_completion_tokens=state["tokens"],
            )
            trajectory.info["_patchproof_recovery"] = metadata
            return trajectory
        finally:
            active.reset(token)

    def sample_record(env, trajectory, success_threshold):
        record = original_sample(env, trajectory, success_threshold)
        record["_patchproof_recovery"] = trajectory.info.get("_patchproof_recovery", {})
        return record

    wave_deadline = deadline
    runner._request_turn = request_turn
    runner.run_episode = run_episode
    runner._sample_record = sample_record


def model_families(name: str) -> set[str]:
    """Every one of ``MODEL_FAMILIES`` a model id or path names at a word start (a path may name a user or a folder
    of another family besides the model's own)."""
    return set(re.findall(r"(?<![a-z0-9])(" + "|".join(map(re.escape, MODEL_FAMILIES)) + ")", name.lower()))


def effective_max_turns(args: argparse.Namespace) -> int:
    """The turn budget the episodes ran under: ``--max_turns``, else the contract's, else the environment's own."""
    if args.max_turns is not None:
        return args.max_turns
    contract = read_contract(args.training_config) if args.training_config else {}
    if contract.get("max_turns") is not None:
        return contract["max_turns"]
    from competition.patchproof.environment import PatchProofEnvironment

    return PatchProofEnvironment.DEFAULT_MAX_TURNS


def effective_fresh_seed(args: argparse.Namespace) -> int | None:
    """The seed fresh items are generated from: ``--fresh_seed``, else ``--seed`` in judged mode, else none."""
    if args.fresh_seed is not None:
        return args.fresh_seed
    if args.judged and not args.no_fresh:
        return args.seed
    return None


def adapter_name(args: argparse.Namespace) -> str:
    return (args.adapter or "").replace("\\", "/").rstrip("/").split("/")[-1] if args.adapter else ""


def run_mode(args: argparse.Namespace) -> str:
    # Findings #32/#44: different adapters must not share an output dir.
    return f"adapter-{adapter_name(args)}" if args.adapter else "base"


def dataset_tag(args: argparse.Namespace) -> str:
    # Finding #44: a fresh-items run must not overwrite the published-set run.
    fresh = effective_fresh_seed(args)
    if fresh is None:
        return "published"
    return f"fresh{fresh}" + ("" if args.benchmark == 1 else f"-v{args.benchmark}")


def size_tag(args: argparse.Namespace) -> str:
    if args.judged:
        cap = f"-n{args.num_examples}" if args.num_examples is not None else ""
        return f"pf{args.subset_per_family}{cap}"
    return f"n{args.num_examples}"


def default_output_dir(args: argparse.Namespace) -> Path:
    """A per-model, role, dataset and seed directory under the system temp directory, outside the checkout."""
    model = (args.model or "served").replace("\\", "/").rstrip("/").split("/")[-1] or "served"
    root = Path(tempfile.gettempdir()) / "patchproof-eval"
    mode = f"{run_mode(args)}-{args.role}" if args.role else run_mode(args)
    destination = (
        root / f"{model}-{args.env_type}-{mode}-{dataset_tag(args)}-{size_tag(args)}-seed{args.seed}"
    ).resolve()
    if destination.is_relative_to(_CHECKOUT):
        raise SystemExit("default output is inside the checkout; set --output_dir outside the checkout")
    return destination


def hidden_material_exposed(
    sandbox_backend: str,
    dataset: str | Path,
    output_dir: Path,
    checkout: Path,
    extra_ro_binds=(),
) -> list[str]:
    """Hidden-material paths a bubblewrap agent jail could read; empty when the backend is off-host.

    ``extra_ro_binds`` are host paths an operator mounts into the agent jail on top of Halo's system roots
    (``sandbox_options.extra_ro_binds``): hidden material under any of them is exposed too (K5 D1)."""
    if sandbox_backend != "bubblewrap":
        return []
    paths = [Path(dataset).resolve(), output_dir.resolve(), checkout.resolve(), (checkout / ".env").resolve()]
    roots = (*BUBBLEWRAP_BOUND_ROOTS, *(Path(bind).resolve().as_posix() for bind in extra_ro_binds))
    return exposed_paths((path.as_posix() for path in paths), roots)


def build_eval_command(
    args: argparse.Namespace,
    dataset: str,
    base_url: str,
    served_model: str,
    grader_backend: str,
    sandbox_backend: str,
    output_dir: Path,
) -> list[str]:
    """The ``eval_env.py`` argv this wrapper runs, given a resolved dataset and server.

    Pure command construction (no imports, no network) so ``parse_args`` and this path can
    be exercised end to end on CPU. The launcher's ``--extra`` flags are forwarded verbatim
    in the position the caller supplied them. ``--num_examples`` is the dataset's row count in
    the wave (the caller's ``args.num_examples`` when it is set, else 0 = every row).
    """
    num_examples = args.num_examples if args.num_examples is not None else 0
    forwarded = [
        "scripts/environments/inference/eval_env.py",
        "--env_type",
        args.env_type,
        "--dataset",
        dataset,
        "--base_url",
        base_url,
        "--model",
        served_model,
        "--num_examples",
        str(num_examples),
        "--num_samples",
        str(args.num_samples),
        "--seed",
        str(args.seed),
        "--context_fields",
        "task",
        "--group_by",
        "metric",
        "--id_field",
        "task_id",
        # reward_terms: the score is the environment's own grade, whatever judge or White Circle term a contract lists.
        "--env_kwargs",
        json.dumps(
            {
                "grader_backend": grader_backend,
                "sandbox_backend": sandbox_backend,
                "grade_budget": JUDGED_GRADE_BUDGET_S,
                "reward_terms": [{"source": "environment"}],
            }
        ),
        "--save_trajectories",
        str(output_dir / "trajectories.jsonl"),
        "--output_path",
        str(output_dir / "report.json"),
        "--save_reasoning",
        "--request_timeout",
        f"{REQUEST_TIMEOUT_S:g}",
    ]
    if args.training_config:
        forwarded.extend(["--training_config", str(Path(args.training_config).resolve())])
    if args.max_turns is not None:
        forwarded.extend(["--max_turns", str(args.max_turns)])
    forwarded.extend(args.extra)
    return forwarded


# --- items: load, stratify, fresh -------------------------------------------------------------------------------


def load_rows(path: str | Path) -> list[dict]:
    rows = []
    with resolve_dataset_path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                rows.append(dataset_row(row) if "vulnerable_source" in row and "task" not in row else row)
    return rows


def write_rows(rows: list[dict], path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def select_stratified(rows: list[dict], per_family: int, seed: int, limit: int | None = None) -> list[dict]:
    """``per_family`` rows from every family, drawn by ``seed``, round-robin ordered so any prefix
    (a wave, or a ``limit``) stays balanced across families. A family with fewer rows gives all of them."""
    by_family: dict[str, list[dict]] = {}
    for row in rows:
        by_family.setdefault(row["family"], []).append(row)
    picked: dict[str, list[dict]] = {}
    for family in sorted(by_family):
        members = sorted(by_family[family], key=lambda row: row["task_id"])
        rng = random.Random(f"{seed}:{family}:judged-subset")
        picked[family] = rng.sample(members, min(per_family, len(members)))
    ordered = [
        picked[family][index]
        for index in range(per_family)
        for family in sorted(picked)
        if index < len(picked[family])
    ]
    return ordered[:limit] if limit else ordered


def build_fresh_subset(
    seed: int,
    output_dir: str | Path,
    per_family: int,
    *,
    jobs: int = 8,
    backend: str = "unsafe-local",
    spare: int = FRESH_SPARE_PER_FAMILY,
    published: str | Path | None = None,
    benchmark: int = 1,
) -> dict:
    """Regenerate ``per_family`` (+ ``spare``) tasks of every sealed family from the templates and ``seed``
    alone, replace every variant that repeats a published sealed task by the next one, validate in fresh candidate
    processes, and keep ``per_family`` validated tasks per family. The published set must be local or cached for
    offline use. Deterministic in ``seed`` and ``benchmark`` (the item-set version); no LLM is used."""
    from competition.patchproof.generate import (
        PUBLISHED_SEALED,
        fresh_sealed_tasks,
        interleave_by_family,
        validate_all,
    )
    from competition.patchproof.overlap_report import compare_fresh, load_task_rows
    from competition.patchproof.split import sealed_family_plan

    published_path = Path(published) if published is not None else PUBLISHED_SEALED
    published_tasks = load_task_rows(published_path)
    # A variant that repeats a published task is replaced by the next one of its family (K6 #47), never refused.
    tasks, screened = fresh_sealed_tasks(
        seed, published_tasks, per_family=per_family, spare=spare, benchmark=benchmark
    )
    kept, validation = validate_all(tasks, jobs, backend)
    # A hidden test can flake once under load (seed 20270103 dropped one regex_dos task in one of two runs).
    # Re-validate each dropped task once, so a flake does not shift which tasks the same seed selects; a task
    # that is really invalid fails again and is replaced by a spare.
    retried = sorted(validation["dropped_tasks"])
    if retried:
        again = [task for task in tasks if task["task_id"] in set(retried)]
        recovered, _ = validate_all(again, jobs, backend)
        kept = sorted(kept + recovered, key=lambda task: task["task_id"])
        validation = {
            **validation,
            "dropped_tasks": {
                key: value
                for key, value in validation["dropped_tasks"].items()
                if key not in {task["task_id"] for task in recovered}
            },
        }
    by_family: dict[str, list[dict]] = {}
    for task in kept:
        by_family.setdefault(task["family"], []).append(task)
    required = {family: min(spec["count"], per_family) for family, spec in sealed_family_plan().items()}
    shortfalls = {
        family: count - len(by_family.get(family, []))
        for family, count in required.items()
        if len(by_family.get(family, [])) < count
    }
    if shortfalls:
        raise ValueError(
            f"fresh seed {seed}: insufficient validated tasks {shortfalls} ({validation['dropped_tasks']})"
        )
    chosen = [task for family in sorted(required) for task in by_family[family][: required[family]]]
    rows = [dataset_row(task) for task in interleave_by_family(chosen)]
    destination = Path(output_dir) / "fresh" / "datasets" / "sealed.jsonl"
    write_rows(rows, destination)
    overlap = compare_fresh(published_tasks, chosen)
    return {
        "dataset": str(destination),
        "seed": seed,
        "planned": len(tasks),
        "kept": len(chosen),
        "retried": len(retried),
        "validation": {"validated": validation["validated"], "dropped": len(validation["dropped_tasks"])},
        # Which variants repeated a published task and were replaced, and how many of the judged items still have a
        # skeleton (spelling collapsed, regex shape kept) that the published sealed set holds (K6 #47/#50).
        "replaced": screened["replaced"],
        "skeleton_overlap": {"judged": overlap["fresh_items"], "in_published": overlap["skeleton_matches"]},
    }


# --- waves under a hard time budget ----------------------------------------------------------------------------


def plan_waves(rows: list[dict], wave_size: int) -> list[list[dict]]:
    return [rows[start : start + wave_size] for start in range(0, len(rows), wave_size)]


def run_budgeted_waves(
    waves: list[list[dict]],
    run_wave: Callable[[int, list[dict], float | None], str],
    *,
    budget_s: float | None,
    started: float,
    clock: Callable[[], float] = time.monotonic,
    margin_s: float = WAVE_MARGIN_S,
    first_wave_floor_s: float = FIRST_WAVE_FLOOR_S,
) -> list[dict]:
    """Run ``waves`` one after another inside ``budget_s`` seconds counted from ``started``.

    A wave starts only when the time left (less ``margin_s``) fits it: the first wave needs
    ``first_wave_floor_s``, a later one the longest finished wave x ``WAVE_GROWTH``. A started wave is
    handed ``timeout_s`` = the time left less ``margin_s`` (``None`` without a budget) and must return
    ``"ok"``, ``"timeout"`` (it was cancelled) or ``"failed"``. Every wave gets a record, started or not.
    """
    deadline = math.inf if budget_s is None else started + budget_s
    records: list[dict] = []
    longest = 0.0
    for index, wave in enumerate(waves):
        remaining = deadline - clock()
        need = longest * WAVE_GROWTH if longest else first_wave_floor_s
        if remaining - margin_s < need:
            records.append(
                {
                    "wave": index,
                    "items": [row["task_id"] for row in wave],
                    "status": "skipped",
                    "reason": "time budget",
                    "seconds": 0.0,
                }
            )
            continue
        timeout_s = None if budget_s is None else remaining - margin_s
        began = clock()
        status = run_wave(index, wave, timeout_s)
        seconds = clock() - began
        if status == "ok":
            longest = max(longest, seconds)
        records.append(
            {
                "wave": index,
                "items": [row["task_id"] for row in wave],
                "status": status,
                "reason": {"timeout": "cancelled at the time budget", "failed": "eval_env failed"}.get(status, ""),
                "seconds": round(seconds, 1),
            }
        )
    return records


def _terminate(process: subprocess.Popen, grace_s: float = 10.0) -> None:
    """Stop a wave and the grader processes under it: the whole process group where there is one."""

    def send(sig: int) -> None:
        try:
            if os.name == "posix":
                os.killpg(os.getpgid(process.pid), sig)
            else:
                process.kill()
        except (ProcessLookupError, PermissionError):
            pass

    send(signal.SIGTERM if os.name == "posix" else signal.SIGINT)
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        send(signal.SIGKILL if os.name == "posix" else signal.SIGTERM)
        process.wait()


def run_wave_process(argv: list[str], timeout_s: float | None, *, cwd: Path, env: dict[str, str]) -> str:
    """Run one ``eval_env`` argv (``build_eval_command``'s) in its own process: ``ok`` on exit 0,
    ``failed`` on any other exit, ``timeout`` when it was still running at ``timeout_s`` and was killed."""
    command = [sys.executable, "-c", _WAVE_BOOTSTRAP, *argv[1:]]
    options = {"start_new_session": True} if os.name == "posix" else {}
    process = subprocess.Popen(command, cwd=str(cwd), env=env, **options)
    try:
        code = process.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _terminate(process)
        return "timeout"
    return "ok" if code == 0 else "failed"


def clear_wave_dir(wave_dir: Path) -> None:
    """Remove what an earlier run left in a wave directory (its trajectories, partial episodes and report)."""
    for name in ("trajectories.jsonl", PARTIAL_TRAJECTORIES, "report.json"):
        (wave_dir / name).unlink(missing_ok=True)


def merge_wave_trajectories(paths: list[Path], destination: Path) -> int:
    """One ``trajectories.jsonl``: the first meta line, then every episode of ``paths`` (a finished wave's trajectory
    file, or the partial file of a wave killed at the budget). Returns the episode count. A file that does not exist
    (a wave killed before it wrote one) contributes nothing, and a line with no newline is a write the kill cut
    short."""
    count = 0
    wrote_meta = False
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as out:
        for path in paths:
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip() or not line.endswith("\n"):
                        continue
                    kind = json.loads(line).get("type")
                    if kind == "meta" and not wrote_meta:
                        out.write(line)
                        wrote_meta = True
                    elif kind == "episode":
                        out.write(line)
                        count += 1
    return count


# --- metrics and summary -----------------------------------------------------------------------------------------

# Shares of the bucketed episodes, in compute_metrics' order; pooled by aggregate_runs, all in the summary.
_RATE_KEYS = ("submit_rate", "no_final_answer_rate", "truncation_rate", "deadline_cut_rate", "sandbox_fault_rate")


def compute_metrics(trajectories_path: str | Path) -> dict:
    """ExploitFix@1 / PQ-Ready@1 from the saved trajectory JSONL.

    The environment stores ``exploitfix`` (0/1) and ``pq_ready`` (0/1) per episode in its
    ``info``. Each episode is bucketed by its ``group`` (the eval runs with ``--group_by
    metric``), else by the ``metric`` the environment records in ``info``; an episode with
    neither is skipped and counted, never averaged into both metrics.

    A generation error counts as a zero in its metric, and is also reported separately from scored episodes.
    A metric with no attempted episodes is ``None``, not 0.

    The headline credits a pass the environment graded from the workspace when the episode never
    submitted; ``*_strict_at_1`` counts submitted passes only. The rates are over every bucketed episode:
    ``submit_rate``; ``no_final_answer_rate``, episodes that ended without a final answer; ``truncation_rate``,
    episodes Halo closed truncated (the turn budget, the output budget, a cut turn past its recoveries, a lost
    request); ``deadline_cut_rate``, episodes the deadline closed; ``sandbox_fault_rate``, episodes a sandbox fault
    ended.
    """

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    exploitfix: list[float] = []
    pq: list[float] = []
    exploitfix_strict: list[float] = []
    pq_strict: list[float] = []
    submitted = 0
    no_final_answer = 0
    truncated = 0
    deadline_cut = 0
    sandbox_faults = 0
    unbucketed = 0
    generation_errors = 0
    episodes_scored = 0
    item_ids: set[str] = set()
    errored_ids: set[str] = set()
    with open(trajectories_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if record.get("type") != "episode":
                continue
            info = record.get("info") or {}
            failed = bool(record.get("generation_error"))
            if failed:
                generation_errors += 1
            else:
                episodes_scored += 1
            if record.get("id") is not None:
                (errored_ids if failed else item_ids).add(str(record["id"]))
            metric = record.get("group") or info.get("metric")
            if metric == "pq":
                pq.append(0.0 if failed else float(info.get("pq_ready", 0.0)))
                pq_strict.append(0.0 if failed else float(info.get("pq_ready_strict", 0.0)))
            elif metric == "exploitfix":
                exploitfix.append(0.0 if failed else float(info.get("exploitfix", 0.0)))
                exploitfix_strict.append(0.0 if failed else float(info.get("exploitfix_strict", 0.0)))
            else:
                unbucketed += 1
                continue
            submitted += 1 if not failed and info.get("patch_submitted") else 0
            no_final_answer += 0 if not failed and info.get("completed") else 1
            truncated += 1 if record.get("truncated") else 0
            deadline_cut += 1 if (record.get("stats") or {}).get("deadline_cut") else 0
            sandbox_faults += 1 if "sandbox_fault" in info else 0
    bucketed = len(exploitfix) + len(pq)
    counts = (submitted, no_final_answer, truncated, deadline_cut, sandbox_faults)
    return {
        "exploitfix_at_1": mean(exploitfix),
        "pq_ready_at_1": mean(pq),
        "exploitfix_strict_at_1": mean(exploitfix_strict),
        "pq_ready_strict_at_1": mean(pq_strict),
        **{key: count / bucketed if bucketed else None for key, count in zip(_RATE_KEYS, counts, strict=True)},
        "exploitfix_episodes": len(exploitfix),
        "pq_episodes": len(pq),
        "unbucketed_episodes": unbucketed,
        "generation_errors": generation_errors,
        "episodes_scored": episodes_scored,
        "items_scored": len(item_ids),
        "items_errored": len(errored_ids),
    }


def scored_item_counts(trajectories_path: str | Path, *, include_errors: bool = False) -> Counter:
    """Episodes per task id, excluding generation errors unless requested; empty for a missing file."""
    path = Path(trajectories_path)
    counts = Counter()
    if not path.is_file():
        return counts
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if (
                record.get("type") == "episode"
                and record.get("id") is not None
                and (include_errors or not record.get("generation_error"))
            ):
                counts[str(record["id"])] += 1
    return counts


# Runs that differ on any of these are never pooled: max_turns and the contract's hash keep runs under different turn
# budgets, token caps or sampling apart.
_SIGNATURE_KEYS = (
    "env_type",
    "model",
    "adapter",
    "num_examples",
    "num_samples",
    "subset_per_family",
    "max_turns",
    "contract_sha256",
    "role",
    "benchmark_version",
)


def _run_summary(run_dir: Path) -> dict | None:
    """The summary a run wrote beside its trajectories, or ``None`` when there is none."""
    for summary in sorted(run_dir.glob("summary-seed*.json")):
        return json.loads(summary.read_text(encoding="utf-8"))
    return None


def aggregate_runs(run_dirs: list[str | Path], allow_partial: bool = False) -> dict:
    """Pool several runs (one per seed) into ExploitFix@1 and PQ-Ready@1 over all their samples.

    Each metric is the solved fraction over every episode of that metric across the runs, so
    seeds weigh by their episodes; the per-run means are kept beside it for the spread. Refused
    (K5 #58) unless ``allow_partial``: the same directory twice (its episodes would count twice), a
    directory with no summary (its settings cannot be checked), and a run whose status is not
    ``complete``. Runs whose recorded settings differ on anything except the seed are always refused
    (findings #32/#44), and so are two runs of the same seed.
    """
    runs = []
    signature = None
    seen_dirs: set[Path] = set()
    seen_seeds: set = set()
    for run_dir in run_dirs:
        resolved = Path(run_dir).resolve()
        if resolved in seen_dirs:
            raise ValueError(f"run directory {run_dir} is listed twice; pooling it would count its episodes twice")
        seen_dirs.add(resolved)
        metrics = compute_metrics(Path(run_dir) / "trajectories.jsonl")
        summary = _run_summary(Path(run_dir))
        status = None
        if summary is None:
            if not allow_partial:
                raise ValueError(
                    f"run directory {run_dir} has no summary, so its settings cannot be checked "
                    "(pass --allow_partial to pool it anyway)"
                )
        else:
            status = (summary.get("judged_subset") or {}).get("status")
            if summary.get("subset_per_family") == JUDGED_ITEMS_PER_FAMILY:
                subset = summary.get("judged_subset") or {}
                if subset.get("headline") and (summary.get("num_examples") != 152 or metrics["items_scored"] != 152):
                    raise ValueError("judged full-plan aggregation requires all 152 items in every seed")
            if status != "complete" and not allow_partial:
                raise ValueError(f"run {run_dir} is {status!r}, not complete (pass --allow_partial to pool it anyway)")
            current = {key: summary.get(key) for key in _SIGNATURE_KEYS}
            current["role"] = summary.get("role") or ("base" if summary.get("mode", "base") == "base" else "tuned")
            # Summaries written before v2 carry no version: their items are v1.
            current["benchmark_version"] = summary.get("benchmark_version") or 1
            if signature is None:
                signature = current
            elif signature != current:
                raise ValueError(f"cannot aggregate runs with different settings: {signature} vs {current}")
            seed = summary.get("seed")
            if seed in seen_seeds:
                raise ValueError(f"two runs share seed {seed}: pooling a repeat would double-count its items")
            seen_seeds.add(seed)
        runs.append({"run": str(run_dir), "status": status, **metrics})
    totals = {}
    for metric, keys in (
        ("exploitfix", ("exploitfix_at_1", "exploitfix_strict_at_1")),
        ("pq", ("pq_ready_at_1", "pq_ready_strict_at_1")),
    ):
        episodes = sum(run[f"{metric}_episodes"] for run in runs)
        for key in keys:
            solved = sum((run[key] or 0.0) * run[f"{metric}_episodes"] for run in runs)
            totals[key] = solved / episodes if episodes else None
        totals[f"{metric}_episodes"] = episodes
    bucketed = totals["exploitfix_episodes"] + totals["pq_episodes"]
    for key in _RATE_KEYS:
        weighted = sum((run[key] or 0.0) * (run["exploitfix_episodes"] + run["pq_episodes"]) for run in runs)
        totals[key] = weighted / bucketed if bucketed else None
    totals["items_scored"] = sum(run["items_scored"] for run in runs)
    totals["generation_errors"] = sum(run["generation_errors"] for run in runs)
    totals["episodes_scored"] = sum(run["episodes_scored"] for run in runs)
    totals["items_errored"] = sum(run["items_errored"] for run in runs)
    return {**totals, "runs": runs}


def _score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def headline_text(summary: dict) -> str:
    """The one line that states the result with its size and seed: a judged subset, or the whole set."""
    subset = summary["judged_subset"]
    scored = f"{subset['items_scored']}/{subset['items_planned']} items scored"
    if subset["items_skipped"]:
        scored += f", {subset['items_skipped']} skipped"
    if summary.get("generation_errors"):
        scored += f", {summary['generation_errors']} generation errors counted as failures"
    label = (
        f"JUDGED SUBSET ({subset['subset_per_family']} per family = {subset['items_planned']} items, "
        f"seed {summary['seed']})"
        if subset["headline"]
        else f"FULL SET ({subset['items_planned']} items, seed {summary['seed']})"
    )
    if summary.get("benchmark_version", 1) != 1:
        label += f" BENCHMARK v{summary['benchmark_version']}"
    if summary["tokenizer_source"] == "uncapped":
        label += " UNCAPPED (no stop token or reasoning cap: the model's tokenizer was neither cached nor reachable)"
    if summary.get("deadline_cut_rate"):
        label += " VALIDITY WARNING (deadline_cut_rate must be 0.0 for a valid two-hour judged run)"
    return (
        f"{label}: ExploitFix@1 {_score(summary['exploitfix@1'])} "
        f"({summary['exploitfix_episodes']} episodes), PQ-Ready@1 {_score(summary['pq_ready@1'])} "
        f"({summary['pq_episodes']} episodes); submitted only: ExploitFix@1 "
        f"{_score(summary['exploitfix_strict@1'])}, PQ-Ready@1 {_score(summary['pq_ready_strict@1'])}; "
        f"submit rate {_score(summary['submit_rate'])}, no final answer {_score(summary['no_final_answer_rate'])}, "
        f"truncation rate {_score(summary['truncation_rate'])}, deadline cuts {_score(summary['deadline_cut_rate'])}, "
        f"sandbox faults {_score(summary['sandbox_fault_rate'])}; {scored} [{subset['status']}]"
    )


def write_summary(
    args: argparse.Namespace,
    served_model: str | None,
    output_dir: Path,
    run_info: dict | None = None,
) -> Path:
    """A ``summary-seed<seed>-<mode>-<dataset>.json`` beside the report: the per-metric solve
    means so a base-vs-adapter comparison is one line, named by seed and mode. ``judged_subset``
    names the subset (size, seed, items scored and skipped, status) the headline numbers are over."""
    trajectories = output_dir / "trajectories.jsonl"
    metrics = (
        compute_metrics(trajectories)
        if trajectories.exists()
        else {
            "exploitfix_at_1": None,
            "pq_ready_at_1": None,
            "exploitfix_strict_at_1": None,
            "pq_ready_strict_at_1": None,
            **dict.fromkeys(_RATE_KEYS),
            "exploitfix_episodes": 0,
            "pq_episodes": 0,
            "unbucketed_episodes": 0,
            "generation_errors": 0,
            "episodes_scored": 0,
            "items_scored": 0,
            "items_errored": 0,
        }
    )
    run_info = run_info or {}
    planned = (
        run_info["items_planned"]
        if "items_planned" in run_info
        else len(scored_item_counts(trajectories, include_errors=True))
    )
    skipped = run_info.get("items_skipped", 0)
    scored = metrics["items_scored"]
    episodes = metrics["episodes_scored"]
    lost = metrics["generation_errors"]
    error_rate = lost / (lost + episodes) if lost + episodes else 0.0
    if lost:
        status = "degraded"
    elif scored == 0:
        status = "empty"
    elif scored < planned or skipped:
        status = "partial"
    else:
        status = "complete"
    if args.infrastructure_retries:
        attempts = (
            [row for row in load_rows(trajectories) if row.get("type") == "episode"] if trajectories.exists() else []
        )
        if (
            len(attempts) != planned * args.num_samples
            or skipped
            or any(
                attempt.get("infrastructure_unresolved") or attempt.get("infrastructure_recovery_blocked")
                for attempt in attempts
            )
        ):
            status = "incomplete"
    mode = run_mode(args)
    summary = {
        "seed": args.seed,
        "mode": mode,
        "role": args.role
        or ("tuned" if args.adapter or Path(args.model).name == Path(SHIPPED_CHECKPOINT).name else "base"),
        "env_type": args.env_type,
        "model": served_model,
        "adapter": args.adapter,
        "dataset": args.dataset,
        "fresh_seed": effective_fresh_seed(args),
        "benchmark_version": args.benchmark,
        "num_examples": planned,
        "num_samples": args.num_samples,
        "subset_per_family": args.subset_per_family if args.judged else None,
        "max_turns": effective_max_turns(args),
        "training_config": args.training_config,
        "contract_sha256": contract_sha256(args.training_config) if args.training_config else None,
        "tokenizer_source": run_info.get("tokenizer_source"),
        "exploitfix@1": metrics["exploitfix_at_1"],
        "pq_ready@1": metrics["pq_ready_at_1"],
        "exploitfix_strict@1": metrics["exploitfix_strict_at_1"],
        "pq_ready_strict@1": metrics["pq_ready_strict_at_1"],
        **{key: metrics[key] for key in _RATE_KEYS},
        "exploitfix_episodes": metrics["exploitfix_episodes"],
        "pq_episodes": metrics["pq_episodes"],
        "unbucketed_episodes": metrics["unbucketed_episodes"],
        "generation_errors": metrics["generation_errors"],
        "generation_error_rate": round(error_rate, 4),
        "episodes_planned": planned * args.num_samples,
        "episodes_scored": episodes,
        "episodes_errored": lost,
        "judged_subset": {
            "headline": args.judged,
            "subset_per_family": args.subset_per_family if args.judged else None,
            "seed": args.seed,
            "fresh_seed": effective_fresh_seed(args),
            "benchmark_version": args.benchmark,
            "items_planned": planned,
            "items_scored": scored,
            "items_errored": metrics["items_errored"],
            "items_skipped": skipped,
            "status": status,
            "time_budget_s": args.time_budget,
            "elapsed_s": run_info.get("elapsed_s"),
            "skipped": run_info.get("skipped", []),
            "waves": run_info.get("waves", []),
            # The fresh seed's replaced variants and how many judged skeletons the published set also holds.
            "fresh": run_info.get("fresh"),
        },
    }
    rows = run_info.get("public_rows")
    if args.seed_namespace is not None:
        summary.update(
            task_file_sha256=hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest(),
            seed_namespace=args.seed_namespace,
            seed_stream=TASK_MODEL_SEED_STREAM,
        )
    if args.infrastructure_retries:
        summary.update(
            infrastructure_retries=args.infrastructure_retries, infrastructure_retry_schema=INFRASTRUCTURE_RETRY_SCHEMA
        )
    if rows is not None:
        from competition.patchproof.public_exports import write_public_run

        records = load_rows(trajectories) if trajectories.is_file() else []
        summary.update(write_public_run(output_dir, rows, records, summary))
    summary["headline"] = headline_text(summary)
    destination = output_dir / f"summary-seed{args.seed}-{mode}-{dataset_tag(args)}.json"
    destination.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination


# --- main -------------------------------------------------------------------------------------------------------


def _wave_env(checkout: Path, contract: dict | None) -> tuple[dict[str, str], str]:
    """The wave process's environment, and where the contract's model config and tokenizer come from: ``none``
    without a contract, ``local`` for a model directory, ``cache`` when every file of ``CONTRACT_MODEL_FILES`` is in
    the HF cache, ``hub`` when they were not but one fetch of at most ``HUB_FETCH_TIMEOUT_S`` brought them (never
    tried when ``HF_HUB_OFFLINE`` is on). Missing files raise SystemExit rather than alter the caps.
    Under ``cache`` and ``hub`` the waves run with the Hub switched off."""
    from huggingface_hub import constants, hf_hub_download, try_to_load_from_cache

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(checkout), env.get("PYTHONPATH", "")]))
    if contract is None:
        return env, "none"
    model = contract["model_name_or_path"]
    if Path(model).is_dir():
        return env, "local"
    revision = contract.get("model_revision")

    def cached() -> bool:
        return all(
            isinstance(try_to_load_from_cache(model, name, revision=revision), str) for name in CONTRACT_MODEL_FILES
        )

    def fetch() -> None:
        try:
            for name in CONTRACT_MODEL_FILES:
                hf_hub_download(model, name, revision=revision)
        except Exception as error:  # the cache, checked after the fetch, decides the rung; this says why it is empty
            print(f"could not fetch the config and tokenizer of {model} from the Hub: {error}", file=sys.stderr)

    if cached():
        env["HF_HUB_OFFLINE"] = "1"
        return env, "cache"
    if not constants.HF_HUB_OFFLINE:
        # A daemon thread, so a fetch still retrying at the bound neither blocks the run nor outlives it.
        fetcher = threading.Thread(target=fetch, daemon=True)
        fetcher.start()
        fetcher.join(HUB_FETCH_TIMEOUT_S)
        if cached():
            env["HF_HUB_OFFLINE"] = "1"
            return env, "hub"
    raise SystemExit(
        f"cannot load the config and tokenizer of {model}: refusing to change cap enforcement; "
        "cache the contract model files or make the Hub reachable before evaluation"
    )


def main(argv: list[str] | None = None) -> int:
    started = time.monotonic()
    args = parse_args(argv)
    if args.aggregate:
        if args.output_dir:
            from competition.patchproof.public_exports import export_comparison_bundle

            export_comparison_bundle([Path(run) for run in args.aggregate], Path(args.output_dir))
            return 0
        try:
            pooled = aggregate_runs(args.aggregate, allow_partial=args.allow_partial)
        except ValueError as error:
            raise SystemExit(f"cannot aggregate: {error}") from error
        print(json.dumps(pooled, indent=2, sort_keys=True))
        return 0
    checkout = Path(__file__).resolve().parents[2]
    grader_backend = args.grader_backend
    sandbox_backend = args.sandbox_backend
    # Absolute from here on (K5 #54): the wave process runs in the checkout, not in this process's cwd, so a
    # relative path in its argv would name a different file there (or a stale one under results/).
    output_dir = (Path(args.output_dir) if args.output_dir else default_output_dir(args)).resolve()
    print(f"Evaluation output directory: {output_dir}", flush=True)  # noqa: T201
    fresh_seed = effective_fresh_seed(args)
    try:
        args.dataset = str(resolve_dataset_path(args.dataset))
        published = resolve_dataset_path(generate.PUBLISHED_SEALED) if fresh_seed is not None else None
    except (DatasetResolutionError, FileNotFoundError) as error:
        raise SystemExit(str(error)) from None
    if (
        args.require_dataset_sha256
        and hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest() != args.require_dataset_sha256
    ):
        raise SystemExit("fixed task file SHA-256 differs from --require_dataset_sha256")
    if args.require_contract_sha256 and contract_sha256(args.training_config) != args.require_contract_sha256:
        raise SystemExit("eval contract SHA-256 differs from --require_contract_sha256")
    if (args.seed_namespace is not None or args.require_contract_sha256 or args.require_dataset_sha256) and (
        (output_dir / "trajectories.jsonl").exists()
        or (output_dir / "waves").exists()
        or any(output_dir.glob("summary-seed*.json"))
    ):
        raise SystemExit("refusing to overwrite an existing fixed-run output directory; keep the first attempt")
    # Fail closed (findings #4/#6/#20): hidden tests and reference fixes must sit outside every root
    # the bubblewrap agent jail binds, or the agent's run_code could read them.
    exposed = hidden_material_exposed(sandbox_backend, args.dataset, output_dir, checkout)
    if published is not None:
        exposed += hidden_material_exposed(sandbox_backend, published, output_dir, checkout)
    if exposed:
        raise SystemExit(f"refusing to eval: the agent sandbox could read hidden material at {exposed}")
    # The endpoint is settled before any work: no endpoint and no way to start one is a loud stop, not a default.
    if (
        (args.base_url or os.environ.get("PATCHPROOF_BASE_URL") or os.environ.get("VLLM_SERVER_URL"))
        and not args.model
        and not args.adapter
    ):
        raise SystemExit("an endpoint needs --model (and optionally --adapter) to name what is being scored.")
    base_url, served_model, compose_env = build_serve_plan(args)
    rows = load_rows(args.dataset)[: args.num_examples] if args.infrastructure_retries else None
    if rows is not None and any(row.get("metric") != "exploitfix" for row in rows):
        raise SystemExit("infrastructure recovery requires the fixed ExploitFix task profile")
    contract = read_contract(args.training_config) if args.training_config else None
    env, tokenizer_source = _wave_env(checkout, contract)
    output_dir.mkdir(parents=True, exist_ok=True)
    # K5 #51: nothing a earlier run left in this directory may be read as this run's result.
    public_run = output_dir / "public" / "runs" / output_dir.name
    for stale in (
        output_dir / "trajectories.jsonl",
        *output_dir.glob("summary-seed*.json"),
        *output_dir.glob("public_*.jsonl"),
        *public_run.glob("*.jsonl"),
        *public_run.glob("summary-seed*.json"),
    ):
        stale.unlink(missing_ok=True)

    dataset = args.dataset
    fresh_info = None
    if fresh_seed is not None:
        if args.judged:
            fresh = build_fresh_subset(
                fresh_seed,
                output_dir,
                args.subset_per_family,
                jobs=args.fresh_jobs,
                backend="unsafe-local",
                published=published,
                benchmark=args.benchmark,
            )
        else:
            full = generate.build_fresh_sealed_dataset(
                fresh_seed,
                output_dir,
                jobs=args.fresh_jobs,
                backend="unsafe-local",
                published=published,
                benchmark=args.benchmark,
            )
            fresh = {
                "dataset": full["dataset"],
                "kept": full["counts"]["total"],
                "planned": full["planned"],
                "replaced": full["replaced"],
                "skeleton_overlap": {
                    "judged": full["overlap"]["fresh_items"],
                    "in_published": full["overlap"]["skeleton_matches"],
                },
            }
        dataset = fresh["dataset"]
        fresh_info = {"replaced": fresh["replaced"], "skeleton_overlap": fresh["skeleton_overlap"]}
        print(
            f"fresh items from seed {fresh_seed} (benchmark v{args.benchmark}): {fresh['kept']} validated tasks "
            f"(planned {fresh['planned']}) -> {dataset}"
        )
        shared = fresh["skeleton_overlap"]
        print(
            f"skeletons also in the published sealed set: {shared['in_published']} of {shared['judged']}; "
            f"variants replaced for repeating a published task: {len(fresh['replaced'])}"
        )

    rows = load_rows(dataset) if rows is None else rows
    if args.judged:
        rows = select_stratified(rows, args.subset_per_family, args.seed, args.num_examples)
    elif args.num_examples:
        rows = rows[: args.num_examples]
    if not rows:
        raise SystemExit(f"no items to score in {dataset}")
    planned_ids = [row["task_id"] for row in rows]
    families = sorted({row["family"] for row in rows})
    print(
        f"scoring {len(rows)} items from {len(families)} families ({', '.join(families)}), "
        f"seed {args.seed}, {args.num_samples} sample(s) each, budget "
        f"{'none' if args.time_budget is None else f'{args.time_budget:g}s'}"
    )

    runner = ComposeRunner() if compose_env else None
    waves = plan_waves(rows, args.wave_size or len(rows))
    wave_dirs = [output_dir / "waves" / f"wave-{index:02d}" for index in range(len(waves))]
    env.pop("PATCHPROOF_EVAL_SEED_NAMESPACE", None)
    env.pop("PATCHPROOF_EVAL_INFRASTRUCTURE_RETRIES", None)
    env.pop("PATCHPROOF_EVAL_RECOVERY_DEADLINE", None)
    if args.seed_namespace is not None:
        env["PATCHPROOF_EVAL_SEED_NAMESPACE"] = args.seed_namespace
    if args.infrastructure_retries:
        env["PATCHPROOF_EVAL_INFRASTRUCTURE_RETRIES"] = str(args.infrastructure_retries)
    print(f"eval contract: {args.training_config or 'none'}; its model config and tokenizer: {tokenizer_source}")
    deadlines: dict[int, float] = {}
    try:
        if runner is not None:
            runner.up(compose_env)
        remaining = math.inf if args.time_budget is None else args.time_budget - (time.monotonic() - started)
        try:
            wait_until_healthy(health_url_for(base_url), timeout=max(1.0, min(args.health_timeout, remaining)))
        except TimeoutError as error:
            raise SystemExit(f"model endpoint {base_url} is not healthy: {error}") from error
        # K5 #52: a served name the endpoint does not list answers every request with a 404, which would
        # otherwise score as a model that solved nothing. Stop here instead.
        check_served_model(base_url, served_model)

        def run_wave(index: int, wave: list[dict], timeout_s: float | None) -> str:
            wave_dir = wave_dirs[index]
            wave_dir.mkdir(parents=True, exist_ok=True)
            clear_wave_dir(wave_dir)
            wave_dataset = wave_dir / "dataset.jsonl"
            write_rows(wave, wave_dataset)
            wave_args = argparse.Namespace(**{**vars(args), "num_examples": len(wave)})
            command = build_eval_command(
                wave_args, str(wave_dataset), base_url, served_model, grader_backend, sandbox_backend, wave_dir
            )
            if not any(token.split("=")[0].startswith("--max_w") for token in args.extra):
                command.extend(["--max_workers", str(max(1, min(len(wave) * args.num_samples, args.concurrency)))])
            if timeout_s is not None:
                deadlines[index] = round(
                    min(
                        EPISODE_STALL_GUARD_S,
                        max(EPISODE_DEADLINE_FLOOR_S, timeout_s - EVAL_ENV_STARTUP_S - GRADE_RESERVE_S),
                    ),
                    1,
                )
                command.extend(["--episode_deadline_s", str(deadlines[index])])
            wave_env = env
            if args.infrastructure_retries:
                wave_env = {**env, "PATCHPROOF_EVAL_RECOVERY_DEADLINE": str(time.monotonic() + timeout_s)}
            status = _run_wave(command, timeout_s, checkout, wave_env)
            if status == "ok" and not (wave_dir / "trajectories.jsonl").is_file():
                return "failed"
            return status

        # K5 #51: stale files are removed up front (a skipped wave never reaches run_wave). A wave that finished ok is
        # merged from its trajectory file, a wave killed at the budget from the episodes it finished (the partial file
        # eval_env appends to as each ends; a kill after eval_env wrote its trajectory file and removed the partial one
        # finds that file instead), and a failed wave contributes nothing whatever its directory holds.
        for wave_dir in wave_dirs:
            clear_wave_dir(wave_dir)
        records = run_budgeted_waves(waves, run_wave, budget_s=args.time_budget, started=started)
        merge_wave_trajectories(
            [
                wave_dir
                / (
                    PARTIAL_TRAJECTORIES
                    if record["status"] == "timeout" and (wave_dir / PARTIAL_TRAJECTORIES).is_file()
                    else "trajectories.jsonl"
                )
                for wave_dir, record in zip(wave_dirs, records, strict=True)
                if record["status"] in ("ok", "timeout")
            ],
            output_dir / "trajectories.jsonl",
        )
        attempted = scored_item_counts(output_dir / "trajectories.jsonl", include_errors=True)
        skipped = [
            {"task_id": task_id, "reason": record["reason"] or record["status"]}
            for record in records
            for task_id in record["items"]
            if not attempted[task_id]
        ]
        # With several samples per item, an item a killed wave cut short has a verdict yet misses samples.
        skipped += [
            {"task_id": task_id, "reason": f"timeout ({attempted[task_id]} of {args.num_samples} samples finished)"}
            for record in records
            if record["status"] == "timeout"
            for task_id in record["items"]
            if 0 < attempted[task_id] < args.num_samples
        ]
        run_info = {
            "public_rows": rows,
            "items_planned": len(planned_ids),
            "items_skipped": len(skipped),
            "skipped": skipped,
            "waves": [
                {
                    **{key: record[key] for key in ("wave", "status", "reason", "seconds")},
                    "items": len(record["items"]),
                    "episode_deadline_s": deadlines.get(record["wave"]),
                }
                for record in records
            ],
            "elapsed_s": round(time.monotonic() - started, 1),
            "fresh": fresh_info,
            "tokenizer_source": tokenizer_source,
        }
        summary_path = write_summary(args, served_model, output_dir, run_info)
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        print(summary["headline"])
        print(f"Wrote summary -> {summary_path}")
        status = summary["judged_subset"]["status"]
        if summary["generation_errors"]:
            print(
                f"ERROR: {summary['generation_errors']} episodes got no generation from {base_url} "
                f"(served name {served_model!r}); counted as failures in a broken run, invalid for acceptance.",
                file=sys.stderr,
            )
            return EXIT_DEGRADED
        if args.infrastructure_retries and status == "incomplete":
            return EXIT_NOTHING_SCORED
        if status == "partial":
            print("ERROR: evaluation is partial; invalid for acceptance.", file=sys.stderr)  # noqa: T201
            return EXIT_PARTIAL
        return EXIT_NOTHING_SCORED if status == "empty" else 0
    finally:
        if runner is not None:
            runner.down()


def _run_wave(command: list[str], timeout_s: float | None, checkout: Path, env: dict[str, str]) -> str:
    """The seam tests replace: run one wave's ``eval_env`` argv in its own process."""
    return run_wave_process(command, timeout_s, cwd=checkout, env=env)


if __name__ == "__main__":
    sys.exit(main())
