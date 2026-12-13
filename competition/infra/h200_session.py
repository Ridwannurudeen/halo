"""One bounded H200 serving and measurement session; dry runs allocate nothing."""

import argparse
import ast
import hashlib
import inspect
import json
import math
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from collections import namedtuple
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import modal
import yaml

from competition.infra import h200_workload, run_eval
from competition.infra.eval_runtime import EVAL_PYTHON, evaluator_image, runtime_preflight_code
from competition.infra.launcher_runtime import (
    REPO,
    SERVER_IMAGE,
    TRAINER_IMAGE,
    load_ref,
    modal_hourly_price,
    read_ref_file,
    redact,
    remote_setup,
    require_budget,
    write_json,
)
from competition.infra.run_eval import combined_worker

STEPS = (
    "serve",
    "zero_adapter",
    "eval_sweep",
    "adapter_sweep",
    "bench",
    "fresh_paired",
    "strength",
    "gate",
    "replay",
    "probe_calibrate",
    "teardown",
)
DEFAULT_STEPS = tuple(step for step in STEPS if step not in {"adapter_sweep", "bench", "fresh_paired", "strength"})
MODEL = "unsloth/gpt-oss-20b-BF16"
FRESH_MODELS = (
    ("base", MODEL, "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"),
    ("sft", "gudman1/patchproof-gptoss20b-sft600-merged", "3efb2bd29265f4ad6fa6a1e0579c102397f5aa20"),
)
FRESH_SEEDS = (11, 22, 33, 44)
# Benchmark v2 (competition/BENCHMARK-V2-DECLARATION.md): a fixed profile, one session per arm, each a full model at its
# pinned revision served alone (no LoRA), scoring the judged command with --benchmark 2 on three unused fresh seeds.
BENCHMARK_V2_ARMS = {"base": FRESH_MODELS[0][1:], "merged": FRESH_MODELS[1][1:]}
BENCHMARK_V2_SEEDS = (20270211, 20270212, 20270213)
BENCHMARK_V2_SECONDS_PER_SEED = 900
BENCHMARK_V2_TIMEOUT_SECONDS = 7200
BENCHMARK_V2_MAX_USD = 18
PUBLISHED_SEALED = "competition/patchproof/data/sealed.jsonl"
# A launch ref must be on the reviewed branch; only the fixed --benchmark-arm profile may also launch from final.
REVIEWED_BRANCHES = ("patchproof-env",)
BENCHMARK_V2_BRANCHES = (*REVIEWED_BRANCHES, "final")
FRESH_DATASET = "competition/patchproof/data/advisory-fresh.jsonl"
DATASET_MANIFEST = "competition/patchproof/data/datasets.json"
FRESH_DATASET_SHA256 = "ae4fbbb0335dda3f34ed9dacd12d01a13447e5b0c8309910a4c6b6581a4963e5"
FRESH_CONTRACT_SHA256 = "9ac183acd7ba1d6e58e9835602eb6f3f9607d57cb8f12e5855626449c062199b"
FRESH_INFRASTRUCTURE_RETRIES = 2
POLL_SECONDS = 60
TEARDOWN_SECONDS = 30
STARTUP_SECONDS = 300
CPU_SETUP_SECONDS = 1500
COMMIT_SECONDS = 60
SETUP_SECONDS = 1500
MODEL_SWEEP_SECONDS = 300
REGRESSION_SECONDS = 120
# Per model: about 660 chat requests of a reasoning model at concurrency 32, plus dataset downloads.
BENCH_MODEL_SECONDS = 1050
ADAPTER_VOLUMES = ("halo-sft-runs",)
ADAPTER_MOUNT = "/adapter-volumes"
ADAPTER_ROOT = "/tmp/adapters"
RESERVED_ADAPTER_NAMES = {h200_workload.SWEEP_BASE_NAME, "zero"}
VolumeAdapter = namedtuple("VolumeAdapter", "name volume path")
HubAdapter = namedtuple("HubAdapter", "name repo revision")
BucketAdapter = namedtuple("BucketAdapter", "name bucket path")
HUB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
REVISION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")
# The only files of a GRPO checkpoint a served LoRA needs; a bucket checkpoint also holds optimizer state.
BUCKET_ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json", "training_provenance.json")
# The pre-declared IFEval diagnostic, amended: a fixed profile. The merged repo is served alone first, then the
# pinned base with SFT600, its strength copies (built by scale_adapter.py) and the run's earlier checkpoints.
STRENGTH_RUN = "runs/modal-sft-20261208-050213-d4ddb412/checkpoints"
STRENGTH_COPIES = "lever-a/sft600-strength"
STRENGTH_ADAPTERS = (
    VolumeAdapter("sft600", "halo-sft-runs", f"{STRENGTH_RUN}/checkpoint-600"),
    *(
        VolumeAdapter(name, "halo-sft-runs", f"{STRENGTH_COPIES}/{name}")
        for name in ("s100", "s085", "s070", "s050", "s001")
    ),
    *(
        VolumeAdapter(f"ck{step}", "halo-sft-runs", f"{STRENGTH_RUN}/checkpoint-{step}")
        for step in (100, 200, 300, 400, 500)
    ),
)
STRENGTH_BASE_REVISION = FRESH_MODELS[0][2]
STRENGTH_MERGED = FRESH_MODELS[1][1:]
STRENGTH_MAX_NUM_SEQS = h200_workload.STRENGTH_IFEVAL_WORKERS * h200_workload.BENCH_CONCURRENCY
# Estimates: a judged dev round of two models, one 16k IFEval cell under six-way load, a 20-prompt rehearsal.
STRENGTH_DEV_ROUND_SECONDS = 900
STRENGTH_CELL_SECONDS = 420
STRENGTH_REHEARSAL_SECONDS = 120


def parse_volume_adapter(text):
    """Parse NAME=VOLUME:PATH. The path becomes a file path inside the container, so accept nothing exotic."""
    name, equals, rest = text.partition("=")
    volume, colon, path = rest.partition(":")
    if not equals or not colon:
        raise argparse.ArgumentTypeError("expected NAME=VOLUME:PATH")
    if not re.fullmatch(r"[a-z0-9-]+", name):
        raise argparse.ArgumentTypeError("adapter NAME must match [a-z0-9-]+")
    if name in RESERVED_ADAPTER_NAMES:
        raise argparse.ArgumentTypeError(f"adapter NAME {name!r} is reserved")
    if volume not in ADAPTER_VOLUMES:
        raise argparse.ArgumentTypeError("VOLUME must be one of " + ", ".join(ADAPTER_VOLUMES))
    if (
        not path
        or path.startswith("/")
        or ".." in path
        or not re.fullmatch(r"[A-Za-z0-9._/-]+", path)
        or any(part in {"", "."} for part in path.split("/"))
    ):
        raise argparse.ArgumentTypeError(
            "PATH must be relative, use only letters, digits, . _ - and /, and contain no '..'"
        )
    return VolumeAdapter(name, volume, path)


def adapter_name(text):
    if not re.fullmatch(r"[a-z0-9-]+", text):
        raise argparse.ArgumentTypeError("adapter NAME must match [a-z0-9-]+")
    if text in RESERVED_ADAPTER_NAMES:
        raise argparse.ArgumentTypeError(f"adapter NAME {text!r} is reserved")
    return text


def parse_hub_adapter(text):
    """Parse NAME=OWNER/REPO[@REVISION]: a LoRA in a PRIVATE Hub model repository."""
    name, equals, rest = text.partition("=")
    repo, at, revision = rest.partition("@")
    if not equals or not HUB_ID.fullmatch(repo) or repo.endswith(".git") or ".." in repo:
        raise argparse.ArgumentTypeError("expected NAME=OWNER/REPO[@REVISION]")
    if at and (not REVISION.fullmatch(revision) or ".." in revision):
        raise argparse.ArgumentTypeError("REVISION must be a branch, tag or commit name")
    return HubAdapter(adapter_name(name), repo, revision or None)


def parse_bucket_adapter(text):
    """Parse NAME=OWNER/BUCKET:PATH: the checkpoint folder of a PRIVATE HF bucket, e.g. a GRPO run's output."""
    name, equals, rest = text.partition("=")
    bucket, colon, path = rest.partition(":")
    if not equals or not colon or not HUB_ID.fullmatch(bucket):
        raise argparse.ArgumentTypeError("expected NAME=OWNER/BUCKET:PATH")
    if (
        not path
        or path.startswith("/")
        or ".." in path
        or not re.fullmatch(r"[A-Za-z0-9._/-]+", path)
        or any(part in {"", "."} for part in path.split("/"))
    ):
        raise argparse.ArgumentTypeError(
            "PATH must be relative, use only letters, digits, . _ - and /, and contain no '..'"
        )
    return BucketAdapter(adapter_name(name), bucket, path)


def sweep_adapters(args):
    """Every adapter the server loads, in command-line order within each kind."""
    return [*args.volume_adapters, *args.hub_adapters, *args.bucket_adapters]


def hub_secret_needed(args):
    """Private Hub reads (an adapter or the base model) need the Modal secret on the server."""
    if getattr(args, "no_hf_secret", False):
        return False
    return bool(
        args.hub_adapters
        or args.bucket_adapters
        or args.base_model != MODEL
        or "fresh_paired" in args.steps
        or "strength" in args.steps
        # The v2 arm stages the public pinned sealed reference for overlap screening before going offline.
        or bool(getattr(args, "benchmark_arm", None))
    )


def expected_seconds(args):
    seconds = SETUP_SECONDS
    if getattr(args, "benchmark_arm", None):
        seconds += len(BENCHMARK_V2_SEEDS) * BENCHMARK_V2_SECONDS_PER_SEED
    if "strength" in args.steps:
        dev_rounds = math.ceil(len(h200_workload.STRENGTH_SCORED) / h200_workload.STRENGTH_DEV_WORKERS)
        cells = math.ceil(len(h200_workload.strength_plan()) / h200_workload.STRENGTH_IFEVAL_WORKERS)
        seconds += 2 * STARTUP_SECONDS + 4 * STRENGTH_REHEARSAL_SECONDS
        seconds += dev_rounds * STRENGTH_DEV_ROUND_SECONDS + cells * STRENGTH_CELL_SECONDS
    if "fresh_paired" in args.steps:
        seconds += len(FRESH_SEEDS) * len(FRESH_MODELS) * (STARTUP_SECONDS + MODEL_SWEEP_SECONDS)
    if "adapter_sweep" in args.steps:
        per_model = MODEL_SWEEP_SECONDS + (REGRESSION_SECONDS if "replay" in args.steps else 0)
        seconds += per_model * (1 + len(sweep_adapters(args)))
    if "bench" in args.steps:
        seconds += math.ceil(
            BENCH_MODEL_SECONDS * max(1, args.bench_max_gen_toks / h200_workload.BENCH_MAX_GEN_TOKS)
        ) * (1 + len(sweep_adapters(args)))
    return seconds


def serving_image(args):
    """The evaluator image; the bench step adds the pinned lm-evaluation-harness to the same venv as its other pins."""
    image = evaluator_image()
    if {"bench", "strength"} & set(args.steps):
        spec = shlex.quote(f"lm_eval[api,ifeval]=={h200_workload.LM_EVAL_VERSION}")
        image = image.run_commands(
            f"{EVAL_PYTHON} -m pip install {spec}",
            # ifeval's sentence splitter needs this nltk table; fetch it at build time, not during the run.
            f"{EVAL_PYTHON} -m nltk.downloader punkt_tab",
        )
    return image


def start_ceiling(args):
    return args.timeout_seconds + 2 * STARTUP_SECONDS + CPU_SETUP_SECONDS + TEARDOWN_SECONDS


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", default="patchproof-env")
    parser.add_argument(
        "--benchmark-arm",
        choices=sorted(BENCHMARK_V2_ARMS),
        help="Fixed benchmark v2 eval_sweep arm: the full model at its pinned revision, seeds "
        + ", ".join(map(str, BENCHMARK_V2_SEEDS)),
    )
    parser.add_argument("--steps", nargs="+", default=list(DEFAULT_STEPS), help="Space- or comma-separated step names")
    parser.add_argument("--hf-repo", help="PRIVATE Hub repository for the zero adapter")
    parser.add_argument("--secret", default="halo-hf", help="Existing Modal secret containing HF_TOKEN")
    parser.add_argument(
        "--no-hf-secret",
        action="store_true",
        help="With --benchmark-arm: attach no Modal secret to any container and prove, from inside each container, "
        "that no Hub token is present and the Hub cache starts empty (the logged-out judge path)",
    )
    parser.add_argument("--eval-args", default="", help="Literal evaluator arguments, shell-quoted as one string")
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--max-model-len", type=int, default=131072)
    parser.add_argument("--timeout-seconds", type=int, default=10800)
    parser.add_argument("--max-usd", type=float, default=25)
    parser.add_argument("--region", default="us-east")
    parser.add_argument("--volume", default="halo-h200-sessions")
    parser.add_argument(
        "--bench-max-gen-toks",
        type=int,
        default=h200_workload.BENCH_MAX_GEN_TOKS,
        help="Maximum generation tokens for each public benchmark (default: 8192)",
    )
    parser.add_argument(
        "--bench-tasks",
        nargs="+",
        choices=[item[0] for item in h200_workload.BENCHMARKS],
        default=[item[0] for item in h200_workload.BENCHMARKS],
        help="Public benchmarks to run, in the given order (default: all)",
    )
    parser.add_argument(
        "--bench-record-metadata",
        action="store_true",
        help="Record per-prompt benchmark finish reasons, length cut-offs and empty answers",
    )
    parser.add_argument("--bench-temperature", type=float, help="Opt-in IFEval diagnostic temperature")
    parser.add_argument("--bench-top-p", type=float, help="Opt-in IFEval diagnostic top-p")
    parser.add_argument("--bench-thinking-token-budget", type=int, help="Opt-in IFEval diagnostic reasoning-token cap")
    parser.add_argument(
        "--volume-adapter",
        dest="volume_adapters",
        action="append",
        default=[],
        type=parse_volume_adapter,
        metavar="NAME=VOLUME:PATH",
        help="Serve the LoRA at PATH on a read-only Modal volume under NAME; repeatable",
    )
    parser.add_argument(
        "--hub-adapter",
        dest="hub_adapters",
        action="append",
        default=[],
        type=parse_hub_adapter,
        metavar="NAME=OWNER/REPO[@REV]",
        help="Serve the LoRA in a PRIVATE Hub model repository under NAME (pinned to the resolved commit); repeatable",
    )
    parser.add_argument(
        "--bucket-adapter",
        dest="bucket_adapters",
        action="append",
        default=[],
        type=parse_bucket_adapter,
        metavar="NAME=OWNER/BUCKET:PATH",
        help="Serve the LoRA checkpoint folder PATH of a PRIVATE HF bucket (a GRPO run's output) under NAME; repeatable",
    )
    parser.add_argument(
        "--base-model",
        default=MODEL,
        help="Hub id served as the base and required as every adapter's base_model_name_or_path "
        "(e.g. the private merged SFT checkpoint); default: " + MODEL,
    )
    parser.add_argument(
        "--base-revision",
        help="Pin the benchmark base model and tokenizer to a Hub branch, tag or commit",
    )
    parser.add_argument(
        "--sweep-dataset",
        choices=sorted(h200_workload.SWEEP_DATASETS),
        default=h200_workload.DEFAULT_SWEEP_DATASET,
        help="Eval set adapter_sweep scores; sealed and headroom are never offered",
    )
    parser.add_argument(
        "--sweep-samples",
        type=int,
        default=1,
        help="Samples per task each adapter_sweep model draws (distinct request seeds, scores averaged)",
    )
    parser.add_argument(
        "--eval-seeds",
        nargs="+",
        type=int,
        help="eval_sweep runs the judged eval once per seed at concurrency 32 (the organizers' rerun) "
        "instead of once at 32 and once at 64 under --seed",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    requested = {step for entry in args.steps for step in entry.split(",")}
    if not requested or requested - set(STEPS):
        parser.error("--steps must name steps from " + ", ".join(STEPS))
    # Every measurement needs a healthy server; calibration also needs the zero adapter.
    if requested - {"teardown"}:
        requested.add("serve")
    if "probe_calibrate" in requested:
        requested.add("zero_adapter")
    requested.add("teardown")
    args.steps = [step for step in STEPS if step in requested]
    if args.base_revision is not None:
        if "bench" not in requested:
            parser.error("--base-revision requires --steps bench")
        if not REVISION.fullmatch(args.base_revision) or ".." in args.base_revision:
            parser.error("--base-revision must be a branch, tag or commit name")
    if not 0 < args.bench_max_gen_toks < args.max_model_len:
        parser.error("--bench-max-gen-toks must be positive and below --max-model-len")
    if len(args.bench_tasks) != len(set(args.bench_tasks)):
        parser.error("--bench-tasks must not repeat a benchmark")
    if "bench" not in requested and (
        args.bench_max_gen_toks != h200_workload.BENCH_MAX_GEN_TOKS
        or args.bench_tasks != [item[0] for item in h200_workload.BENCHMARKS]
        or args.bench_record_metadata
    ):
        parser.error("benchmark overrides require --steps bench")
    diagnostic = any(
        value is not None for value in (args.bench_temperature, args.bench_top_p, args.bench_thinking_token_budget)
    )
    if diagnostic and (
        requested != {"serve", "bench", "teardown"} or args.bench_tasks != ["ifeval"] or not args.bench_record_metadata
    ):
        parser.error(
            "benchmark decoding overrides require isolated --steps bench --bench-tasks ifeval --bench-record-metadata"
        )
    if args.bench_temperature is not None and (
        not math.isfinite(args.bench_temperature) or args.bench_temperature < 0
    ):
        parser.error("--bench-temperature must be finite and nonnegative")
    if args.bench_top_p is not None and (not math.isfinite(args.bench_top_p) or not 0 < args.bench_top_p <= 1):
        parser.error("--bench-top-p must be finite and in (0, 1]")
    if (
        args.bench_thinking_token_budget is not None
        and not 0 < args.bench_thinking_token_budget < args.bench_max_gen_toks
    ):
        parser.error("--bench-thinking-token-budget must be positive and below --bench-max-gen-toks")
    if "fresh_paired" in requested and (
        requested != {"serve", "fresh_paired", "teardown"}
        or args.base_model != MODEL
        or sweep_adapters(args)
        or args.eval_args
        or args.eval_seeds is not None
        or args.seed != 20270101
        or args.sweep_samples != 1
        or args.hf_repo is not None
    ):
        parser.error(
            "fresh_paired is a fixed two-model, four-seed profile; other steps and evaluator overrides are refused"
        )
    if "strength" in requested:
        if (
            requested != {"serve", "strength", "teardown"}
            or args.base_model != MODEL
            or args.base_revision is not None
            or sweep_adapters(args)
            or args.eval_args
            or args.eval_seeds is not None
            or args.seed != 20270101
            or args.sweep_samples != 1
            or args.hf_repo is not None
            or args.bench_max_gen_toks != h200_workload.BENCH_MAX_GEN_TOKS
            or args.bench_tasks != [item[0] for item in h200_workload.BENCHMARKS]
            or args.bench_record_metadata
        ):
            parser.error(
                "strength is a fixed declared profile; other steps, models, adapters and overrides are refused"
            )
        args.volume_adapters = list(STRENGTH_ADAPTERS)
        args.base_revision = STRENGTH_BASE_REVISION
    if args.benchmark_arm:
        if (
            requested != {"serve", "eval_sweep", "teardown"}
            or args.base_model != MODEL
            or args.base_revision is not None
            or sweep_adapters(args)
            or args.eval_args
            or args.eval_seeds is not None
            or args.seed != 20270101
            or args.sweep_samples != 1
            or args.hf_repo is not None
            or args.max_model_len != 131072
            or args.timeout_seconds != BENCHMARK_V2_TIMEOUT_SECONDS
            or args.max_usd > BENCHMARK_V2_MAX_USD
        ):
            parser.error(
                f"--benchmark-arm is a fixed profile: --steps eval_sweep only, no model, adapter or evaluator "
                f"overrides, --timeout-seconds {BENCHMARK_V2_TIMEOUT_SECONDS} and --max-usd <= {BENCHMARK_V2_MAX_USD}"
            )
        args.base_model, args.base_revision = BENCHMARK_V2_ARMS[args.benchmark_arm]
        args.eval_seeds = list(BENCHMARK_V2_SEEDS)
        args.eval_args = f"--benchmark 2 --require_contract_sha256 {FRESH_CONTRACT_SHA256}"
    elif args.no_hf_secret:
        parser.error("--no-hf-secret requires --benchmark-arm")
    if "zero_adapter" in requested and (
        not args.hf_repo
        or len(args.hf_repo.split("/")) != 2
        or any(not part or part.startswith(".") for part in args.hf_repo.split("/"))
        or any(char in args.hf_repo for char in "\\: \n\r")
    ):
        parser.error("--hf-repo owner/repository is required for zero_adapter and probe_calibrate")
    if not HUB_ID.fullmatch(args.base_model) or ".." in args.base_model:
        parser.error("--base-model must be a Hub id OWNER/NAME")
    names = [adapter.name for adapter in sweep_adapters(args)]
    if len(names) != len(set(names)):
        parser.error("adapter names must be unique across --volume-adapter, --hub-adapter and --bucket-adapter")
    if not math.isfinite(args.max_usd) or args.max_usd <= 0:
        parser.error("--max-usd must be finite and positive")
    if not 60 <= args.timeout_seconds <= 86400 or not 0 <= args.seed <= 2**31 - 1:
        parser.error("timeout must be 60..86400 seconds and seed 0..2147483647")
    if {"adapter_sweep", "bench", "strength"} & set(args.steps) and args.timeout_seconds < expected_seconds(args):
        parser.error(f"--timeout-seconds must cover the expected {expected_seconds(args)} second session")
    if not 65536 <= args.max_model_len <= 131072:
        parser.error("--max-model-len must be 65536..131072 for GPT-OSS eval prompt headroom")
    try:
        args.eval_args = shlex.split(args.eval_args)
    except ValueError as exc:
        parser.error(str(exc))
    reserved = {
        "--full",
        "--model",
        "--adapter",
        "--base_url",
        "--served_name",
        "--output_dir",
        "--seed",
        "--concurrency",
        "--max_workers",
        "--wave_size",
        "--aggregate",
        "--num_samples",
        "--training_config",
    }
    if any(
        len(name := token.split("=")[0]) > 2
        and name.startswith("--")
        and any(flag.startswith(name) for flag in reserved)
        for token in args.eval_args
    ):
        parser.error(
            "--eval-args cannot override the base model, judged mode, sample count, output or sweep concurrency"
        )
    return args


def adapter_modules(adapters):
    return [f"{adapter.name}={ADAPTER_ROOT}/{adapter.name}" for adapter in adapters]


def server_arguments(
    max_model_len=131072, adapters=(), base_model=MODEL, revision=None, tokenizer_revision=None, strength=False
):
    args = argparse.Namespace(
        provider="modal", model=base_model, max_model_len=max_model_len, tool_parser="gpt_oss_text", adapter=None
    )
    command = run_eval.server_args(args)
    command[command.index("patchproof-base")] = base_model
    seqs = STRENGTH_MAX_NUM_SEQS if strength else 64
    command += ["--max-num-seqs", str(seqs), "--enable-prefix-caching", "--enable-lora", "--max-lora-rank", "64"]
    if strength and adapters:
        # Every adapter stays resident, so cells of different models batch together.
        command += ["--max-loras", str(len(adapters)), "--max-cpu-loras", str(len(adapters))]
    if revision:
        command += ["--revision", revision]
    if tokenizer_revision:
        command += ["--tokenizer-revision", tokenizer_revision]
    return command + (["--lora-modules", *adapter_modules(adapters)] if adapters else [])


def staged_adapter_check(base_model):
    """The fail-closed checks every staged adapter passes, whatever it was copied from, before vLLM starts."""
    return f"""    if any(entry.is_symlink() for entry in target.rglob('*')):
        raise RuntimeError('Adapter contains a symlink: ' + name)
    if not Path(target, 'adapter_model.safetensors').is_file():
        raise RuntimeError('Adapter has no adapter_model.safetensors: ' + name)
    config = json.loads(Path(target, 'adapter_config.json').read_text())
    provenance_path = Path(target, 'training_provenance.json')
    provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {{}}
    validate_adapter(config, provenance, {base_model!r}, 'gpt_oss')
    print('H200_ADAPTER_VALIDATED=' + name, flush=True)
"""


def adapter_staging_code(adapters, base_model=MODEL):
    """Copy or download each adapter to local disk and validate it, failing closed, before vLLM starts.

    Volume adapters are copied from a read-only mount. Hub adapters must live in a private repository and are pinned to
    the commit the revision resolves to. Bucket adapters must live in a private bucket and only the three adapter
    files are fetched. Every kind then passes the same checks, including a base model equal to ``base_model``."""
    if not adapters:
        return ""
    volumes = [tuple(a) for a in adapters if isinstance(a, VolumeAdapter)]
    hubs = [tuple(a) for a in adapters if isinstance(a, HubAdapter)]
    buckets = [tuple(a) for a in adapters if isinstance(a, BucketAdapter)]
    check = staged_adapter_check(base_model)
    code = "\nimport json\nimport shutil\n" + inspect.getsource(run_eval.validate_adapter)
    if volumes:
        code += f"""
for name, volume, relative in {volumes!r}:
    root = Path({ADAPTER_MOUNT!r}, volume).resolve()
    source = Path(root, relative).resolve()
    if not source.is_relative_to(root) or not source.is_dir():
        raise RuntimeError('Adapter path is not a directory inside its volume: ' + name)
    target = Path({ADAPTER_ROOT!r}, name)
    shutil.copytree(source, target, symlinks=True)
{check}"""
    if hubs or buckets:
        code += """
import os
from pathlib import PurePosixPath
from huggingface_hub import HfApi
api = HfApi(token=os.environ['HF_TOKEN'])
"""
    if hubs:
        code += f"""
from huggingface_hub import snapshot_download
for name, repo, revision in {hubs!r}:
    info = api.model_info(repo, revision=revision)
    if not info.private:
        raise RuntimeError('Adapter repository is not private: ' + name)
    if not info.sha:
        raise RuntimeError('Adapter revision did not resolve to a commit: ' + name)
    target = Path({ADAPTER_ROOT!r}, name)
    snapshot_download(repo, revision=info.sha, local_dir=str(target), token=os.environ['HF_TOKEN'])
    print('H200_ADAPTER_REVISION=' + name + '@' + info.sha, flush=True)
{check}"""
    if buckets:
        code += f"""
for name, bucket, relative in {buckets!r}:
    if not api.bucket_info(bucket).private:
        raise RuntimeError('Adapter bucket is not private: ' + name)
    prefix = relative.strip('/') + '/'
    found = {{}}
    for item in api.list_bucket_tree(bucket, prefix=prefix, recursive=False):
        parts = PurePosixPath(str(item.path).removeprefix(prefix)).parts
        if item.type == 'file' and len(parts) == 1 and parts[0] in {BUCKET_ADAPTER_FILES!r}:
            found[parts[0]] = item
    if 'adapter_model.safetensors' not in found or 'adapter_config.json' not in found:
        raise RuntimeError('Bucket path holds no adapter files: ' + name)
    target = Path({ADAPTER_ROOT!r}, name)
    target.mkdir(parents=True)
    api.download_bucket_files(bucket, [(item, str(Path(target, file))) for file, item in found.items()])
{check}"""
    return code


def server_code(
    max_model_len=131072, adapters=(), base_model=MODEL, revision=None, tokenizer_revision=None, strength=False
):
    args = argparse.Namespace(
        provider="modal",
        model=base_model,
        max_model_len=max_model_len,
        tool_parser="gpt_oss_text",
        adapter=None,
        gpu="H200",
    )
    code = run_eval.server_code(args, "/inputs/source.tar")
    start = code.index("os.execvp('vllm'")
    # Inspect the actual image before starting vLLM, rather than assuming its tag implies its API.
    return (
        code[:start]
        + adapter_staging_code(adapters, base_model)
        + """
from importlib.metadata import distribution
installed = distribution('vllm')
router_source = Path(installed.locate_file('vllm/entrypoints/serve/lora/api_router.py')).read_text()
if installed.version != '0.32.0' or '/v1/load_lora_adapter' not in router_source:
    raise RuntimeError('Pinned image does not expose the verified vLLM 0.32.0 dynamic LoRA API')
print('H200_VLLM_VERSION=' + installed.version, flush=True)
os.environ['VLLM_ALLOW_RUNTIME_LORA_UPDATING'] = 'True'
"""
        + f"\nos.execvp('vllm', {server_arguments(max_model_len, adapters, base_model, revision, tokenizer_revision, strength)!r})\n"
    )


def judge_launch_line(args):
    command = server_arguments(
        args.max_model_len,
        base_model=args.base_model,
        revision=args.base_revision,
        tokenizer_revision=args.base_revision,
    )
    command[command.index("--host") + 1] = "0.0.0.0"
    command[command.index("--chat-template") + 1] = "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
    if args.hf_repo:
        command += ["--lora-modules", "patchproof=" + args.hf_repo]
    return (
        'docker run --rm --gpus all -p 127.0.0.1:8000:8000 -v "$PWD/jinja-templates:/jinja-templates:ro" '
        + shlex.join(
            ["-e", "VLLM_SERVER_DEV_MODE=0", "-e", "VLLM_ALLOW_RUNTIME_LORA_UPDATING=False"]
            + (["-e", "HF_TOKEN"] if args.hf_repo else [])
            + ["--entrypoint", "vllm", SERVER_IMAGE, *command[1:]]
        )
    )


def validate_eval_args(sources, eval_args, seed):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    constants = {}
    trees = [ast.parse(source) for source in sources]
    for tree in trees:
        for node in tree.body:
            if isinstance(node, ast.Assign):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        constants[target.id] = value
    for tree in trees:
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                continue
            flags = [arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
            if not flags or not flags[0].startswith("-"):
                continue
            keywords = {}
            for item in node.keywords:
                if item.arg == "type":
                    converter = {"int": int, "float": float, "str": str, "Path": Path}.get(
                        item.value.id if isinstance(item.value, ast.Name) else None
                    )
                    if converter is None:
                        raise ValueError("Unsupported evaluator type: " + ast.unparse(item.value))
                    keywords["type"] = converter
                elif item.arg == "nargs" and isinstance(item.value, ast.Attribute) and item.value.attr == "REMAINDER":
                    keywords["nargs"] = argparse.REMAINDER
                elif item.arg in {"action", "nargs", "choices"}:
                    value = item.value
                    if (
                        item.arg == "choices"
                        and isinstance(value, ast.Call)
                        and isinstance(value.func, ast.Name)
                        and value.func.id in {"list", "tuple"}
                        and len(value.args) == 1
                        and not value.keywords
                    ):
                        value = value.args[0]
                    try:
                        keywords[item.arg] = (
                            constants[value.id] if isinstance(value, ast.Name) else ast.literal_eval(value)
                        )
                    except (KeyError, ValueError, TypeError):
                        raise ValueError(f"Unsupported evaluator {item.arg}: " + ast.unparse(item.value)) from None
            parser.add_argument(*flags, **keywords)
    parsed, unknown = parser.parse_known_args(eval_args)
    if unknown:
        raise ValueError("Unknown top-level --eval-args option")
    for token in getattr(parsed, "extra", None) or []:
        name = token.split("=")[0]
        if name.startswith("--") and any(flag.startswith(name) for flag in constants.get("RESERVED_EXTRA_FLAGS", ())):
            raise ValueError("--extra contains a reserved evaluator option")
    for name in ("time_budget", "health_timeout", "subset_per_family", "fresh_jobs", "max_turns", "num_examples"):
        value = getattr(parsed, name, None)
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("Evaluator numeric limits must be finite and positive")
    fresh_seed = getattr(parsed, "fresh_seed", None)
    if fresh_seed is None and not getattr(parsed, "no_fresh", False):
        fresh_seed = seed
    if fresh_seed == constants.get("_DEFAULT_SEED"):
        raise ValueError("Fresh evaluation cannot use the published seed; choose another seed or --no_fresh")


def preflight(
    sha, steps, *, max_model_len=131072, eval_args=(), seed=20270101, sweep_dataset=None, benchmark_v2=False
):
    branches = BENCHMARK_V2_BRANCHES if benchmark_v2 else REVIEWED_BRANCHES
    for branch in branches:
        try:
            subprocess.run(["git", "merge-base", "--is-ancestor", sha, branch], cwd=REPO, check=True)
            break
        except subprocess.CalledProcessError:
            if branch == branches[-1]:
                raise
    files = {"jinja-templates/gpt-oss/gpt-oss-harmony.jinja"}
    if set(steps) & {"eval_sweep", "adapter_sweep", "gate", "fresh_paired", "strength"}:
        files.update(
            {
                run_eval.EVALUATOR,
                "competition/patchproof/serving.py",
                "competition/patchproof/sandbox_policy.py",
                "competition/patchproof/configs/eval-contract-gptoss-20b.yaml",
            }
        )
    if "adapter_sweep" in steps:
        files.add(h200_workload.sweep_dataset(sweep_dataset or h200_workload.DEFAULT_SWEEP_DATASET)[0])
    if "gate" in steps:
        files.add("competition/patchproof/generate.py")
    for step, name in (("replay", "build_replay.py"), ("probe_calibrate", "regression_probe.py")):
        if step in steps:
            files.add("competition/patchproof/" + name)
    errors = []
    sources = {}
    for path in sorted(files):
        try:
            text = read_ref_file(sha, path)
            sources[path] = text
            if path.endswith(".py"):
                ast.parse(text, filename=path)
        except (subprocess.CalledProcessError, SyntaxError) as exc:
            errors.append(f"{path}: {type(exc).__name__}")
    contract_path = "competition/patchproof/configs/eval-contract-gptoss-20b.yaml"
    if "fresh_paired" in steps:
        pinned = {}
        for path in (FRESH_DATASET, DATASET_MANIFEST):
            try:
                pinned[path] = read_ref_file(sha, path)
            except subprocess.CalledProcessError:
                pinned[path] = None
        try:
            record = json.loads(pinned[DATASET_MANIFEST] or "{}").get(FRESH_DATASET)
        except (ValueError, AttributeError):
            record = None
        if pinned[FRESH_DATASET] is not None:
            matches = hashlib.sha256(pinned[FRESH_DATASET].encode("utf-8")).hexdigest() == FRESH_DATASET_SHA256
        else:
            matches = isinstance(record, dict) and (record.get("sha256"), record.get("rows")) == (
                FRESH_DATASET_SHA256,
                75,
            )
        if not matches:
            errors.append("Fresh fixed task file pin differs from the predeclared 75 tasks")
        if (
            hashlib.sha256(sources.get(contract_path, "").replace("\r\n", "\n").encode("utf-8")).hexdigest()
            != FRESH_CONTRACT_SHA256
        ):
            errors.append("Fresh eval contract SHA-256 differs from the predeclared contract")
        for flag in ("--seed_namespace", "--require_contract_sha256", "--require_dataset_sha256"):
            if flag not in sources.get(run_eval.EVALUATOR, ""):
                errors.append("Fresh evaluator is missing " + flag)
        try:
            validate_eval_args(
                [
                    sources.get(run_eval.EVALUATOR, ""),
                    sources.get("competition/patchproof/serving.py", ""),
                    sources.get("competition/patchproof/sandbox_policy.py", ""),
                ],
                ["--infrastructure_retries", str(FRESH_INFRASTRUCTURE_RETRIES)],
                seed,
            )
        except (ValueError, argparse.ArgumentError, SyntaxError) as exc:
            errors.append("Fresh evaluator recovery: " + str(exc))
    if contract_path in sources:
        try:
            contract = yaml.safe_load(sources[contract_path])
            if max_model_len < 65536 or max_model_len - contract["rollout_max_tokens"] < 49152:
                errors.append("max_model_len leaves insufficient eval contract prompt headroom")
        except (yaml.YAMLError, KeyError, TypeError) as exc:
            errors.append("Eval contract: " + type(exc).__name__)
    if "eval_sweep" in steps and run_eval.EVALUATOR in sources:
        try:
            validate_eval_args(
                [
                    sources[run_eval.EVALUATOR],
                    sources.get("competition/patchproof/serving.py", ""),
                    sources.get("competition/patchproof/sandbox_policy.py", ""),
                ],
                eval_args,
                seed,
            )
        except (ValueError, argparse.ArgumentError) as exc:
            errors.append("Eval arguments: " + str(exc))
    return errors


def check_cost(started, rate, maximum, timeout, now=None):
    elapsed = max(0, (time.monotonic() if now is None else now) - started)
    spend = rate * elapsed / 3600
    if elapsed >= timeout or rate * (elapsed + POLL_SECONDS + TEARDOWN_SECONDS) / 3600 > maximum:
        raise TimeoutError("Session time/cost guard reached; stopping all containers")
    return spend


def workload_options(args):
    options = {
        "model": args.base_model,
        "hf_repo": args.hf_repo,
        "steps": args.steps,
        "eval_args": args.eval_args,
        "seed": args.seed,
        "adapters": [adapter.name for adapter in sweep_adapters(args)],
        "sweep_dataset": args.sweep_dataset,
        "eval_seeds": args.eval_seeds,
        "sweep_samples": args.sweep_samples,
        "bench_tasks": args.bench_tasks,
        "bench_max_gen_toks": args.bench_max_gen_toks,
        "bench_record_metadata": args.bench_record_metadata,
    }
    for name in ("bench_temperature", "bench_top_p", "bench_thinking_token_budget"):
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    if "strength" in args.steps:
        options["adapter_root"] = ADAPTER_ROOT
    return options


def workload_code(args, output):
    source = Path(__file__).with_name("h200_workload.py").read_text(encoding="utf-8")
    options = workload_options(args)
    if "fresh_paired" in args.steps:
        options["steps"] = ["eval_sweep"]
    return remote_setup() + "\n" + source + f"\nprepare_workload({options!r}, Path({output!r}))\n"


def gpu_workload_code(args, output, phase_output=None):
    """The GPU-side workload; ``phase_output`` instead runs the strength profile's merged-repo phase there."""
    source = Path(__file__).with_name("h200_workload.py").read_text(encoding="utf-8")
    options = workload_options(args)
    if phase_output:
        options.update(model=STRENGTH_MERGED[0], steps=["serve", "strength_merged", "teardown"], adapters=[])
    return (
        "import os, sys\nfrom pathlib import Path\nos.chdir('/tmp/halo-source')\n"
        "sys.path.insert(0, '/tmp/halo-source')\nos.environ['PYTHONPATH'] = '/tmp/halo-source'\nos.environ['HALO_IN_CONTAINER'] = '1'\n"
        + source
        + (benchmark_staging_code(output) if getattr(args, "benchmark_arm", None) else "")
        + f"\nprepared = json.loads(Path({output!r}, 'prepared.json').read_text())\n"
        + f"run_workload({options!r}, 'http://127.0.0.1:8000/v1', Path({(phase_output or output)!r}))\n"
        + (cache_revisions_code(output, pinned_cache_models(args)) if getattr(args, "no_hf_secret", False) else "")
    )


def strength_phases(args, output):
    """The merged repository served alone for the rehearsal, then the pinned base with every adapter."""
    merged_output = output + "/merged-phase"
    return [
        {
            "server": server_code(args.max_model_len, (), *STRENGTH_MERGED, STRENGTH_MERGED[1]),
            "workload": gpu_workload_code(args, output, merged_output),
            "output": merged_output,
        },
        {
            "server": server_code(
                args.max_model_len, sweep_adapters(args), args.base_model, args.base_revision, args.base_revision, True
            ),
            "workload": gpu_workload_code(args, output),
            "output": output,
        },
    ]


def fresh_paired_plan(args, output):
    blocks = []
    for index, seed in enumerate(FRESH_SEEDS):
        for role, model, revision in FRESH_MODELS if index % 2 == 0 else reversed(FRESH_MODELS):
            folder = PurePosixPath(output) / "fresh_paired" / f"seed-{seed}" / role
            blocks.append(
                {
                    "seed": seed,
                    "role": role,
                    "model": model,
                    "revision": revision,
                    "output": str(folder),
                    "server": server_arguments(args.max_model_len, base_model=model, revision=revision),
                    "eval": [
                        "python",
                        run_eval.EVALUATOR,
                        "--model",
                        model,
                        "--base_url",
                        "http://127.0.0.1:8000/v1",
                        "--output_dir",
                        str(folder),
                        "--full",
                        "--dataset",
                        FRESH_DATASET,
                        "--num_examples",
                        "75",
                        "--num_samples",
                        "1",
                        "--seed",
                        str(seed),
                        "--seed_namespace",
                        model,
                        "--concurrency",
                        "32",
                        "--time_budget",
                        "6000",
                        "--require_dataset_sha256",
                        FRESH_DATASET_SHA256,
                        "--require_contract_sha256",
                        FRESH_CONTRACT_SHA256,
                        "--infrastructure_retries",
                        str(FRESH_INFRASTRUCTURE_RETRIES),
                    ],
                }
            )
    return blocks


def contract_cache_code(output):
    """Pin the contract tokenizer/config cache to the base snapshot, record it, then go offline without tokens."""
    model, revision = FRESH_MODELS[0][1:]
    return f"""model, revision = {model!r}, {revision!r}
files = {{}}
for name in ('config.json', 'tokenizer_config.json', 'tokenizer.json'):
    cached = try_to_load_from_cache(model, name, revision=revision)
    path = cached if isinstance(cached, str) else hf_hub_download(model, name, revision=revision)
    files[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
reference = Path(constants.HF_HUB_CACHE, 'models--' + model.replace('/', '--'), 'refs', 'main')
reference.parent.mkdir(parents=True, exist_ok=True)
reference.write_text(revision, encoding='utf-8')
for name, digest in files.items():
    cached = try_to_load_from_cache(model, name)
    if not isinstance(cached, str) or hashlib.sha256(Path(cached).read_bytes()).hexdigest() != digest:
        raise RuntimeError('Contract tokenizer/config cache does not resolve to the pinned snapshot')
os.environ['HF_HUB_OFFLINE'] = '1'
constants.HF_HUB_OFFLINE = True
Path({output!r}, 'contract-model.json').write_text(
    json.dumps({{'model': model, 'revision': revision, 'files': files}}, indent=2) + '\\n', encoding='utf-8')
for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_HUB_TOKEN'):
    os.environ.pop(name, None)
"""


def benchmark_staging_code(output):
    """Stage the public pinned sealed reference for overlap screening, then pin the contract cache and go offline."""
    return f"""
import hashlib, json
from huggingface_hub import constants, hf_hub_download, try_to_load_from_cache
from competition.patchproof.datasets import resolve_dataset_path
resolve_dataset_path({PUBLISHED_SEALED!r})
Path({output!r}).mkdir(parents=True, exist_ok=True)
""" + contract_cache_code(output)


def tokenless_proof_code(output, container):
    """Fail closed unless this container holds no Hub token and starts with an empty Hub cache; record the proof.

    Runs first in its container, before anything can read or fill the cache. Records environment variable names only."""
    return f"""
import json as _json, os as _os, urllib.error as _urlerror, urllib.request as _request
from pathlib import Path as _Path
from huggingface_hub import constants as _constants, get_token as _get_token, whoami as _whoami
def _entries(path):
    path = _Path(path)
    return sorted(item.name for item in path.iterdir()) if path.is_dir() else None
_proof = {{
    'container': {container!r},
    'env_names': sorted(name for name in _os.environ if any(
        word in name.upper() for word in ('HF', 'HUGGING', 'TOKEN', 'SECRET', 'KEY', 'PASSWORD'))),
    'token_variables_set': sorted(name for name in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'HF_HUB_TOKEN', 'HF_API_TOKEN')
        if _os.environ.get(name)),
    'get_token_is_none': _get_token() is None,
    'hf_home': _constants.HF_HOME,
    'hf_home_entries': _entries(_constants.HF_HOME),
    'hub_cache': _constants.HF_HUB_CACHE,
    'hub_cache_entries': _entries(_constants.HF_HUB_CACHE),
    'token_files': sorted(str(path) for path in {{_Path(_constants.HF_TOKEN_PATH), _Path(_constants.HF_STORED_TOKENS_PATH),
        _Path.home() / '.cache/huggingface/token', _Path.home() / '.huggingface/token'}} if path.exists()),
}}
try:
    _whoami()
    _proof['whoami'] = 'succeeded'
except Exception as _error:
    _proof['whoami'] = 'failed: ' + type(_error).__name__
try:
    _request.urlopen('https://huggingface.co/api/whoami-v2', timeout=15)
    _proof['anonymous_whoami_http'] = 200
except _urlerror.HTTPError as _error:
    _proof['anonymous_whoami_http'] = _error.code
_proof['tokenless'] = (
    not _proof['token_variables_set'] and _proof['get_token_is_none'] and not _proof['hf_home_entries']
    and not _proof['hub_cache_entries'] and not _proof['token_files'] and _proof['whoami'].startswith('failed')
    and _proof['anonymous_whoami_http'] == 401
)
_Path({output!r}).mkdir(parents=True, exist_ok=True)
_Path({output!r}, 'tokenless-' + {container!r} + '.json').write_text(_json.dumps(_proof, indent=2) + '\\n', encoding='utf-8')
print('H200_TOKENLESS_PROOF=' + _json.dumps(_proof, sort_keys=True), flush=True)
if not _proof['tokenless']:
    raise RuntimeError('Container is not tokenless with an empty Hub cache; refusing to run')
"""


def cache_revisions_code(output, expected):
    """After the run, record every cached snapshot and fail unless each cached model is exactly its pinned revision."""
    return f"""
import json as _json
from pathlib import Path as _Path
from huggingface_hub import constants as _constants
_snapshots = {{
    folder.name: sorted(item.name for item in (folder / 'snapshots').iterdir())
    for folder in sorted(_Path(_constants.HF_HUB_CACHE).glob('*--*'))
    if (folder / 'snapshots').is_dir()
}}
_models = {{name: revisions for name, revisions in _snapshots.items() if name.startswith('models--')}}
_receipt = {{'hub_cache': _constants.HF_HUB_CACHE, 'snapshots': _snapshots, 'expected_models': {expected!r}}}
_receipt['pinned'] = _models == _receipt['expected_models']
_Path({output!r}, 'cache-revisions.json').write_text(_json.dumps(_receipt, indent=2) + '\\n', encoding='utf-8')
print('H200_CACHE_REVISIONS=' + _json.dumps(_receipt, sort_keys=True), flush=True)
if not _receipt['pinned']:
    raise RuntimeError('Hub cache holds a model snapshot other than the pinned revisions')
"""


def pinned_cache_models(args):
    """The model snapshots a tokenless arm may cache: the contract's base files, plus the served model."""
    expected = {FRESH_MODELS[0][1]: FRESH_MODELS[0][2], args.base_model: args.base_revision}
    return {"models--" + model.replace("/", "--"): [revision] for model, revision in expected.items()}


def fresh_eval_code(block):
    return (
        "import os, sys\nos.chdir('/tmp/halo-source')\nsys.path.insert(0, '/tmp/halo-source')\n"
        "os.environ['PYTHONPATH'] = '/tmp/halo-source'\nos.environ['HALO_IN_CONTAINER'] = '1'\n"
        + f"""
import hashlib, json
from pathlib import Path
from huggingface_hub import constants, hf_hub_download, try_to_load_from_cache
if not Path({FRESH_DATASET!r}).is_file():
    from competition.patchproof.datasets import resolve_dataset_path
    resolve_dataset_path({FRESH_DATASET!r})
"""
        + contract_cache_code(block["output"])
        + "from competition.patchproof.eval_patchproof import main\n"
        + f"raise SystemExit(main({block['eval'][2:]!r}))\n"
    )


def command_plan(args, sha):
    options = workload_options(args)
    try:
        source = read_ref_file(sha, run_eval.EVALUATOR)
    except subprocess.CalledProcessError:
        source = ""
    endpoint = "http://127.0.0.1:8000/v1"
    output = PurePosixPath("/outputs")
    commands = {}
    if "fresh_paired" in args.steps:
        commands["fresh_paired"] = fresh_paired_plan(args, output)
    if "zero_adapter" in args.steps:
        commands["zero_adapter"] = {"hub_id": args.hf_repo, "rank": 8, "load_endpoint": "/v1/load_lora_adapter"}
    if "eval_sweep" in args.steps and args.eval_seeds:
        commands["eval_sweep"] = [
            h200_workload.eval_command(
                {**options, "seed": seed}, endpoint, output / f"eval_sweep/seed-{seed}", 32, parser_source=source
            )
            for seed in args.eval_seeds
        ]
    elif "eval_sweep" in args.steps:
        commands["eval_sweep"] = [
            h200_workload.eval_command(
                options, endpoint, output / f"eval_sweep/concurrency-{n}", n, parser_source=source
            )
            for n in (32, 64)
        ]
    if "adapter_sweep" in args.steps:
        commands["adapter_sweep"] = {}
        dataset, recorded = h200_workload.sweep_dataset(args.sweep_dataset)
        try:
            tasks = sum(bool(line.strip()) for line in read_ref_file(sha, dataset).splitlines())
        except subprocess.CalledProcessError:
            tasks = recorded
        for name in [h200_workload.SWEEP_BASE_NAME, *(adapter.name for adapter in sweep_adapters(args))]:
            served = None if name == h200_workload.SWEEP_BASE_NAME else name
            folder = output / "adapter_sweep" / name
            plan = {
                "eval": h200_workload.eval_command(
                    options,
                    endpoint,
                    folder / "eval",
                    h200_workload.ADAPTER_SWEEP_CONCURRENCY,
                    parser_source=source,
                    served_name=served,
                    advisory=dataset,
                    examples=tasks,
                )
            }
            if "replay" in args.steps:
                plan["replay"] = [
                    h200_workload.replay_command(
                        options,
                        endpoint,
                        h200_workload.REGRESSION_TOTAL,
                        folder / "replay" / "regression.jsonl",
                        served or args.base_model,
                    )
                ]
            plan["eval"][0] = "python"
            for command in plan.get("replay", []):
                command[0] = "python"
            commands["adapter_sweep"][name] = plan
    if "bench" in args.steps:
        commands["bench"] = {}
        for name in [h200_workload.SWEEP_BASE_NAME, *(adapter.name for adapter in sweep_adapters(args))]:
            served = args.base_model if name == h200_workload.SWEEP_BASE_NAME else name
            plan = [
                h200_workload.bench_command(options, endpoint, output / "bench" / name, served, benchmark)
                for benchmark in h200_workload.selected_benchmarks(options)
            ]
            for argv in plan:
                argv[0] = "python"
            commands["bench"][name] = plan
    if "strength" in args.steps:
        work = h200_workload
        folder = output / "strength"
        served = {name: args.base_model if name == work.STRENGTH_BASE else name for name in work.STRENGTH_SCORED}
        rehearsal = {
            name: work.bench_command(
                work.strength_cell_options(
                    options,
                    work.STRENGTH_SEED,
                    {"temperature": 0, "return_token_ids": True},
                    work.STRENGTH_REHEARSAL_TOKENS,
                ),
                endpoint,
                folder / "rehearsal" / name,
                served.get(name, name),
                work.STRENGTH_REHEARSAL,
            )
            for name in ("base", "s001", "sft600")
        }
        rehearsal["merged"] = work.bench_command(
            work.strength_cell_options(
                {**options, "model": STRENGTH_MERGED[0]},
                work.STRENGTH_SEED,
                {"temperature": 0, "return_token_ids": True},
                work.STRENGTH_REHEARSAL_TOKENS,
            ),
            endpoint,
            output / "merged-phase/strength_merged/merged",
            STRENGTH_MERGED[0],
            work.STRENGTH_REHEARSAL,
        )
        commands["strength"] = {
            "merged_server": server_arguments(args.max_model_len, (), *STRENGTH_MERGED, STRENGTH_MERGED[1]),
            "rehearsal": rehearsal,
            "rehearsal_pairs": work.STRENGTH_REHEARSAL_PAIRS,
            "dev": {
                name: work.eval_command(
                    {**options, "seed": work.STRENGTH_DEV_SEED},
                    endpoint,
                    folder / "dev" / name / "eval",
                    32,
                    parser_source=source,
                    served_name=None if name == work.STRENGTH_BASE else name,
                )
                for name in work.STRENGTH_SCORED
            },
            "ifeval": {
                f"{arm}-{seed}/{name}": work.bench_command(
                    work.strength_cell_options(options, seed, generation, work.STRENGTH_MAX_GEN_TOKS),
                    endpoint,
                    folder / "ifeval" / f"{arm}-{seed}" / name,
                    served[name],
                    work.STRENGTH_IFEVAL,
                )
                for arm, seed, name, generation in work.strength_plan()
            },
        }
        for group in ("rehearsal", "dev", "ifeval"):
            for argv in commands["strength"][group].values():
                argv[0] = "python"
    if "gate" in args.steps:
        commands["gate"] = [
            ["python", "-c", h200_workload.GATE_GENERATION, str(output / "gate/gate.jsonl"), str(args.seed)],
            h200_workload.eval_command(
                options, endpoint, output / "gate/eval", 32, gate=output / "gate/gate.jsonl", parser_source=source
            ),
        ]
    if "replay" in args.steps:
        commands["replay"] = [
            h200_workload.replay_command(options, endpoint, n, output / "replay" / name)
            for n, name in ((50, "pilot.jsonl"), (1500, "replay.jsonl"))
        ]
    if "probe_calibrate" in args.steps:
        commands["probe_calibrate"] = [h200_workload.probe_command(options, endpoint, output / "probe_calibrate")]
    for calls in commands.values():
        if isinstance(calls, list):
            for command in calls:
                command[0] = "python"
    return commands


def session_worker(code, archive, volume, output, handoff):
    Path("/inputs").mkdir(exist_ok=True)
    Path("/inputs/source.tar").write_bytes(archive)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN", "")
    with tempfile.TemporaryDirectory() as scratch:
        log_path = Path(scratch, "worker.txt")
        with log_path.open("w") as logs:
            process = subprocess.Popen(
                ["python3", "-u", "-c", code], stdout=logs, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                deadline = time.monotonic() + CPU_SETUP_SECONDS
                next_commit = time.monotonic() + COMMIT_SECONDS
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Evaluator setup did not become ready; no GPU needed")
                    if time.monotonic() >= next_commit:
                        content = log_path.read_text(errors="replace")
                        destination.joinpath("evaluator.txt").write_text(
                            redact(content[: content.rfind("\n") + 1], [token])
                        )
                        try:
                            volume.commit()
                        except Exception as exc:
                            sys.stderr.write(f"Periodic volume commit failed: {type(exc).__name__}\n")
                            sys.stderr.flush()
                        next_commit = time.monotonic() + COMMIT_SECONDS
                    time.sleep(1)
                if process.returncode:
                    raise RuntimeError("Evaluator setup failed")
                if not destination.joinpath("prepared.json").is_file():
                    raise RuntimeError("Evaluator setup did not write prepared.json")
                destination.joinpath("evaluator.txt").write_text(redact(log_path.read_text(errors="replace"), [token]))
                volume.commit()
                handoff.put("ready", partition="ready")
                return process.returncode
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                destination.joinpath("evaluator.txt").write_text(redact(log_path.read_text(errors="replace"), [token]))
                volume.commit()


def paired_session_worker(preflight_code, blocks, eval_codes, archive, volume, messages, output):
    detail = {"status": "running", "confirmatory_status": "requires_analysis", "runs": []}
    started = time.monotonic()
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    try:
        for block, eval_code in zip(blocks, eval_codes, strict=True):
            entry = {key: block[key] for key in ("seed", "role", "model", "revision", "output")}
            entry.update(status="running", infrastructure_retries=[])
            detail["runs"].append(entry)
            write_json(destination / "workload.json", {"fresh_paired": detail})
            outcome = combined_worker(
                preflight_code, block["code"], eval_code, archive, volume, messages, block["output"]
            )
            path = Path(block["output"], "trajectories.jsonl")
            episodes = [
                record
                for line in (path.read_text(encoding="utf-8").splitlines() if path.is_file() else [])
                if line.strip() and (record := json.loads(line)).get("type") == "episode"
            ]
            ids = [record.get("id") for record in episodes]
            complete = (
                len(episodes) == 75
                and all(isinstance(task_id, str) and task_id for task_id in ids)
                and len(set(ids)) == 75
                and all(type(record.get("sample_index")) is int and record["sample_index"] == 0 for record in episodes)
            )
            entry.update(
                status="complete" if complete and outcome["returncode"] in (0, 3) else "incomplete",
                attempts_recorded=len(episodes),
                census_complete=complete,
                returncode=outcome["returncode"],
                infrastructure_retries=[
                    retry for episode in episodes for retry in episode.get("infrastructure_retries", [])
                ],
            )
            if entry["status"] == "incomplete":
                detail["confirmatory_status"] = "INCOMPLETE"
            volume.commit()
            if outcome["returncode"] not in (0, 2, 3):
                detail["status"] = "incomplete"
                return outcome
        detail["status"] = "complete" if all(run["status"] == "complete" for run in detail["runs"]) else "incomplete"
        return {"returncode": 0 if detail["status"] == "complete" else 2, "logs": ""}
    except BaseException:
        detail["status"] = "failed"
        detail["confirmatory_status"] = "INCOMPLETE"
        raise
    finally:
        detail["wall_seconds"] = time.monotonic() - started
        write_json(destination / "workload.json", {"serve": {"status": detail["status"]}, "fresh_paired": detail})
        volume.commit()


def phased_session_worker(preflight_code, phases, archive, volume, messages):
    """Run each phase's server and workload in turn in one container, stopping at the first failed phase."""
    for phase in phases:
        outcome = combined_worker(
            preflight_code, phase["server"], phase["workload"], archive, volume, messages, phase["output"]
        )
        if outcome["returncode"]:
            return outcome
    return outcome


def worker_functions(paired=False, phased=False):
    namespace = {
        "Path": Path,
        "os": os,
        "subprocess": subprocess,
        "tempfile": tempfile,
        "time": time,
        "signal": signal,
        "sys": sys,
        "CPU_SETUP_SECONDS": CPU_SETUP_SECONDS,
        "COMMIT_SECONDS": COMMIT_SECONDS,
        "json": json,
    }
    for function in (redact, session_worker):
        exec(inspect.getsource(function), namespace)
    combined = run_eval.combined_worker_function()
    if paired:
        namespace["combined_worker"] = combined
        for function in (write_json, paired_session_worker):
            exec(inspect.getsource(function), namespace)
        combined = namespace["paired_session_worker"]
    elif phased:
        namespace["combined_worker"] = combined
        exec(inspect.getsource(phased_session_worker), namespace)
        combined = namespace["phased_session_worker"]
    return namespace["session_worker"], combined


def stop_calls(calls):
    errors = []
    for call in reversed(calls):
        try:
            call.cancel(terminate_containers=True)
        except BaseException as exc:
            errors.append(f"{call.object_id}: {type(exc).__name__}")
    return errors


def collect_outputs(volume, prefix, folder):
    for entry in volume.iterdir(prefix, recursive=True):
        if entry.type != modal.volume.FileEntryType.FILE:
            continue
        relative = PurePosixPath(entry.path.lstrip("/")).relative_to(prefix)
        if ".." in relative.parts:
            raise ValueError("Unsafe output path")
        target = folder.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as stream:
            for chunk in volume.read_file(entry.path):
                stream.write(chunk)


def drain_server_logs(log_messages, folder):
    with (folder / "server.txt").open("a", encoding="utf-8") as stream:
        while messages := log_messages.get_many(1000, block=False):
            for message in messages:
                if message["type"] == "server_log":
                    stream.write(message["value"])


def run_modal(args, archive, folder, record):
    rate = record["hourly_compute_usd"]
    require_budget(args.max_usd, rate, start_ceiling(args))
    worker, server = worker_functions(paired="fresh_paired" in args.steps, phased="strength" in args.steps)
    app = modal.App(folder.name)
    volume = modal.Volume.from_name(args.volume, create_if_missing=True, version=2)
    prefix = folder.name
    output = "/outputs/" + prefix
    tokenless = getattr(args, "no_hf_secret", False)
    secret = None if tokenless else modal.Secret.from_name(args.secret, required_keys=["HF_TOKEN"])
    calls = []
    started = time.monotonic()
    record["steps"] = {step: {"status": "pending"} for step in args.steps}
    with modal.Queue.ephemeral() as log_messages, modal.Queue.ephemeral() as handoff:
        common = {
            "serialized": True,
            "include_source": False,
            "timeout": args.timeout_seconds,
            "startup_timeout": STARTUP_SECONDS,
            "max_containers": 1,
            "retries": 0,
            "single_use_containers": True,
            "region": args.region,
            "env": {"NO_PROXY": "*", "HF_HOME": "/tmp/hf", "WANDB_MODE": "disabled"},
        }
        evaluator = app.function(
            name="h200-evaluator",
            image=modal.Image.from_registry(TRAINER_IMAGE).entrypoint([]),
            cpu=(16, 16),
            memory=(32768, 32768),
            volumes={"/outputs": volume},
            secrets=[secret] if secret and "zero_adapter" in args.steps else [],
            **{**common, "timeout": CPU_SETUP_SECONDS},
        )(worker)
        adapter_volumes = {
            f"{ADAPTER_MOUNT}/{name}": modal.Volume.from_name(name).read_only()
            for name in sorted({adapter.volume for adapter in args.volume_adapters})
        }
        serving = app.function(
            name="h200-server",
            image=serving_image(args),
            gpu="H200",
            cpu=(20, 20),
            memory=(114688, 114688),
            volumes={"/outputs": volume, **adapter_volumes},
            secrets=[secret] if secret and ("zero_adapter" in args.steps or hub_secret_needed(args)) else [],
            **common,
        )(server)
        with app.run():
            try:
                cpu_code = workload_code(args, output)
                if tokenless:
                    cpu_code = tokenless_proof_code(output, "cpu-evaluator") + cpu_code
                calls.append(evaluator.spawn(cpu_code, archive, volume, output, handoff))
                record["modal_app_id"] = app.app_id
                record["call_ids"] = [call.object_id for call in calls]
                write_json(folder / "session.json", record)
                ready_deadline = time.monotonic() + STARTUP_SECONDS + CPU_SETUP_SECONDS
                while True:
                    check_cost(started, rate, args.max_usd, args.timeout_seconds)
                    try:
                        handoff.get(timeout=10, partition="ready")
                        break
                    except queue.Empty:
                        try:
                            returncode = calls[0].get(timeout=0)
                        except TimeoutError:
                            pass
                        else:
                            if returncode:
                                raise RuntimeError("Evaluator ended before server launch")
                            try:
                                handoff.get(timeout=1, partition="ready")
                            except queue.Empty:
                                raise RuntimeError("Evaluator ended before server launch without ready") from None
                            break
                    if time.monotonic() >= ready_deadline:
                        raise TimeoutError("Evaluator not ready; no GPU started")
                # Ready is published only after the preparation commit; wait for that CPU container to exit.
                if calls[0].get(timeout=30):
                    raise RuntimeError("Evaluator ended before server launch")
                blocks = fresh_paired_plan(args, output) if "fresh_paired" in args.steps else None
                if blocks:
                    for block in blocks:
                        block["code"] = server_code(
                            args.max_model_len, base_model=block["model"], revision=block["revision"]
                        )
                preflight_code = (
                    (tokenless_proof_code(output, "gpu-server") if tokenless else "")
                    + remote_setup()
                    + f"\nimport json\nprepared = json.loads(Path({output!r}, 'prepared.json').read_text())\n"
                    + (f"Path({output!r}, 'gate/gate.jsonl').read_bytes()\n" if "gate" in args.steps else "")
                    + runtime_preflight_code()
                )
                if "strength" in args.steps:
                    call = serving.spawn(preflight_code, strength_phases(args, output), archive, volume, log_messages)
                else:
                    call = serving.spawn(
                        preflight_code,
                        blocks
                        if blocks
                        else server_code(
                            args.max_model_len,
                            sweep_adapters(args),
                            args.base_model,
                            args.base_revision,
                            args.base_revision,
                        ),
                        [fresh_eval_code(block) for block in blocks] if blocks else gpu_workload_code(args, output),
                        archive,
                        volume,
                        log_messages,
                        output,
                    )
                calls.append(call)
                record["call_ids"] = [call.object_id for call in calls]
                write_json(folder / "session.json", record)
                (folder / "server.txt").touch()
                while True:
                    drain_server_logs(log_messages, folder)
                    record["estimated_spend_usd"] = check_cost(started, rate, args.max_usd, args.timeout_seconds)
                    write_json(folder / "session.json", record)
                    try:
                        remaining = args.timeout_seconds - (time.monotonic() - started)
                        outcome = calls[1].get(timeout=min(POLL_SECONDS, max(1.0, remaining)))
                        if outcome["returncode"] == 2 and "fresh_paired" in args.steps:
                            record["confirmatory_status"] = "INCOMPLETE"
                        elif outcome["returncode"]:
                            raise RuntimeError(f"H200 workload exited {outcome['returncode']}; inspect evaluator.txt")
                        break
                    except TimeoutError:
                        check_cost(started, rate, args.max_usd, args.timeout_seconds)
            finally:
                previous_signals = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
                try:
                    cleanup_started = time.monotonic()
                    record["cleanup_errors"] = stop_calls(calls)
                    record["steps"]["teardown"] = {
                        "status": "failed" if record["cleanup_errors"] else "completed",
                        "wall_seconds": time.monotonic() - cleanup_started,
                    }
                    record["wall_seconds"] = time.monotonic() - started
                    record["estimated_spend_usd"] = rate * record["wall_seconds"] / 3600
                    try:
                        drain_server_logs(log_messages, folder)
                        collect_outputs(volume, prefix, folder)
                    except Exception as exc:
                        record.setdefault("artifact_errors", []).append("download: " + type(exc).__name__)
                    try:
                        workload = folder / "workload.json"
                        if workload.exists():
                            record["steps"].update(json.loads(workload.read_text()))
                        for step in record["steps"].values():
                            if "wall_seconds" in step:
                                step["estimated_compute_usd"] = step["wall_seconds"] * rate / 3600
                    except Exception as exc:
                        record.setdefault("artifact_errors", []).append("summary: " + type(exc).__name__)
                    try:
                        for line in (folder / "server.txt").read_text(encoding="utf-8").splitlines():
                            if line.startswith("H200_VLLM_VERSION="):
                                record["vllm_version"] = line.partition("=")[2]
                    except Exception as exc:
                        record.setdefault("artifact_errors", []).append("server logs: " + type(exc).__name__)
                    write_json(folder / "session.json", record)
                    if record["cleanup_errors"]:
                        raise RuntimeError("Modal cleanup unconfirmed; stop the recorded App")
                finally:
                    for sig, handler in previous_signals.items():
                        signal.signal(sig, handler)


def main(argv=None):
    args = parse_args(argv)
    rate = max(modal_hourly_price("H200", cpu=20, memory_gib=112), modal_hourly_price(None, cpu=16, memory_gib=32))
    estimate = require_budget(args.max_usd, rate, start_ceiling(args))
    sha, archive = load_ref(args.ref)
    errors = preflight(
        sha,
        args.steps,
        max_model_len=args.max_model_len,
        eval_args=args.eval_args,
        seed=args.seed,
        sweep_dataset=args.sweep_dataset,
        benchmark_v2=bool(args.benchmark_arm),
    )
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    folder = REPO / "competition/infra/runs" / f"h200-{stamp}-{sha[:8]}"
    plan = {
        "source_sha": sha,
        "steps": args.steps,
        "images": [SERVER_IMAGE, TRAINER_IMAGE],
        "model": args.base_model,
        "launch_line": judge_launch_line(args),
        "modal_launch_line": "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True PYTHONPATH="
        + run_eval.SERVER_PYTHONPATH
        + " "
        + shlex.join(
            server_arguments(
                args.max_model_len,
                sweep_adapters(args),
                args.base_model,
                args.base_revision,
                args.base_revision,
                "strength" in args.steps,
            )
        ),
        "hourly_compute_usd": rate,
        "estimated_max_compute_usd": estimate,
        "estimated_wall_seconds": expected_seconds(args),
        "estimated_expected_compute_usd": rate * expected_seconds(args) / 3600,
        "volume_adapters": [adapter._asdict() for adapter in args.volume_adapters],
        "hub_adapters": [adapter._asdict() for adapter in args.hub_adapters],
        "bucket_adapters": [adapter._asdict() for adapter in args.bucket_adapters],
        "sweep_dataset": args.sweep_dataset if "adapter_sweep" in args.steps else None,
        "bench": {
            "lm_eval": h200_workload.LM_EVAL_VERSION,
            "benchmarks": h200_workload.selected_benchmarks(workload_options(args)),
            "max_gen_toks": args.bench_max_gen_toks,
            "record_metadata": args.bench_record_metadata,
        }
        if "bench" in args.steps
        else None,
        "max_usd": args.max_usd,
        "timeout_seconds": args.timeout_seconds,
        "source_errors": errors,
        "eval_args": args.eval_args,
        "secret_name": None if args.no_hf_secret else args.secret,
        "tokenless": args.no_hf_secret,
        "hf_repo": args.hf_repo,
        "commands": command_plan(args, sha),
    }
    if args.base_revision is not None:
        plan["base_revision"] = args.base_revision
    if args.benchmark_arm:
        plan["benchmark_v2"] = {
            "arm": args.benchmark_arm,
            "model": args.base_model,
            "revision": args.base_revision,
            "seeds": list(BENCHMARK_V2_SEEDS),
            "archive_sha256": hashlib.sha256(archive).hexdigest(),
            "contract_sha256": FRESH_CONTRACT_SHA256,
        }
    if args.no_hf_secret:
        plan["pinned_cache_models"] = pinned_cache_models(args)
    if "strength" in args.steps:
        plan["strength"] = {
            "merged": {"model": STRENGTH_MERGED[0], "revision": STRENGTH_MERGED[1]},
            "ifeval_cells": len(h200_workload.strength_plan()),
            "dev_runs": len(h200_workload.STRENGTH_SCORED),
            "dev_seed": h200_workload.STRENGTH_DEV_SEED,
            "arms": h200_workload.STRENGTH_ARMS,
            "max_gen_toks": h200_workload.STRENGTH_MAX_GEN_TOKS,
            "request_timeout_seconds": h200_workload.STRENGTH_REQUEST_TIMEOUT_SECONDS,
            "workers": {"dev": h200_workload.STRENGTH_DEV_WORKERS, "ifeval": h200_workload.STRENGTH_IFEVAL_WORKERS},
        }
    for name in ("temperature", "top_p", "thinking_token_budget"):
        value = getattr(args, "bench_" + name)
        if value is not None:
            plan["bench"][name] = value
    if "fresh_paired" in args.steps:
        files = ("h200_session.py", "h200_workload.py", "run_eval.py", "eval_runtime.py", "launcher_runtime.py")
        hashes = {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in files
        }
        plan["fresh_paired"] = {
            "attempts": 600,
            "task_file_sha256": FRESH_DATASET_SHA256,
            "contract_sha256": FRESH_CONTRACT_SHA256,
            "models": [{"role": role, "model": model, "revision": revision} for role, model, revision in FRESH_MODELS],
            "master_seeds": FRESH_SEEDS,
            "seed_stream": "patchproof-task-model-v1",
            "contract_model": {"model": FRESH_MODELS[0][1], "revision": FRESH_MODELS[0][2]},
            "infrastructure_files": hashes,
            "infrastructure_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest(),
            "recovery": {
                "max_retries_per_attempt": FRESH_INFRASTRUCTURE_RETRIES,
                "fault_classes": ["host", "api", "sandbox"],
                "saved_output": "regrade",
                "missing_output": "regenerate_same_seed_stream",
                "receipt_file": "infrastructure-retries.jsonl",
                "receipt_schema": "patchproof-infrastructure-retry-v2",
                "unresolved_status": "INCOMPLETE",
                "unresolved_exit_code": 2,
            },
        }
    if args.dry_run:
        sys.stdout.write(json.dumps(plan, indent=2) + "\n")
        return
    if errors:
        raise ValueError(
            "Selected ref is not ready; commit the environment builder's files first: " + "; ".join(errors)
        )
    folder.mkdir(parents=True)
    (folder / "launch-line.txt").write_text(plan["launch_line"] + "\n", encoding="utf-8")
    previous = signal.getsignal(signal.SIGTERM)

    def interrupted(_signal, _frame):
        raise KeyboardInterrupt("SIGTERM received")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        if args.steps == ["teardown"]:
            plan["steps"] = {"teardown": {"status": "completed", "containers": 0}}
        else:
            run_modal(args, archive, folder, plan)
        outcomes = plan["steps"].values() if isinstance(plan["steps"], dict) else []
        plan["status"] = (
            ("incomplete" if "fresh_paired" in args.steps else "partial")
            if plan.get("artifact_errors") or any(step["status"] not in {"complete", "completed"} for step in outcomes)
            else "completed"
        )
    except BaseException as exc:
        plan.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
        write_json(folder / "session.json", plan)
    sys.stdout.write(str(folder) + "\n")
    if plan["status"] == "incomplete":
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
