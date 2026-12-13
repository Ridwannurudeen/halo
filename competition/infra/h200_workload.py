"""CPU-side workloads for the paired H200 server and evaluator.

The existing generator CLI has no custom family-count option. The headroom
recipe therefore calls its existing generation and validation APIs in a child
process, then uses the evaluator's documented whole-set mode.
"""

import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# Held-out dev split for picking a checkpoint. Never point a selection sweep at the sealed set.
ADVISORY_DATASET = "competition/patchproof/data/advisory.jsonl"
ADVISORY_TASKS = 55
# The train PQ tasks were never sealed; they check that a checkpoint still earns PQ signal before GRPO.
TRAIN_PQ_DATASET = "competition/patchproof/data/train-pq.jsonl"
TRAIN_PQ_TASKS = 30
# The only datasets a sweep may score. Sealed and headroom are deliberately absent.
SWEEP_DATASETS = {
    "advisory": (ADVISORY_DATASET, ADVISORY_TASKS),
    "train-pq": (TRAIN_PQ_DATASET, TRAIN_PQ_TASKS),
    # Fresh sql_injection items (seed 20270301), checking the gate's sql_injection drop with more samples.
    "diag-sqli": ("competition/patchproof/data/diag-sqli.jsonl", 48),
    # The pre-declared fix plan's confirm set (seed 20270302) and the rollout harvest for the fix (seed 20270501).
    "confirm-sqli": ("competition/patchproof/data/confirm-sqli.jsonl", 48),
    "harvest-protected": ("competition/patchproof/data/harvest-protected.jsonl", 130),
}
DEFAULT_SWEEP_DATASET = "advisory"
# General-regression slice: build_replay.py at its default seed and oversample draws about 150 prompts
# (1.5 x 100 kept rows) from the replay sources, the same prompts for every model.
REGRESSION_TOTAL = 100
ADAPTER_SWEEP_CONCURRENCY = 32
SWEEP_BASE_NAME = "base"
# Public benchmarks scored by the bench step through lm-evaluation-harness (pinned, verified on PyPI).
LM_EVAL_VERSION = "0.4.13"
BENCH_CONCURRENCY = 32
# gpt-oss reasons before it answers; 8192 tokens leaves room so a long chain of thought is not cut off.
BENCH_MAX_GEN_TOKS = 8192
BENCH_REQUEST_TIMEOUT_SECONDS = 900
# (name, lm-eval task, --limit, apply few-shot examples as chat turns). Limits are fixed, so every model sees the
# same first-N documents; --limit applies per task, so mmlu_pro's limit is per subject.
BENCHMARKS = (
    # ifeval: 541 prompts of verifiable instructions; 200 keeps the standard error of the strict score near 3 points.
    ("ifeval", "ifeval", 200, False),
    # Chain-of-thought grade-school maths with the llama chat prompt (8 shots as turns, "The final answer is N").
    ("gsm8k", "gsm8k_cot_llama", 250, True),
    # MMLU-Pro (10-way, CoT, "answer is (X)") over its 14 subjects; 15 per subject is 210 questions. The
    # MMLU generative variant stops at the first newline, which would cut a reasoning model off, so it is not used.
    ("mmlu_pro", "mmlu_pro", 15, True),
)
# Generation settings bench_command forwards when a run sets them; absent names are omitted from the request.
BENCH_GENERATION_NAMES = ("top_p", "thinking_token_budget", "top_k", "min_p", "repetition_penalty", "return_token_ids")
# The pre-declared IFEval diagnostic, amended: one session of base, SFT600, its strength copies and checkpoints.
STRENGTH_BASE = "base"
STRENGTH_SFT = "sft600"
STRENGTH_SCORED = ("base", "sft600", "s100", "s085", "s070", "s050", "ck100", "ck200", "ck300", "ck400", "ck500")
STRENGTH_IFEVAL = ("ifeval", "ifeval", 200, False)
STRENGTH_MAX_GEN_TOKS = 16384
STRENGTH_SEED = 20270401
STRENGTH_DEV_SEED = 20270101
STRENGTH_ARMS = {
    "A": ({"temperature": 0}, (20270401,)),
    "B": ({"temperature": 0, "top_p": 1.0, "thinking_token_budget": 8192}, (20270401,)),
    "C": ({"temperature": 1.0, "top_p": 1.0, "thinking_token_budget": 8192}, (20270401, 20270402, 20270403)),
    "D": (
        {"temperature": 0.7, "top_p": 0.95, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0},
        (20270401, 20270402, 20270403),
    ),
}
# Base and SFT600 run every arm; strength copies and checkpoints run A and D only.
STRENGTH_FULL_MODELS = ("base", "sft600")
# Rehearsal: greedy, at most 512 tokens, prompts 1-20; reproduces = identical first 64 token ids on 18 of 20.
STRENGTH_REHEARSAL = ("ifeval", "ifeval", 20, False)
STRENGTH_REHEARSAL_TOKENS = 512
STRENGTH_PREFIX_TOKENS = 64
STRENGTH_REPRODUCED = 18
STRENGTH_REHEARSAL_PAIRS = (("merged", "sft600"), ("base", "s001"))
STRENGTH_IDENTICAL_COPY = ("s100", "sft600")
STRENGTH_ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json", "training_provenance.json")
# Judged dev runs go first, two at a time and without IFEval load, so CPU-bound fresh-item validation and request
# deadlines see similar load for every model; IFEval cells then run six at a time, 32 requests each.
STRENGTH_DEV_WORKERS = 2
STRENGTH_IFEVAL_WORKERS = 6
STRENGTH_REQUEST_TIMEOUT_SECONDS = 1800


def write_json(path: Path, value: object) -> None:
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    token = os.environ.get("HF_TOKEN")
    if token:
        text = text.replace(token, "[REDACTED]")
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def request_json(url: str, payload: dict | None = None, *, allow_text: bool = False) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        body = response.read().decode()
    if allow_text:
        return {"response": body}
    return json.loads(body)


def wait_for_health(base_url: str, output: Path) -> dict:
    started = time.monotonic()
    detail = {"status": "running"}
    write_json(output / "workload.json", {"serve": detail})
    try:
        while True:
            try:
                with urllib.request.urlopen(
                    base_url.rstrip("/").removesuffix("/v1") + "/health", timeout=5
                ) as response:
                    if response.status == 200:
                        break
            except OSError as exc:
                detail["last_health_error"] = type(exc).__name__
            if time.monotonic() - started >= 600:
                raise TimeoutError("vLLM did not become healthy within 600 seconds")
            time.sleep(2)
        models = request_json(base_url.rstrip("/") + "/models")
        detail.update(status="complete", models=[entry["id"] for entry in models["data"]])
    except BaseException as exc:
        detail.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        detail["wall_seconds"] = time.monotonic() - started
        write_json(output / "workload.json", {"serve": detail})
    return detail


def command(argv: list[str], output: Path, *, allow_short: bool = False, allow_degraded: bool = False) -> str:
    write_json(output.with_suffix(".command.json"), argv)
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in {"HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"}
    }
    environment["PYTHONUNBUFFERED"] = "1"
    with (
        output.open("w", encoding="utf-8") as stdout_file,
        output.with_suffix(".stderr.txt").open("w", encoding="utf-8") as stderr_file,
    ):
        result = subprocess.run(argv, stdout=stdout_file, stderr=stderr_file, env=environment, check=False)
    stdout = output.read_text(encoding="utf-8")
    if result.returncode and not (
        (allow_short and result.returncode == 1) or (allow_degraded and result.returncode == 3)
    ):
        raise RuntimeError(f"{Path(argv[1]).name} exited {result.returncode}; see {output.name}")
    return stdout


def replay_summary(stdout: str) -> dict:
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", stdout):
        try:
            value, _ = decoder.raw_decode(stdout[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and {"rows", "sources", "short"} <= value.keys():
            return value
    raise ValueError("Replay did not emit its summary JSON")


def sweep_dataset(name: str) -> tuple[str, int]:
    """Path and recorded task count of a sweep dataset; any other name, sealed and headroom included, is refused."""
    if name not in SWEEP_DATASETS:
        raise ValueError(f"Sweep dataset must be one of {sorted(SWEEP_DATASETS)}, not {name!r}")
    return SWEEP_DATASETS[name]


def dataset_rows(path: str, default: int) -> int:
    """Row count of a JSONL eval set, or the recorded count when the file is not at hand."""
    try:
        with open(path, encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return default


def regression_scores(summary: dict) -> dict:
    """Pass rates of one build_replay summary, scored as replay scores: a kept or over-quota row passed its check."""
    sources = {}
    for name, stats in sorted(summary["sources"].items()):
        candidates = stats.get("candidates", 0)
        passed = stats.get("kept", 0) + stats.get("over_quota", 0)
        sources[name] = {
            "candidates": candidates,
            "passed": passed,
            "pass_rate": passed / candidates if candidates else None,
        }
    candidates = sum(entry["candidates"] for entry in sources.values())
    passed = sum(entry["passed"] for entry in sources.values())
    return {
        "candidates": candidates,
        "passed": passed,
        "pass_rate": passed / candidates if candidates else None,
        "sources": sources,
    }


def replay_continue(summary: dict) -> tuple[bool, float]:
    candidates = sum(stats["candidates"] for stats in summary["sources"].values())
    bad = sum(
        stats.get(reason, 0)
        for stats in summary["sources"].values()
        for reason in ("reasoning_shape", "text_after_call", "unparsed_call")
    )
    fraction = bad / candidates if candidates else 1.0
    return summary["rows"] > 0 and fraction < 0.3, fraction


def generation_counter(base_url: str) -> float:
    root = base_url.rstrip("/").removesuffix("/v1")
    with urllib.request.urlopen(root + "/metrics", timeout=30) as response:
        metrics = response.read().decode()
    values = [
        float(match.group(1))
        for match in re.finditer(
            r"^vllm:generation_tokens_total(?:\{[^\n]*\})?\s+([0-9.eE+\-]+)(?:\s|$)", metrics, re.MULTILINE
        )
    ]
    if not values:
        raise ValueError("vLLM metrics did not expose generation_tokens_total")
    return sum(values)


def evaluation_metrics(folder: Path, elapsed: float, tokens: float, dataset: Path | None = None) -> dict:
    summaries = list(folder.glob("summary-seed*.json"))
    if len(summaries) != 1:
        raise ValueError("Evaluator must write exactly one summary")
    summary = json.loads(summaries[0].read_text())
    episodes = [
        record
        for line in (folder / "trajectories.jsonl").read_text().splitlines()
        if line.strip() and (record := json.loads(line)).get("type") == "episode"
    ]
    completion = sorted(
        record["stats"]["completion_tokens"]
        for record in episodes
        if (record.get("stats") or {}).get("completion_tokens") is not None
    )
    result = {
        "wall_seconds": elapsed,
        "tokens_per_second": tokens / elapsed if elapsed > 0 else None,
        "seconds_per_episode": elapsed / len(episodes) if episodes else None,
        "completion_tokens": {
            "mean": sum(completion) / len(completion) if completion else None,
            **{
                f"p{p}": completion[max(0, math.ceil(len(completion) * p / 100) - 1)] if completion else None
                for p in (50, 90, 99)
            },
        },
        "episodes_cut_by_deadline": sum(bool((record.get("stats") or {}).get("deadline_cut")) for record in episodes),
        "episodes_missing_token_count": len(episodes) - len(completion),
        "exploitfix@1": summary["exploitfix@1"],
        "pq_ready@1": summary["pq_ready@1"],
        "judged_subset": summary["judged_subset"],
    }
    result["waves"] = []
    for wave in (summary.get("judged_subset") or {}).get("waves", []):
        wave_folder = folder / "waves" / f"wave-{wave['wave']:02d}"
        trajectories = wave_folder / "trajectories.jsonl"
        if not trajectories.is_file():
            trajectories = wave_folder / "trajectories.partial.jsonl"
        count = 0
        if wave.get("status") != "failed" and trajectories.is_file():
            count = sum(
                json.loads(line).get("type") == "episode"
                for line in trajectories.read_text().splitlines(keepends=True)
                if line.strip() and line.endswith("\n")
            )
        result["waves"].append(
            {
                "wave": wave["wave"],
                "episodes": count,
                "seconds_per_episode": wave["seconds"] / count if count else None,
            }
        )
    if dataset:
        families = {
            row["task_id"]: row["family"]
            for line in dataset.read_text().splitlines()
            if line.strip()
            for row in [json.loads(line)]
        }
        rates = {family: {"passed": 0, "total": 0} for family in sorted(set(families.values()))}
        for record in episodes:
            if record.get("generation_error"):
                continue
            info = record.get("info") or {}
            family = rates.setdefault(families[str(record["id"])], {"passed": 0, "total": 0})
            family["total"] += 1
            metric = record.get("group") or info.get("metric")
            family["passed"] += info.get("pq_ready" if metric == "pq" else "exploitfix") or 0
        for family in rates.values():
            family["pass_rate"] = family["passed"] / family["total"] if family["total"] else None
        result["families"] = rates
    return result


def eval_command(
    options: dict,
    base_url: str,
    folder: Path,
    concurrency: int,
    *,
    gate: Path | None = None,
    parser_source: str | None = None,
    served_name: str | None = None,
    advisory: str | None = None,
    examples: int | None = None,
) -> list[str]:
    argv = [
        sys.executable,
        "competition/patchproof/eval_patchproof.py",
        "--model",
        options["model"],
    ]
    if served_name:
        # The evaluator keeps --model as the base id and scores the LoRA the endpoint serves under this name.
        argv += ["--served_name", served_name]
    argv += [
        "--base_url",
        base_url,
        "--output_dir",
        str(folder),
        "--seed",
        str(options["seed"]),
    ]
    if gate:
        argv += ["--full", "--dataset", str(gate), "--num_examples", "408", "--num_samples", "1", "--max_turns", "20"]
    tasks = ADVISORY_TASKS if examples is None else examples
    if advisory:
        # Whole-set mode: judged mode would regenerate fresh items from the seed and ignore --dataset.
        samples = str(options.get("sweep_samples", 1))
        argv += ["--full", "--dataset", advisory, "--num_examples", str(tasks), "--num_samples", samples]
    extras = list(options.get("eval_args", [])) if not (gate or advisory) else []
    # Read the archived parser rather than assuming the concurrent builder's interface has landed.
    if parser_source is None:
        parser_source = Path("competition/patchproof/eval_patchproof.py").read_text(encoding="utf-8")
    if re.search(r"add_argument\([\s]*['\"]--concurrency['\"]", parser_source):
        argv += ["--concurrency", str(concurrency)]
        return argv + extras
    argv += ["--wave_size", "408" if gate else str(tasks) if advisory else "152"]
    if "--extra" in extras:
        index = extras.index("--extra")
        return argv + extras[:index] + ["--extra", "--max_workers", str(concurrency)] + extras[index + 1 :]
    return argv + extras + ["--extra", "--max_workers", str(concurrency)]


def prepare_zero_adapter(options: dict, output: Path) -> dict:
    torch = importlib.import_module("torch")
    hub = importlib.import_module("huggingface_hub")
    safetensors = importlib.import_module("safetensors.torch")

    token = os.environ["HF_TOKEN"]
    api = hub.HfApi(token=token)
    repo = options["hf_repo"]
    api.create_repo(repo, private=True, exist_ok=True)
    if not api.model_info(repo).private:
        raise ValueError("Zero-adapter destination must be private")
    config = json.loads(Path(hub.hf_hub_download(options["model"], "config.json", token=token)).read_text())
    if config["model_type"] != "gpt_oss":
        raise ValueError("Zero adapter supports the verified GPT-OSS attention layout only")
    hidden = config["hidden_size"]
    head_dim = config["head_dim"]
    adapter = output / "adapter"
    adapter.mkdir()
    weights = {}
    generator = torch.Generator(device="cpu").manual_seed(options["seed"])
    for layer in range(config["num_hidden_layers"]):
        for module, heads in (("q_proj", config["num_attention_heads"]), ("v_proj", config["num_key_value_heads"])):
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{module}"
            weights[prefix + ".lora_A.weight"] = (
                torch.randn(8, hidden, generator=generator, dtype=torch.float32) * 0.01
            )
            weights[prefix + ".lora_B.weight"] = torch.zeros(heads * head_dim, 8, dtype=torch.float32)
    safetensors.save_file(weights, str(adapter / "adapter_model.safetensors"))
    write_json(
        adapter / "adapter_config.json",
        {
            "base_model_name_or_path": options["model"],
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": 8,
            "lora_alpha": 8,
            "lora_dropout": 0.0,
            "bias": "none",
            "inference_mode": True,
            "target_modules": ["q_proj", "v_proj"],
        },
    )
    write_json(adapter / "training_provenance.json", {"reset_sinks": False, "gpt_oss_attention_sinks": "live"})
    api.upload_folder(repo_id=repo, folder_path=adapter, commit_message="Add zero rank-8 adapter")
    if not api.model_info(repo).private:
        raise ValueError("Zero-adapter destination is no longer private")
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN"):
        os.environ.pop(name, None)
    detail = {"hub_id": repo, "rank": 8, "zero_b_matrices": True}
    write_json(output / "prepared.json", detail)
    return detail


def zero_adapter(options: dict, base_url: str, output: Path) -> dict:
    detail = json.loads((output / "prepared.json").read_text())
    root = base_url.rstrip("/").removesuffix("/v1")
    request_json(root + "/v1/load_lora_adapter", {"lora_name": "zero", "lora_path": detail["hub_id"]}, allow_text=True)
    response = request_json(
        base_url.rstrip("/") + "/chat/completions",
        {
            "model": "zero",
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "max_tokens": 1024,
        },
    )
    choices = response.get("choices")
    if (
        not choices
        or not (choices[0].get("message", {}).get("content") or "").strip()
        or choices[0].get("finish_reason") in {"length", "abort"}
    ):
        raise ValueError("Zero adapter did not answer a request")
    write_json(output / "response.json", response)
    return {**detail, "answered": True}


GATE_GENERATION = """
import json, sys
from collections import defaultdict
from pathlib import Path
from competition.patchproof.generate import build_and_split, validate_all, interleave_by_family
from competition.patchproof.generator import ALL_CLASSES
from competition.patchproof.tasks import dataset_row, write_dataset
plan = {family: {'count': 26} for family in ALL_CLASSES}
splits = build_and_split(plan, seed=int(sys.argv[2]))
tasks = [task for group in splits.values() for task in group]
kept, validation = validate_all(tasks, jobs=16, backend='bubblewrap')
retry = [task for task in tasks if task['task_id'] in validation['dropped_tasks']]
if retry:
    recovered, retry_validation = validate_all(retry, jobs=16, backend='bubblewrap')
    kept += recovered
    validation['retry'] = retry_validation
by_family = defaultdict(list)
for task in sorted(kept, key=lambda task: task['task_id']):
    by_family[task['family']].append(task)
Path(sys.argv[1]).with_suffix('.validation.json').write_text(json.dumps(validation, indent=2))
if len(by_family) != 17 or any(len(by_family[family]) < 24 for family in ALL_CLASSES):
    raise SystemExit('Headroom generation must validate 24 items in each of 17 families')
selected = [task for family in ALL_CLASSES for task in by_family[family][:24]]
write_dataset([dataset_row(task) for task in interleave_by_family(selected)], sys.argv[1])
"""


SANDBOX_PROBE = """
from halo.environments.sandbox.bubblewrap import BubblewrapSandbox
from competition.patchproof.grader import run_case
agent = BubblewrapSandbox().run("print('agent sandbox ready')", timeout=10)
if not agent.ok or agent.stdout.strip() != 'agent sandbox ready':
    raise RuntimeError(f'Agent bubblewrap probe failed: {agent}')
source = "def probe():\\n    return 7\\n"
grader = run_case({'allowed_imports': [], 'vulnerable_source': source}, source,
                  'assert service.probe() == 7', timeout=10, backend='bubblewrap')
if grader['status'] != 'passed':
    raise RuntimeError(f'Grader bubblewrap probe failed: {grader}')
"""


def prepare_workload(options: dict, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    prepared = {}
    # Refuse an unknown dataset name (sealed, headroom) before any command runs.
    sweep_path = (
        sweep_dataset(options.get("sweep_dataset", DEFAULT_SWEEP_DATASET))[0]
        if "adapter_sweep" in options["steps"]
        else None
    )
    if {"eval_sweep", "adapter_sweep", "gate", "strength"} & set(options["steps"]):
        command([sys.executable, "-c", SANDBOX_PROBE], output / "sandbox-probe.stdout.txt")
        prepared["sandbox"] = "complete"
    if sweep_path and not Path(sweep_path).is_file():
        raise FileNotFoundError("Sweep dataset is missing from the source archive: " + sweep_path)
    if "zero_adapter" in options["steps"]:
        folder = output / "zero_adapter"
        folder.mkdir(exist_ok=True)
        prepared["zero_adapter"] = prepare_zero_adapter(options, folder)
    if "gate" in options["steps"]:
        folder = output / "gate"
        folder.mkdir(exist_ok=True)
        command(
            [sys.executable, "-c", GATE_GENERATION, str(folder / "gate.jsonl"), str(options["seed"])],
            folder / "generate.stdout.txt",
        )
        prepared["gate"] = str(folder / "gate.jsonl")
    write_json(output / "prepared.json", prepared)
    return prepared


def replay_command(options: dict, base_url: str, total: int, target: Path, model: str | None = None) -> list[str]:
    return [
        sys.executable,
        "competition/patchproof/build_replay.py",
        "--model",
        model or options["model"],
        "--base_url",
        base_url,
        "--total",
        str(total),
        "--output",
        str(target),
    ]


def probe_command(options: dict, base_url: str, folder: Path) -> list[str]:
    return [
        sys.executable,
        "competition/patchproof/regression_probe.py",
        "--calibrate",
        "--base_model",
        options["model"],
        "--candidate_model",
        "zero",
        "--base_url",
        base_url,
        "--calibration",
        str(folder / "noise-band.json"),
        "--output_dir",
        str(folder),
    ]


def run_replay(options: dict, base_url: str, folder: Path, detail: dict, model: str | None = None) -> None:
    for total in (50, 1500):
        target = folder / ("pilot.jsonl" if total == 50 else "replay.jsonl")
        stdout = command(
            replay_command(options, base_url, total, target, model),
            folder / f"replay-{total}.stdout.txt",
            allow_short=True,
        )
        summary = replay_summary(stdout)
        write_json(folder / f"replay-{total}.summary.json", summary)
        detail[str(total)] = summary
        proceed, fraction = replay_continue(summary)
        detail["parser_drop_fraction"] = fraction
        if total == 50 and not proceed:
            (folder / "replay.jsonl").write_bytes(target.read_bytes())
            write_json(folder / "replay.summary.json", summary)
            detail.update(status="stopped", reason="Pilot kept no rows or parser drops reached 30%")
            break
        if total == 1500:
            write_json(folder / "replay.summary.json", summary)
        if total == 1500 and summary["short"]:
            detail.update(status="partial", reason="Replay sources did not fill their quotas")


def run_regression_slice(options: dict, base_url: str, folder: Path, detail: dict, model: str) -> None:
    """Answer the same ~150 replay prompts as one model and record its per-source pass rates."""
    stdout = command(
        replay_command(options, base_url, REGRESSION_TOTAL, folder / "regression.jsonl", model),
        folder / "regression.stdout.txt",
        # A source short of its quota is a finding here (the model failed checks), not an incomplete run.
        allow_short=True,
    )
    summary = replay_summary(stdout)
    write_json(folder / "regression.summary.json", summary)
    proceed, fraction = replay_continue(summary)
    detail.update(regression_scores(summary))
    detail["parser_drop_fraction"] = fraction
    detail["status"] = "complete" if proceed else "stopped"
    if not proceed:
        detail["reason"] = "Slice kept no rows or parser drops reached 30%"


def _cell(value: object, digits: int = 4) -> str:
    if isinstance(value, bool) or value is None:
        return "n/a"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def comparison_table(models: dict, dataset: str = DEFAULT_SWEEP_DATASET, tasks: int | None = None) -> str:
    path, recorded = sweep_dataset(dataset)
    base = models.get(SWEEP_BASE_NAME, {}).get("exploitfix@1")
    regressions = {name: entry["regression"] for name, entry in models.items() if entry.get("regression")}
    sources = sorted({source for scores in regressions.values() for source in scores.get("sources", {})})
    base_pass = regressions.get(SWEEP_BASE_NAME, {}).get("pass_rate")
    header = "| model | ExploitFix@1 | delta vs base | PQ-Ready@1 | mean completion tokens | wall seconds |"
    if regressions:
        header += " regression pass | delta vs base |" + "".join(f" {source} |" for source in sources)
    lines = [
        f"Sweep dataset: {dataset} ({recorded if tasks is None else tasks} tasks, {path}), "
        f"concurrency {ADAPTER_SWEEP_CONCURRENCY}",
        "",
        header,
        "|" + "---|" * (header.count("|") - 1),
    ]
    for name, entry in models.items():
        score = entry.get("exploitfix@1")
        numeric = all(isinstance(value, int | float) and not isinstance(value, bool) for value in (score, base))
        delta = f"{score - base:+.4f}" if numeric else "n/a"
        line = (
            f"| {name} | {_cell(score)} | {delta} | {_cell(entry.get('pq_ready@1'))} | "
            f"{_cell(entry.get('mean_completion_tokens'), 1)} | {_cell(entry.get('wall_seconds'), 1)} |"
        )
        if regressions:
            scores = regressions.get(name, {})
            rate = scores.get("pass_rate")
            both = all(isinstance(value, int | float) and not isinstance(value, bool) for value in (rate, base_pass))
            line += f" {_cell(rate)} | {f'{rate - base_pass:+.4f}' if both else 'n/a'} |"
            for source in sources:
                line += f" {_cell(scores.get('sources', {}).get(source, {}).get('pass_rate'))} |"
        lines.append(line)
    return "\n".join(lines) + "\n"


def run_adapter_sweep(options: dict, base_url: str, folder: Path, detail: dict, save) -> None:
    """Score the base, then every volume adapter by its served name, on one allowed dataset (never sealed)."""
    dataset, recorded = sweep_dataset(options.get("sweep_dataset", DEFAULT_SWEEP_DATASET))
    tasks = dataset_rows(dataset, recorded)
    detail["dataset_name"] = options.get("sweep_dataset", DEFAULT_SWEEP_DATASET)
    detail["dataset"] = dataset
    detail["tasks"] = tasks
    detail["models"] = {}
    replay_incomplete = False
    for name in [SWEEP_BASE_NAME, *options.get("adapters", [])]:
        served = None if name == SWEEP_BASE_NAME else name
        run = folder / name
        run.mkdir(parents=True, exist_ok=True)
        entry = detail["models"][name] = {"status": "running", "served_name": served or options["model"]}
        save()
        before = generation_counter(base_url)
        clock = time.monotonic()
        try:
            command(
                eval_command(
                    options,
                    base_url,
                    run / "eval",
                    ADAPTER_SWEEP_CONCURRENCY,
                    served_name=served,
                    advisory=dataset,
                    examples=tasks,
                ),
                run / "eval.stdout.txt",
            )
            metrics = evaluation_metrics(run / "eval", time.monotonic() - clock, generation_counter(base_url) - before)
            entry.update(
                {
                    "exploitfix@1": metrics["exploitfix@1"],
                    "pq_ready@1": metrics["pq_ready@1"],
                    "mean_completion_tokens": metrics["completion_tokens"]["mean"],
                    "wall_seconds": metrics["wall_seconds"],
                    "metrics": metrics,
                }
            )
            if "replay" in options["steps"]:
                replay_folder = run / "replay"
                replay_folder.mkdir(exist_ok=True)
                entry["replay"] = {}
                run_regression_slice(options, base_url, replay_folder, entry["replay"], served or options["model"])
                entry["regression"] = {key: value for key, value in entry["replay"].items() if key != "status"}
                replay_incomplete |= entry["replay"].get("status") == "stopped"
            entry["status"] = "complete"
        except BaseException as error:
            entry.update(status="failed", error=type(error).__name__)
            raise
        finally:
            save()
    (folder / "comparison.md").write_text(
        comparison_table(detail["models"], detail["dataset_name"], tasks), encoding="utf-8"
    )
    detail["comparison"] = "adapter_sweep/comparison.md"
    detail["status"] = "partial" if replay_incomplete else "complete"


class BenchResponseRecorder:
    """Forward benchmark requests unchanged and durably record successful OpenAI response objects."""

    def __init__(self, base_url: str, folder: Path, timeout: float = BENCH_REQUEST_TIMEOUT_SECONDS):
        self.upstream = base_url.rstrip("/") + "/chat/completions"
        self.folder = folder
        self.timeout = timeout
        self.lock = threading.Lock()
        self.errors = []

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        artifact = self.folder / "raw-responses.jsonl"
        artifact.open("x", encoding="utf-8").close()
        recorder = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_error(404)
                    return
                body = self.rfile.read(int(self.headers["Content-Length"]))
                request = urllib.request.Request(
                    recorder.upstream,
                    data=body,
                    headers={
                        name: value
                        for name, value in self.headers.items()
                        if name.lower() in {"content-type", "authorization"}
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(request, timeout=recorder.timeout) as response:
                        status, response_body = response.status, response.read()
                        content_type = response.headers.get("Content-Type", "application/json")
                except urllib.error.HTTPError as error:
                    status, response_body = error.code, error.read()
                    content_type = error.headers.get("Content-Type", "application/json")
                    error.close()
                except OSError:
                    self.send_error(502, "Upstream benchmark request failed")
                    return
                if 200 <= status < 300:
                    try:
                        record = {"request": json.loads(body), "response": json.loads(response_body)}
                        with recorder.lock, artifact.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    except (OSError, ValueError) as error:
                        with recorder.lock:
                            recorder.errors.append(type(error).__name__)
                        self.send_error(502, "Benchmark metadata capture failed")
                        return
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(response_body)))
                self.end_headers()
                self.wfile.write(response_body)

            def log_message(self, *args):
                return

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = False
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        if self.errors:
            write_json(self.folder / "capture-errors.json", self.errors)
            if exc_type is None:
                raise ValueError("Benchmark response capture failed; see capture-errors.json")


def selected_benchmarks(options: dict) -> tuple:
    available = {benchmark[0]: benchmark for benchmark in BENCHMARKS}
    return tuple(available[name] for name in options.get("bench_tasks", available))


def bench_generation_metadata(folder: Path, generation_kwargs: dict | None = None) -> dict:
    """Align each raw completion to exactly one saved lm-eval sample, raising on incomplete or ambiguous evidence."""
    responses = {}
    for line_number, line in enumerate((folder / "raw-responses.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        record = json.loads(line)
        request, response = record["request"], record["response"]
        if any(request.get(name) != value for name, value in (generation_kwargs or {}).items()):
            raise ValueError("Benchmark request differs from the diagnostic generation settings")
        choices = response.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or choices[0].get("index") != 0:
            raise ValueError("Benchmark metadata requires exactly one completion choice at index zero")
        choice = choices[0]
        if choice.get("finish_reason") not in {
            "stop",
            "length",
            "content_filter",
            "tool_calls",
            "function_call",
            "abort",
        }:
            raise ValueError("Benchmark completion has a missing or unsupported finish_reason")
        content = choice.get("message", {}).get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("Benchmark completion content must be text or null")
        key = json.dumps(request["messages"], sort_keys=True, ensure_ascii=False, allow_nan=False)
        if key in responses:
            raise ValueError("Benchmark responses contain duplicate prompt identities")
        responses[key] = (line_number, request, choice)
    samples = []
    seen = set()
    sample_files = sorted(folder.rglob("samples_*.jsonl"))
    if not sample_files:
        raise ValueError("Benchmark metadata requires lm-eval sample logs")
    for sample_file in sample_files:
        for line_number, line in enumerate(sample_file.read_text(encoding="utf-8").splitlines(), 1):
            sample = json.loads(line)
            arguments = sample["arguments"]
            if set(arguments) != {"gen_args_0"}:
                raise ValueError("Benchmark metadata requires one generation request per sample")
            prompt = arguments["gen_args_0"]["arg_0"]
            if not isinstance(prompt, list) or len(prompt) != 1 or not isinstance(prompt[0], str):
                raise ValueError("Benchmark sample does not contain one serialized chat prompt")
            key = json.dumps(json.loads(prompt[0]), sort_keys=True, ensure_ascii=False, allow_nan=False)
            if key in seen or key not in responses:
                raise ValueError("Benchmark sample has a duplicate or unmatched prompt identity")
            seen.add(key)
            response_line, request, choice = responses[key]
            content = choice["message"]["content"]
            if sample["resps"] != [[content if content is not None else ""]]:
                raise ValueError("Benchmark sample answer differs from its raw API response")
            samples.append(
                {
                    "sample_file": sample_file.relative_to(folder).as_posix(),
                    "sample_line": line_number,
                    "doc_id": sample["doc_id"],
                    "doc_hash": sample["doc_hash"],
                    "prompt_hash": sample["prompt_hash"],
                    "response_line": response_line,
                    "model": request["model"],
                    "seed": request["seed"],
                    "max_tokens": request["max_tokens"],
                    **{
                        name: request[name]
                        for name in ("temperature", *BENCH_GENERATION_NAMES)
                        if generation_kwargs and name in request and name != "return_token_ids"
                    },
                    "finish_reason": choice["finish_reason"],
                    "length_cutoff": choice["finish_reason"] == "length",
                    "empty_answer": not (content or "").strip(),
                }
            )
    if not samples or len(samples) != len(responses):
        raise ValueError("Benchmark sample and response counts differ or are empty")
    write_json(folder / "generation-metadata.json", samples)
    return {
        "prompts": len(samples),
        "empty_answers": sum(sample["empty_answer"] for sample in samples),
        "length_cutoffs": sum(sample["length_cutoff"] for sample in samples),
        "raw_responses": "raw-responses.jsonl",
        "samples": "generation-metadata.json",
    }


def bench_command(options: dict, base_url: str, folder: Path, served: str, benchmark: tuple) -> list[str]:
    """One lm-evaluation-harness run of one benchmark against the local chat-completions endpoint."""
    name, task, limit, multiturn = benchmark
    model_args = ",".join(
        [
            f"model={served}",
            f"base_url={base_url.rstrip('/')}/chat/completions",
            f"num_concurrent={BENCH_CONCURRENCY}",
            "max_retries=3",
            # The served name of a LoRA is not a Hub id, so no tokenizer is loaded; the server applies the template.
            "tokenizer_backend=None",
            "tokenized_requests=False",
            f"timeout={options.get('bench_request_timeout', BENCH_REQUEST_TIMEOUT_SECONDS)}",
            f"seed={options['seed']}",
        ]
    )
    argv = [
        sys.executable,
        "-m",
        "lm_eval",
        "run",
        "--model",
        "local-chat-completions",
        "--model_args",
        model_args,
        "--tasks",
        task,
        "--apply_chat_template",
    ]
    if multiturn:
        argv.append("--fewshot_as_multiturn")
    argv += [
        "--limit",
        str(limit),
        "--seed",
        str(options["seed"]),
        "--gen_kwargs",
        f"max_gen_toks={options.get('bench_max_gen_toks', BENCH_MAX_GEN_TOKS)}",
        f"temperature={options.get('bench_temperature', 0)}",
        *(f"{name}={options['bench_' + name]}" for name in BENCH_GENERATION_NAMES if "bench_" + name in options),
        "--output_path",
        str(folder / name),
        "--log_samples",
    ]
    return argv


def bench_scores(folder: Path, task: str) -> dict:
    """Numeric metrics of the benchmark's task (its group row for mmlu_pro); standard errors are kept apart."""
    results = sorted(folder.rglob("results_*.json"))
    if not results:
        raise FileNotFoundError("lm-eval wrote no results file under " + folder.name)
    row = json.loads(results[-1].read_text(encoding="utf-8"))["results"][task]
    numeric = {
        key: value
        for key, value in row.items()
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    }
    return {
        "samples": numeric.get("sample_len"),
        "scores": {key: value for key, value in numeric.items() if "_stderr" not in key and key != "sample_len"},
        "stderr": {key: value for key, value in numeric.items() if "_stderr" in key},
    }


def bench_table(
    models: dict,
    benchmarks: tuple = BENCHMARKS,
    max_gen_toks: int = BENCH_MAX_GEN_TOKS,
    generation_kwargs: dict | None = None,
) -> str:
    names = list(models)
    base = names[0]
    adapters = names[1:]
    header = "| benchmark | metric | " + " | ".join(names) + " |" + "".join(f" {name} - {base} |" for name in adapters)
    generation = {"temperature": 0, **(generation_kwargs or {})}
    lines = [
        "lm-evaluation-harness "
        + LM_EVAL_VERSION
        + ", chat completions, "
        + ", ".join(f"{name} {task} limit {limit}" for name, task, limit, _ in benchmarks)
        + f"; max {max_gen_toks} generated tokens, concurrency {BENCH_CONCURRENCY}, "
        + ", ".join(f"{name} {value}" for name, value in generation.items()),
        "",
        header,
        "|" + "---|" * (header.count("|") - 1),
    ]
    for name, *_ in benchmarks:
        metrics = sorted(
            {key for entry in models.values() for key in entry["benchmarks"].get(name, {}).get("scores", {})}
        )
        for metric in metrics:
            values = [models[model]["benchmarks"].get(name, {}).get("scores", {}).get(metric) for model in names]
            cells = " | ".join(_cell(value) for value in values)
            deltas = "".join(
                f" {value - values[0]:+.4f} |" if values[0] is not None and value is not None else " n/a |"
                for value in values[1:]
            )
            lines.append(f"| {name} | {metric} | {cells} |{deltas}")
    return "\n".join(lines) + "\n"


def run_bench(options: dict, base_url: str, folder: Path, detail: dict, save) -> None:
    """Score the base, then every adapter by its served name, on the public benchmarks with identical settings."""
    benchmarks = selected_benchmarks(options)
    detail["lm_eval"] = LM_EVAL_VERSION
    detail["benchmarks"] = {name: {"task": task, "limit": limit} for name, task, limit, _ in benchmarks}
    detail["max_gen_toks"] = options.get("bench_max_gen_toks", BENCH_MAX_GEN_TOKS)
    generation = {
        name: options["bench_" + name]
        for name in ("temperature", "top_p", "thinking_token_budget")
        if "bench_" + name in options
    }
    if generation:
        detail["generation_kwargs"] = generation
    detail["models"] = {}
    for name in [SWEEP_BASE_NAME, *options.get("adapters", [])]:
        served = options["model"] if name == SWEEP_BASE_NAME else name
        run = folder / name
        run.mkdir(parents=True, exist_ok=True)
        entry = detail["models"][name] = {"status": "running", "served_name": served, "benchmarks": {}}
        save()
        clock = time.monotonic()
        try:
            for benchmark in benchmarks:
                context = (
                    BenchResponseRecorder(base_url, run / benchmark[0])
                    if options.get("bench_record_metadata", False)
                    else nullcontext()
                )
                with context as recorder:
                    endpoint = recorder.base_url if recorder else base_url
                    command(
                        bench_command(options, endpoint, run, served, benchmark), run / f"{benchmark[0]}.stdout.txt"
                    )
                entry["benchmarks"][benchmark[0]] = bench_scores(run / benchmark[0], benchmark[1])
                if options.get("bench_record_metadata", False):
                    entry["benchmarks"][benchmark[0]]["generation_metadata"] = bench_generation_metadata(
                        run / benchmark[0],
                        {**generation, "seed": options["seed"], "max_tokens": detail["max_gen_toks"]}
                        if generation
                        else None,
                    )
                save()
            entry["status"] = "complete"
        except BaseException as error:
            entry.update(status="failed", error=type(error).__name__)
            raise
        finally:
            entry["wall_seconds"] = time.monotonic() - clock
            save()
    (folder / "comparison.md").write_text(
        bench_table(detail["models"], benchmarks, detail["max_gen_toks"], generation), encoding="utf-8"
    )
    detail["comparison"] = "bench/comparison.md"
    detail["status"] = "complete"


def strength_cell_options(options: dict, seed: int, generation: dict, tokens: int) -> dict:
    return {
        **options,
        "seed": seed,
        "bench_max_gen_toks": tokens,
        "bench_request_timeout": STRENGTH_REQUEST_TIMEOUT_SECONDS,
        **{"bench_" + name: value for name, value in generation.items()},
    }


def strength_ifeval_cell(
    options: dict, base_url: str, folder: Path, served: str, benchmark: tuple, seed: int, generation: dict, tokens: int
) -> dict:
    """One IFEval cell through the recorder; every request must carry exactly the cell's generation settings."""
    folder.mkdir(parents=True, exist_ok=True)
    cell = strength_cell_options(options, seed, generation, tokens)
    with BenchResponseRecorder(base_url, folder / benchmark[0], STRENGTH_REQUEST_TIMEOUT_SECONDS) as recorder:
        command(
            bench_command(cell, recorder.base_url, folder, served, benchmark), folder / f"{benchmark[0]}.stdout.txt"
        )
    for line in (folder / benchmark[0] / "raw-responses.jsonl").read_text(encoding="utf-8").splitlines():
        request = json.loads(line)["request"]
        if any(name in request for name in BENCH_GENERATION_NAMES if name not in generation):
            raise ValueError("Benchmark request carries a generation setting its cell does not declare")
    result = bench_scores(folder / benchmark[0], benchmark[1])
    result["generation_metadata"] = bench_generation_metadata(
        folder / benchmark[0], {**generation, "seed": seed, "max_tokens": tokens}
    )
    return result


def strength_prefixes(folder: Path) -> dict:
    """The first generated token ids of each rehearsal response, keyed by prompt identity."""
    prefixes = {}
    for line in (folder / "raw-responses.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        token_ids = record["response"]["choices"][0].get("token_ids")
        if not isinstance(token_ids, list) or not token_ids:
            raise ValueError("Rehearsal response has no generated token_ids")
        key = json.dumps(record["request"]["messages"], sort_keys=True, ensure_ascii=False, allow_nan=False)
        prefixes[key] = token_ids[:STRENGTH_PREFIX_TOKENS]
    if len(prefixes) != STRENGTH_REHEARSAL[2]:
        raise ValueError("Rehearsal does not hold exactly one response per prompt")
    return prefixes


def strength_rehearsal_cell(options: dict, base_url: str, folder: Path, served: str) -> dict:
    return strength_ifeval_cell(
        options,
        base_url,
        folder,
        served,
        STRENGTH_REHEARSAL,
        STRENGTH_SEED,
        {"temperature": 0, "return_token_ids": True},
        STRENGTH_REHEARSAL_TOKENS,
    )


def file_hashes(folder: Path) -> dict:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.iterdir()) if path.is_file()
    }


def strength_dev_cell(options: dict, base_url: str, folder: Path, served: str | None) -> dict:
    """The organizers' judged command at the dev seed, one draw per item, for one served model."""
    folder.mkdir(parents=True, exist_ok=True)
    clock = time.monotonic()
    command(
        eval_command({**options, "seed": STRENGTH_DEV_SEED}, base_url, folder / "eval", 32, served_name=served),
        folder / "eval.stdout.txt",
    )
    # Several models share the server, so the global token counter cannot be split between them.
    metrics = evaluation_metrics(folder / "eval", time.monotonic() - clock, 0.0)
    metrics.pop("tokens_per_second")
    return metrics


def strength_plan() -> list[tuple]:
    """IFEval cells in run order: arm A for every model, then D, then B and C for base and SFT600."""
    cells = []
    for arm in ("A", "D", "B", "C"):
        generation, seeds = STRENGTH_ARMS[arm]
        models = STRENGTH_SCORED if arm in ("A", "D") else STRENGTH_FULL_MODELS
        cells += [(arm, seed, model, generation) for seed in seeds for model in models]
    return cells


def run_strength(options: dict, base_url: str, folder: Path, detail: dict, save) -> None:
    """Hash every adapter, gate on the rehearsal, then run the dev repair set and every IFEval cell.

    A failed cell is recorded and the others continue; a failed rehearsal stops before any scored cell."""
    lock = threading.Lock()

    def locked_save():
        with lock:
            save()

    root = Path(options["adapter_root"])
    detail["adapters"] = {path.name: file_hashes(path) for path in sorted(root.iterdir())}
    copy, source = STRENGTH_IDENTICAL_COPY
    # A checkpoint folder also holds a README, tokenizer and scheduler state; the copy holds the adapter files only.
    identical = all(
        name in detail["adapters"][copy] and detail["adapters"][copy][name] == detail["adapters"][source].get(name)
        for name in STRENGTH_ADAPTER_FILES
    )
    rehearsal = detail["rehearsal"] = {"identical_copy": {"copy": copy, "source": source, "identical": identical}}
    locked_save()
    served = {name: options["model"] if name == STRENGTH_BASE else name for name in STRENGTH_SCORED}
    for name in sorted({model for pair in STRENGTH_REHEARSAL_PAIRS for model in pair} - {"merged"}):
        rehearsal[name] = strength_rehearsal_cell(
            options, base_url, folder / "rehearsal" / name, served.get(name, name)
        )
        locked_save()
    merged = folder.parent / "merged-phase" / "strength_merged" / "merged" / STRENGTH_REHEARSAL[0]
    pairs = rehearsal["pairs"] = []
    for reference, candidate in STRENGTH_REHEARSAL_PAIRS:
        expected = strength_prefixes(merged if reference == "merged" else folder / "rehearsal" / reference / "ifeval")
        observed = strength_prefixes(folder / "rehearsal" / candidate / "ifeval")
        if set(expected) != set(observed):
            raise ValueError("Rehearsal prompt identities differ between models")
        same = sum(expected[key] == observed[key] for key in expected)
        pairs.append(
            {"reference": reference, "candidate": candidate, "identical_prefixes": same, "prompts": len(expected)}
        )
    rehearsal["passed"] = identical and all(pair["identical_prefixes"] >= STRENGTH_REPRODUCED for pair in pairs)
    locked_save()
    if not rehearsal["passed"]:
        detail.update(status="stopped", reason="Rehearsal failed; no adapter or strength variant is scored")
        return
    cells = detail["cells"] = {}

    def run_cell(cell_id, function, *arguments):
        with lock:
            cells[cell_id] = {"status": "running"}
            save()
        clock = time.monotonic()
        try:
            result = {**function(*arguments), "status": "complete"}
        except Exception as error:
            result = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        with lock:
            cells[cell_id] = {**result, "wall_seconds": time.monotonic() - clock}
            save()

    with ThreadPoolExecutor(STRENGTH_DEV_WORKERS) as pool:
        futures = [
            pool.submit(
                run_cell,
                f"dev/{name}",
                strength_dev_cell,
                options,
                base_url,
                folder / "dev" / name,
                None if name == STRENGTH_BASE else name,
            )
            for name in STRENGTH_SCORED
        ]
    for future in futures:
        future.result()
    with ThreadPoolExecutor(STRENGTH_IFEVAL_WORKERS) as pool:
        futures = [
            pool.submit(
                run_cell,
                f"ifeval/{arm}-{seed}/{name}",
                strength_ifeval_cell,
                options,
                base_url,
                folder / "ifeval" / f"{arm}-{seed}" / name,
                served[name],
                STRENGTH_IFEVAL,
                seed,
                generation,
                STRENGTH_MAX_GEN_TOKS,
            )
            for arm, seed, name, generation in strength_plan()
        ]
    for future in futures:
        future.result()
    detail["status"] = "complete" if all(entry["status"] == "complete" for entry in cells.values()) else "partial"


def run_workload(options: dict, base_url: str, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    steps = {"serve": wait_for_health(base_url, output)}
    for name in options["steps"]:
        if name in ("serve", "teardown"):
            continue
        started = time.monotonic()
        detail = steps[name] = {"status": "running"}
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        write_json(output / "workload.json", steps)
        try:
            if name == "zero_adapter":
                detail.update(zero_adapter(options, base_url, folder))
            elif name == "eval_sweep":
                detail["runs"] = {}
                for seed in options.get("eval_seeds") or ():
                    run = folder / f"seed-{seed}"
                    before = generation_counter(base_url)
                    clock = time.monotonic()
                    command(
                        eval_command({**options, "seed": seed}, base_url, run, 32),
                        folder / f"eval-seed-{seed}.stdout.txt",
                    )
                    detail["runs"][str(seed)] = evaluation_metrics(
                        run, time.monotonic() - clock, generation_counter(base_url) - before
                    )
                    write_json(output / "workload.json", steps)
                for concurrency in () if options.get("eval_seeds") else (32, 64):
                    run = folder / f"concurrency-{concurrency}"
                    before = generation_counter(base_url)
                    clock = time.monotonic()
                    command(
                        eval_command(options, base_url, run, concurrency),
                        folder / f"eval-{concurrency}.stdout.txt",
                        allow_degraded=concurrency == 64
                        and detail["runs"]["32"]["judged_subset"]["status"] == "complete",
                    )
                    detail["runs"][str(concurrency)] = evaluation_metrics(
                        run, time.monotonic() - clock, generation_counter(base_url) - before
                    )
                    write_json(output / "workload.json", steps)
            elif name == "gate":
                dataset = folder / "gate.jsonl"
                if not dataset.is_file():
                    raise ValueError("Gate dataset must be prepared before GPU allocation")
                before = generation_counter(base_url)
                clock = time.monotonic()
                command(eval_command(options, base_url, folder / "eval", 32, gate=dataset), folder / "eval.stdout.txt")
                detail.update(
                    evaluation_metrics(
                        folder / "eval", time.monotonic() - clock, generation_counter(base_url) - before, dataset
                    )
                )
            elif name == "replay":
                if "adapter_sweep" in options["steps"]:
                    detail["covered_by"] = "adapter_sweep"
                else:
                    run_replay(options, base_url, folder, detail)
            elif name == "adapter_sweep":
                run_adapter_sweep(
                    options, base_url, folder, detail, lambda: write_json(output / "workload.json", steps)
                )
            elif name == "bench":
                run_bench(options, base_url, folder, detail, lambda: write_json(output / "workload.json", steps))
            elif name == "strength_merged":
                detail["merged"] = strength_rehearsal_cell(options, base_url, folder / "merged", options["model"])
            elif name == "strength":
                run_strength(options, base_url, folder, detail, lambda: write_json(output / "workload.json", steps))
            elif name == "probe_calibrate":
                command(
                    probe_command(options, base_url, folder),
                    folder / "probe.stdout.txt",
                )
                detail["calibration"] = json.loads((folder / "noise-band.json").read_text())
            else:
                raise ValueError(f"Unknown workload step: {name}")
            if detail["status"] == "running":
                subsets = [run["judged_subset"]["status"] for run in detail.get("runs", {}).values()]
                if "judged_subset" in detail:
                    subsets.append(detail["judged_subset"]["status"])
                detail["status"] = "partial" if any(status != "complete" for status in subsets) else "complete"
        except BaseException as error:
            detail.update(status="failed", error=type(error).__name__)
            raise
        finally:
            detail["wall_seconds"] = time.monotonic() - started
            write_json(output / "workload.json", steps)
    return steps
