"""Evaluate a committed PatchProof ref on one GPU over one to three independent seeds."""

import argparse
import ast
import inspect
import json
import logging
import math
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path, PurePosixPath

import huggingface_hub
import modal
from huggingface_hub import HfApi, Volume, hf_hub_download

from competition.infra.eval_runtime import EVAL_PYTHON, evaluator_image, runtime_preflight_code
from competition.infra.launcher_runtime import (
    TRAINER_IMAGE,
    load_ref,
    modal_hourly_price,
    new_run,
    project_secret,
    read_ref_file,
    redact,
    remote_setup,
    require_budget,
    write_json,
)

SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
# The server image's own PYTHONPATH (its vLLM patches). On Modal the runtime cannot start with it, and the image has
# no `python` for Modal to find: the Modal image clears it and links python, and vLLM gets it back at exec.
SERVER_PYTHONPATH = "/opt/vllm_patches:/opt/nccl_compat"
EVALUATOR = "competition/patchproof/eval_patchproof.py"
RESULT_MARKER = "PATCHPROOF_EVAL_RESULT="
STARTUP_RESERVE_S = 600  # the evaluator waits up to this long for vLLM to download the model and turn healthy
SERVER_MARGIN_S = 300
COMMIT_SECONDS = 30
logger = logging.getLogger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("hf", "modal"), required=True)
    parser.add_argument("--ref", required=True)
    parser.add_argument("--model", default="unsloth/gpt-oss-20b-BF16")
    parser.add_argument("--adapter", help="Hub repository containing a standard PEFT adapter.")
    parser.add_argument("--adapter-revision", default="main")
    parser.add_argument("--dataset", required=True, help="Committed JSONL path or Hub dataset ID.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261205, 20261206, 20261207])
    parser.add_argument("--num-examples", type=int, default=152)
    parser.add_argument("--wave-size", type=int, default=32, help="Episodes the evaluator runs concurrently.")
    parser.add_argument(
        "--evaluator-cpu", type=int, default=2, help="Modal evaluator CPUs (hidden grading runs there)."
    )
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--tool-parser", default="gpt_oss_text")
    parser.add_argument("--grader-backend", choices=("unsafe-local", "bubblewrap"), default="bubblewrap")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--max-usd", type=float, required=True)
    parser.add_argument("--gpu", choices=("H100", "H200"), default="H200")
    parser.add_argument("--region", default="us-east")
    parser.add_argument("--bucket", help="Private HF bucket OWNER/NAME for --provider hf inputs and outputs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if (
        not 1 <= len(args.seeds) <= 3
        or len(set(args.seeds)) != len(args.seeds)
        or any(seed < 0 or seed > 2**31 - 1 for seed in args.seeds)
    ):
        parser.error("--seeds requires one to three distinct integers in [0, 2147483647]")
    if any(getattr(args, key) <= 0 for key in ("num_examples", "wave_size", "evaluator_cpu", "max_model_len")):
        parser.error("example, wave, CPU and context limits must be positive")
    if args.timeout_seconds <= STARTUP_RESERVE_S:
        parser.error(f"--timeout-seconds must exceed the {STARTUP_RESERVE_S} s kept for model download and startup")
    if args.provider == "hf" and args.evaluator_cpu != 2:
        parser.error("--evaluator-cpu applies to Modal; HF evaluation uses the cpu-basic flavor")
    if not math.isfinite(args.max_usd) or args.max_usd <= 0:
        parser.error("--max-usd must be finite and positive")
    if args.provider == "hf" and args.gpu != "H200":
        parser.error("HF evaluation supports the verified one-GPU h200 flavor")
    if args.provider == "hf" and not args.bucket:
        parser.error("--provider hf requires --bucket OWNER/NAME, a private HF bucket")
    if args.adapter and (len(args.adapter.split("/")) != 2 or args.adapter.startswith(("/", "."))):
        parser.error("--adapter must be a Hub owner/repository, not a local path")
    return args


def validate_ref(sha, dataset):
    source = read_ref_file(sha, EVALUATOR)
    tree = ast.parse(source)
    imports_path = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "pathlib"
        and any(alias.name == "Path" for alias in node.names)
        for node in tree.body
    )
    parse = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "parse_args")
    if any(isinstance(node, ast.Name) and node.id == "Path" for node in ast.walk(parse)) and not imports_path:
        raise ValueError(f"{sha}: {EVALUATOR} uses Path in parse_args without a module-level pathlib import")
    if dataset.endswith(".jsonl"):
        path = PurePosixPath(dataset)
        if path.is_absolute() or ".." in path.parts or "\\" in dataset:
            raise ValueError("Dataset paths must be relative paths in the selected git ref")
        read_ref_file(sha, dataset)


def summarize_seed(episodes, rows, seed):
    """ExploitFix@1 and PQ-Ready@1, overall and per family, from the episode records of one seed's run.

    Every scored episode must belong to a planned row, at most once, and carry a 0/1 objective grade. Items the
    run's time budget left unscored are counted, not scored as failures; episodes lost to generation errors leave
    the denominators and are counted apart, as in the evaluator's own summary."""
    planned = {row["task_id"]: row for row in rows}
    if len(planned) != len(rows):
        raise ValueError("Dataset rows must have distinct task_id values")
    counts = {"exploitfix": [0, 0], "pq": [0, 0]}
    families = {}
    scored = set()
    generation_errors = 0
    for record in episodes:
        if record.get("type") != "episode":
            continue
        if record.get("generation_error"):
            generation_errors += 1
            continue
        task_id = str(record.get("id"))
        if task_id not in planned or task_id in scored:
            raise ValueError("Episode for an unplanned or already scored item; evaluation was not success@1")
        scored.add(task_id)
        row = planned[task_id]
        metric = row["metric"]
        if metric not in counts:
            raise ValueError("Unknown metric; no score will be published")
        objective = (record.get("info") or {}).get("pq_ready" if metric == "pq" else "exploitfix", 0)
        if objective not in (0, 1):
            raise ValueError("Invalid objective grade; no score will be published")
        counts[metric][0] += objective
        counts[metric][1] += 1
        family = families.setdefault(row["family"], {"metric": metric, "passed": 0, "total": 0})
        family["passed"] += objective
        family["total"] += 1
    if not scored:
        raise ValueError("Evaluation scored no items; no score will be published")
    result = {
        "seed": seed,
        "items_planned": len(rows),
        "items_scored": len(scored),
        "generation_errors": generation_errors,
        "counts": counts,
        "families": dict(sorted(families.items())),
    }
    for metric, name in (("exploitfix", "ExploitFix@1"), ("pq", "PQ-Ready@1")):
        passed, total = counts[metric]
        result[name] = passed / total if total else None
    return result


def validate_adapter(config, provenance, model, model_type):
    allowed = {"q_proj", "k_proj", "v_proj", "o_proj"}
    if model_type == "qwen3":
        allowed.update({"gate_proj", "up_proj", "down_proj"})
    elif model_type != "gpt_oss":
        raise ValueError("Adapter loading is verified only for GPT-OSS attention and Qwen3 dense linear LoRA")
    targets = config.get("target_modules")
    if (
        config.get("peft_type") != "LORA"
        or not isinstance(targets, list)
        or not targets
        or not set(targets) <= allowed
        or config.get("modules_to_save")
        or config.get("rank_pattern")
        or config.get("use_dora")
        or config.get("bias", "none") != "none"
        or not 0 < config.get("r", 0) <= 64
    ):
        raise ValueError("Adapter must be standard rank <= 64 LoRA on supported linear layers, without saved modules")
    if config.get("base_model_name_or_path") != model:
        raise ValueError("Adapter base_model_name_or_path must match --model exactly")
    if model_type == "gpt_oss":
        if provenance.get("reset_sinks") is True or provenance.get("gpt_oss_attention_sinks") in (
            "neutralized",
            "trainable",
        ):
            raise ValueError("GPT-OSS adapters must preserve the base model's live frozen attention sinks")
        if provenance.get("reset_sinks") is not False and provenance.get("gpt_oss_attention_sinks") != "live":
            raise ValueError("GPT-OSS adapter is missing explicit live-sinks training provenance")


def resolve_adapter(args):
    if not args.adapter:
        return
    token = project_secret("HF_TOKEN")
    info = HfApi(token=token).model_info(args.adapter, revision=args.adapter_revision)
    args.adapter_revision = info.sha
    if not info.sha:
        raise ValueError("Adapter Hub revision did not resolve to an immutable commit")
    config_path = hf_hub_download(args.adapter, "adapter_config.json", revision=info.sha, token=token)
    model_path = hf_hub_download(args.model, "config.json", token=token)
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    args.model_type = json.loads(Path(model_path).read_text(encoding="utf-8"))["model_type"]
    provenance = {}
    if any(item.rfilename == "training_provenance.json" for item in info.siblings):
        path = hf_hub_download(args.adapter, "training_provenance.json", revision=info.sha, token=token)
        provenance = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_adapter(config, provenance, args.model, args.model_type)


def validate_dataset(dataset):
    if not dataset.endswith(".jsonl"):
        HfApi(token=False).dataset_info(dataset)


def server_args(args):
    command = [
        "vllm",
        "serve",
        args.model,
        "--host",
        "127.0.0.1" if args.provider == "modal" else "0.0.0.0",
        "--port",
        "8000",
        "--tensor-parallel-size",
        "1",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        "0.85",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        args.tool_parser,
        "--served-model-name",
        "patchproof-base",
    ]
    if args.tool_parser == "gpt_oss_text":
        command += [
            "--tool-parser-plugin",
            "/opt/gpt_oss_text_tool_parser.py",
            "--reasoning-parser-plugin",
            "/opt/gpt_oss_reasoning_parser.py",
            "--reasoning-parser",
            "openai_gptoss",
            "--chat-template",
            "/tmp/halo-source/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        ]
    if args.adapter:
        command += [
            "--enable-lora",
            "--max-lora-rank",
            "64",
            "--lora-modules",
            json.dumps(
                {"name": "patchproof-adapter", "path": "/tmp/patchproof-adapter", "base_model_name": "patchproof-base"}
            ),
        ]
    return command


def server_code(args, archive_path):
    setup = (
        remote_setup(archive_path, serving=True)
        if args.provider == "hf"
        else "import os\nfrom pathlib import Path\nos.chdir('/tmp')\n"
    )
    code = (
        setup
        + f"""
import json
import shutil
import subprocess

gpu_rows = subprocess.check_output([
    'nvidia-smi', '--query-gpu=name,memory.free,memory.total', '--format=csv,noheader,nounits'
], text=True).strip().splitlines()
if len(gpu_rows) != 1 or {args.gpu!r} not in gpu_rows[0]:
    raise RuntimeError('Expected exactly one {args.gpu} GPU')
gpu_name, free_mib, total_mib = gpu_rows[0].rsplit(',', 2)
if float(free_mib) < 0.9 * float(total_mib):
    raise RuntimeError('GPU has less than 90 percent free memory before model load')
if shutil.disk_usage('/tmp').free < 100 * 1024**3:
    raise RuntimeError('Less than 100 GiB free scratch before model download')
ram = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
if int(ram['MemAvailable'].split()[0]) < 64 * 1024**2:
    raise RuntimeError('Less than 64 GiB available host RAM before model load')
print(json.dumps({{'gpu': gpu_name, 'gpu_free_mib': float(free_mib),
                  'scratch_free_bytes': shutil.disk_usage('/tmp').free,
                  'host_available_kib': int(ram['MemAvailable'].split()[0])}}), flush=True)
"""
    )
    if args.adapter:
        code += inspect.getsource(validate_adapter) + "\n"
        code += f"""
import json
from huggingface_hub import snapshot_download
adapter = snapshot_download({args.adapter!r}, revision={args.adapter_revision!r}, local_dir='/tmp/patchproof-adapter')
config = json.loads(Path(adapter, 'adapter_config.json').read_text())
provenance = Path(adapter, 'training_provenance.json')
provenance = json.loads(provenance.read_text()) if provenance.exists() else {{}}
validate_adapter(config, provenance, {args.model!r}, {getattr(args, "model_type", "gpt_oss")!r})
"""
    code += f"\nos.environ['PYTHONPATH'] = {SERVER_PYTHONPATH!r}\nos.execvp('vllm', {server_args(args)!r})\n"
    return code


def evaluator_code(args, archive_path, base_url, output):
    """``base_url`` is a Python expression for the server URL."""
    setup = (
        remote_setup(archive_path)
        if args.provider == "hf"
        else "import os, sys\nfrom pathlib import Path\nos.chdir('/tmp/halo-source')\nsys.path.insert(0, '/tmp/halo-source')\nos.environ['PYTHONPATH'] = '/tmp/halo-source'\nos.environ['HALO_IN_CONTAINER'] = '1'\n"
    )
    code = setup + "\nimport json, subprocess, time, urllib.request\n"
    code += inspect.getsource(summarize_seed) + "\n"
    code += f"""
from halo.data.sources.loading import load_dataset_split
dataset = {args.dataset!r}
rows = [row for row in load_dataset_split(dataset, split='test', config=None) if row.get('prompt') is not None][:{args.num_examples}]
if not rows or not {{row.get('metric') for row in rows}} <= {{'pq', 'exploitfix'}}:
    raise ValueError('Dataset must carry PatchProof metric fields')
base_url = {base_url}
opener =urllib.request.build_opener(urllib.request.ProxyHandler({{}}))
deadline = time.monotonic() + 600
while True:
    try:
        with opener.open(base_url.removesuffix('/v1') + '/health', timeout=5) as response:
            if response.status == 200:
                break
    except OSError:
        if time.monotonic() >= deadline:
            raise TimeoutError('vLLM health check exceeded 600 seconds')
    time.sleep(2)
output = Path({output!r})
output.mkdir(parents=True, exist_ok=True)
dataset_path = output / 'input.jsonl'
dataset_path.write_text(''.join(json.dumps(row) + '\\n' for row in rows))
os.environ.pop('HF_TOKEN', None)
results = []
"""
    seed_budget = (args.timeout_seconds - STARTUP_RESERVE_S) // len(args.seeds)
    for seed in args.seeds:
        command = [
            EVAL_PYTHON if args.provider == "modal" else "python",
            "-m",
            "competition.patchproof.eval_patchproof",
            "--model",
            "patchproof-adapter" if args.adapter else "patchproof-base",
            "--dataset",
            args.dataset,
            "--full",
            "--num_examples",
            str(args.num_examples),
            "--num_samples",
            "1",
            "--seed",
            str(seed),
            "--wave_size",
            str(args.wave_size),
            "--time_budget",
            str(seed_budget),
            "--grader_backend",
            args.grader_backend,
            "--output_dir",
            f"{output}/seed-{seed}",
        ]
        code += f"""
command = {command!r}
command[3:3] = ['--base_url', base_url]
command[command.index('--dataset') + 1] = str(dataset_path)
subprocess.run(command, check=True)
trajectories = Path({output!r}, 'seed-{seed}', 'trajectories.jsonl').read_text().splitlines()
results.append(summarize_seed([json.loads(line) for line in trajectories if line.strip()], rows, {seed}))
Path({output!r}, 'results.json').write_text(json.dumps({{'seeds': results}}, indent=2))
"""
    code += f"print({RESULT_MARKER!r} + json.dumps({{'seeds': results}}), flush=True)\n"
    return code


def parse_result(logs, seeds):
    records = [json.loads(line[len(RESULT_MARKER) :]) for line in logs.splitlines() if line.startswith(RESULT_MARKER)]
    if len(records) != 1 or [row["seed"] for row in records[0]["seeds"]] != list(seeds):
        raise ValueError("Missing, duplicate or incomplete evaluation result")
    return records[0]


def cancel_hf(api, jobs):
    errors = []
    for job in jobs:
        try:
            api.cancel_job(job_id=job["id"])
            job["after_cancel"] = api.inspect_job(job_id=job["id"]).status.stage
            if job["after_cancel"] not in ("CANCELED", "COMPLETED", "ERROR", "DELETED"):
                errors.append(f"{job['id']}: cancellation unconfirmed ({job['after_cancel']})")
        except Exception as exc:
            errors.append(f"{job['id']}: {type(exc).__name__}: {exc}")
    return errors


def run_hf(args, sha, archive, folder, record):
    if huggingface_hub.__version__ != "2.6.0":
        raise RuntimeError(
            "Run with isolated huggingface_hub==2.6.0 (uv run --no-project --with huggingface_hub==2.6.0)"
        )
    token = project_secret("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN is required")
    secrets = [token]
    api = HfApi(token=token)
    hardware = {item.name: item for item in api.list_jobs_hardware()}
    prices = [hardware[key] for key in ("h200", "cpu-basic")]
    if any(item.unit_label != "minute" for item in prices):
        raise ValueError("Unverified HF pricing unit")
    rate = sum(item.unit_cost_usd * 60 for item in prices)
    record["compute_ceiling_usd"] = require_budget(args.max_usd, rate, args.timeout_seconds)
    if args.dry_run:
        return
    api.create_bucket(args.bucket, private=True, exist_ok=True)
    if not api.bucket_info(args.bucket).private:
        raise ValueError("Evaluation bucket must be private")
    prefix = f"{folder.name}/inputs/source.tar"
    record["source_sha"] = sha
    record["jobs"] = jobs = []
    try:
        api.batch_bucket_files(args.bucket, add=[(archive, prefix)])
        volume = Volume(type="bucket", source=args.bucket, mount_path="/outputs")
        path = f"/outputs/{prefix}"
        specs = (
            ("server", SERVER_IMAGE, "h200", server_code(args, path)),
            (
                "evaluator",
                TRAINER_IMAGE,
                "cpu-basic",
                evaluator_code(
                    args,
                    path,
                    "'http://' + os.environ['HF_NETWORK_GROUP_PREFIX'] + 'vllm:8000/v1'",
                    f"/outputs/{folder.name}/eval",
                ),
            ),
        )
        for role, image, flavor, code in specs:
            job = api.run_job(
                image=image,
                command=["python3" if role == "server" else "python", "-u", "-c", code],
                flavor=flavor,
                timeout=args.timeout_seconds,
                scheduling_timeout=300,
                attempts=1,
                name=f"{folder.name}-{role}",
                network_group=folder.name,
                network_aliases=["vllm" if role == "server" else "evaluator"],
                volumes=[volume],
                secrets={"HF_TOKEN": token} if role == "server" else None,
                env={"PYTHONUNBUFFERED": "1", "NO_PROXY": "*", "HF_HOME": "/tmp/hf"},
            )
            jobs.append({"id": job.id, "role": role, "url": job.url})
            write_json(folder / "run.json", record, secrets)
        deadline = time.monotonic() + args.timeout_seconds + 300
        while True:
            stages = [api.inspect_job(job_id=job["id"]).status.stage for job in jobs]
            if stages[1] == "COMPLETED":
                break
            if any(stage not in ("RUNNING", "SCHEDULING", "STARTING") for stage in stages):
                raise RuntimeError(f"Evaluation jobs exited prematurely: {stages}")
            if time.monotonic() >= deadline:
                raise TimeoutError("Evaluation monitoring exceeded scheduling plus runtime limit")
            time.sleep(10)
    finally:
        errors = cancel_hf(api, jobs)
        record["cleanup_errors"] = errors
        for job in jobs:
            try:
                logs = "\n".join(api.fetch_job_logs(job_id=job["id"]))
                (folder / f"{job['role']}.txt").write_text(redact(logs, secrets), encoding="utf-8")
            except Exception as exc:
                record.setdefault("artifact_errors", []).append(redact(str(exc), secrets))
        try:
            api.sync_bucket(f"hf://buckets/{args.bucket}/{folder.name}/eval", str(folder / "eval"), quiet=True)
        except Exception as exc:
            record.setdefault("artifact_errors", []).append(redact(str(exc), secrets))
        try:
            api.batch_bucket_files(args.bucket, delete=[prefix])
        except Exception as exc:
            record.setdefault("artifact_errors", []).append(redact(str(exc), secrets))
        write_json(folder / "run.json", record, secrets)
        if errors:
            raise RuntimeError("HF cleanup unconfirmed; inspect run.json and cancel recorded job IDs")
    logs = (folder / "evaluator.txt").read_text(encoding="utf-8")
    record["result"] = parse_result(logs, args.seeds)


def combined_worker(preflight_code, server_code, eval_code, archive, volume, messages, output):
    volume.reload()
    Path("/inputs").mkdir(exist_ok=True)
    Path("/inputs/source.tar").write_bytes(archive)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    secrets = [os.environ.get("HF_TOKEN", "")]
    processes = []
    with tempfile.TemporaryDirectory() as scratch:
        server_path = Path(scratch, "server.txt")
        eval_path = Path(scratch, "evaluator.txt")
        server_path.touch()
        position = 0
        with (
            server_path.open("w", encoding="utf-8") as server_logs,
            eval_path.open("w", encoding="utf-8") as eval_logs,
        ):
            try:
                preflight = subprocess.Popen(
                    [EVAL_PYTHON, "-u", "-c", preflight_code],
                    stdout=eval_logs,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                processes.append(preflight)
                preflight.wait(timeout=55)
                if preflight.returncode != 0:
                    raise subprocess.CalledProcessError(preflight.returncode, "runtime preflight")
                server = subprocess.Popen(
                    ["python3", "-u", "-c", server_code],
                    stdout=server_logs,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                processes.append(server)
                evaluator = subprocess.Popen(
                    [EVAL_PYTHON, "-u", "-c", eval_code],
                    stdout=eval_logs,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                processes.append(evaluator)
                next_commit = time.monotonic() + COMMIT_SECONDS
                while evaluator.poll() is None:
                    content = server_path.read_text(errors="replace")
                    # Only send complete lines: a credential may straddle a read boundary.
                    boundary = content.rfind("\n", position) + 1
                    if boundary > position:
                        messages.put({"type": "server_log", "value": redact(content[position:boundary], secrets)})
                        position = boundary
                    eval_content = eval_path.read_text(errors="replace")
                    destination.joinpath("evaluator.txt").write_text(
                        redact(eval_content[: eval_content.rfind("\n") + 1], secrets)
                    )
                    destination.joinpath("server.txt").write_text(redact(content[: content.rfind("\n") + 1], secrets))
                    if time.monotonic() >= next_commit:
                        volume.commit()
                        next_commit = time.monotonic() + COMMIT_SECONDS
                    if server.poll() is not None:
                        raise RuntimeError("vLLM exited before evaluation finished; inspect server.txt")
                    time.sleep(2)
                return {
                    "returncode": evaluator.returncode,
                    "logs": redact(eval_path.read_text(errors="replace"), secrets),
                }
            finally:
                for process in reversed(processes):
                    if process.poll() is None:
                        os.killpg(process.pid, signal.SIGTERM)
                        try:
                            process.wait(timeout=2 if process is preflight else 15)
                        except subprocess.TimeoutExpired:
                            os.killpg(process.pid, signal.SIGKILL)
                            process.wait()
                eval_logs.flush()
                server_logs.flush()
                content = server_path.read_text(errors="replace")
                if content[position:]:
                    messages.put({"type": "server_log", "value": redact(content[position:], secrets)})
                destination.joinpath("server.txt").write_text(redact(content, secrets))
                destination.joinpath("evaluator.txt").write_text(
                    redact(eval_path.read_text(errors="replace"), secrets)
                )
                volume.commit()


def combined_worker_function():
    namespace = {
        "Path": Path,
        "os": os,
        "subprocess": subprocess,
        "tempfile": tempfile,
        "time": time,
        "signal": signal,
        "EVAL_PYTHON": EVAL_PYTHON,
        "COMMIT_SECONDS": COMMIT_SECONDS,
    }
    for function in (redact, combined_worker):
        exec(inspect.getsource(function), namespace)
    return namespace["combined_worker"]


def run_modal(args, archive, folder, record):
    cpu = 4 + max(16, args.evaluator_cpu)
    memory_gib = 80 + max(32, 2 * args.evaluator_cpu)
    seconds = args.timeout_seconds + SERVER_MARGIN_S
    rate = modal_hourly_price(args.gpu, cpu=cpu, memory_gib=memory_gib)
    record["hourly_compute_usd"] = rate
    record["compute_ceiling_usd"] = require_budget(args.max_usd, rate, seconds + 300)
    if args.dry_run:
        return
    token = project_secret("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN is required")
    secret_values = [token]
    app = modal.App(folder.name)
    volume = modal.Volume.from_name("patchproof-eval", create_if_missing=True, version=2)
    output = "/outputs/" + folder.name
    call = None
    cleanup_errors = []
    with modal.Queue.ephemeral() as messages:
        worker = app.function(
            name="eval-colocated",
            image=evaluator_image(),
            gpu=args.gpu,
            cpu=(cpu, cpu),
            memory=(memory_gib * 1024, memory_gib * 1024),
            volumes={"/outputs": volume},
            secrets=[modal.Secret.from_dict({"HF_TOKEN": token})],
            serialized=True,
            include_source=False,
            timeout=seconds,
            startup_timeout=300,
            max_containers=1,
            retries=0,
            single_use_containers=True,
            region=args.region,
            env={"NO_PROXY": "*", "HF_HOME": "/tmp/hf"},
        )(combined_worker_function())
        with app.run():
            try:
                call = worker.spawn(
                    remote_setup("/inputs/source.tar") + runtime_preflight_code(),
                    server_code(args, "/inputs/source.tar"),
                    evaluator_code(args, "/inputs/source.tar", repr("http://127.0.0.1:8000/v1"), output + "/eval"),
                    archive,
                    volume,
                    messages,
                    output,
                )
                record["modal_app_id"] = app.app_id
                record["modal_call_ids"] = [call.object_id]
                write_json(folder / "run.json", record, secret_values)
                deadline = time.monotonic() + seconds + 300
                while True:
                    with (folder / "server.txt").open("a", encoding="utf-8") as stream:
                        for message in messages.get_many(1000, block=False):
                            stream.write(redact(message["value"], secret_values))
                    try:
                        outcome = call.get(timeout=5)
                        break
                    except TimeoutError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Modal evaluation exceeded scheduling plus runtime limit") from None
                (folder / "evaluator.txt").write_text(redact(outcome["logs"], secret_values), encoding="utf-8")
                if outcome["returncode"] != 0:
                    raise RuntimeError("Modal evaluation failed; inspect evaluator.txt")
                record["result"] = parse_result(outcome["logs"], args.seeds)
            finally:
                if call is not None:
                    try:
                        call.cancel(terminate_containers=True)
                    except Exception as exc:
                        cleanup_errors.append(redact(str(exc), secret_values))
                try:
                    with (folder / "server.txt").open("a", encoding="utf-8") as stream:
                        for message in messages.get_many(1000, block=False):
                            stream.write(redact(message["value"], secret_values))
                    for entry in volume.iterdir(folder.name, recursive=True):
                        if entry.type != modal.volume.FileEntryType.FILE:
                            continue
                        relative = PurePosixPath(entry.path.lstrip("/")).relative_to(folder.name)
                        if ".." in relative.parts:
                            raise ValueError("Unsafe output path")
                        target = folder.joinpath(*relative.parts)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open("wb") as stream:
                            for chunk in volume.read_file(entry.path):
                                stream.write(chunk)
                except Exception as exc:
                    record.setdefault("artifact_errors", []).append(redact(str(exc), secret_values))
                record["cleanup_errors"] = cleanup_errors
                write_json(folder / "run.json", record, secret_values)
                if cleanup_errors:
                    raise RuntimeError("Modal cleanup unconfirmed; inspect run.json and stop the run App")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    sha, archive = load_ref(args.ref)
    validate_ref(sha, args.dataset)
    validate_dataset(args.dataset)
    resolve_adapter(args)
    folder, record = new_run("eval", args.ref, args.max_usd)
    secret_values = [project_secret("HF_TOKEN")]
    record.update(
        provider=args.provider,
        source_sha=sha,
        model=args.model,
        adapter=args.adapter,
        adapter_revision=args.adapter_revision if args.adapter else None,
        seeds=args.seeds,
        dataset=args.dataset,
        timeout_seconds=args.timeout_seconds,
    )
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def interrupted(_signal, _frame):
        raise KeyboardInterrupt("SIGTERM received")

    signal.signal(signal.SIGTERM, interrupted)
    try:
        if args.provider == "hf":
            run_hf(args, sha, archive, folder, record)
        else:
            run_modal(args, archive, folder, record)
        record["status"] = "dry-run" if args.dry_run else "completed"
    except BaseException as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise SystemExit(redact(record["error"], secret_values)) from None
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        write_json(folder / "run.json", record, secret_values)
    if not args.dry_run:
        write_json(
            folder / "results.json",
            {
                "source_sha": sha,
                "model": args.model,
                "adapter": args.adapter,
                "adapter_revision": args.adapter_revision if args.adapter else None,
                "dataset": args.dataset,
                **record["result"],
            },
            secret_values,
        )
    logger.info("Evaluation %s: %s", record["status"], folder)


if __name__ == "__main__":
    main()
