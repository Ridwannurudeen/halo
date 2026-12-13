"""Run one bounded LoRA SFT job from a committed Halo ref on Modal."""

import argparse
import json
import logging
import math
import signal
import sys
import tempfile
from pathlib import Path

import modal
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from ruamel.yaml import YAML

from competition.infra.launcher_runtime import (
    TRAINER_IMAGE,
    load_ref,
    modal_hourly_price,
    new_run,
    project_secret,
    read_ref_file,
    redact,
    redacted_remote_script,
    remote_setup,
    require_budget,
    sensitive_values,
    shield_cleanup,
    write_json,
)

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True, help="Committed git ref to upload; working files are excluded")
    parser.add_argument("--config", required=True, help="SFT YAML path within the selected ref")
    dataset = parser.add_mutually_exclusive_group(required=True)
    dataset.add_argument("--dataset", help="HF dataset ID, with optional :config and @split suffixes")
    dataset.add_argument("--dataset-jsonl", type=Path, help="Local conversational JSONL to upload")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--replay-dataset", help="HF replay dataset spec, added alongside the teacher dataset")
    replay.add_argument("--replay-jsonl", type=Path, help="Local replay JSONL, added alongside the teacher dataset")
    parser.add_argument("--gpu", choices=("H100", "H200"), default="H200")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--max-usd", type=float, required=True, help="Maximum estimated GPU, CPU and RAM compute cost")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--enable-eval", action="store_true", help="Keep the recipe's evaluation schedule")
    parser.add_argument("--volume", default="halo-sft-runs")
    parser.add_argument("--hf-repo", help="Optional PRIVATE HF model repository for the final adapter")
    credential = parser.add_mutually_exclusive_group()
    credential.add_argument("--secret", help="Existing Modal secret containing HF_TOKEN; no host token is read")
    credential.add_argument(
        "--hf-token-from-host",
        action="store_true",
        help="Forward the host's HF_TOKEN (environment, .env or cached login); without it no Hub credential is sent",
    )
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.timeout_seconds <= 86400:
        parser.error("--timeout-seconds must be between 1 and 86400")
    if not math.isfinite(args.max_usd) or args.max_usd <= 0:
        parser.error("--max-usd must be finite and positive")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.save_steps <= 0:
        parser.error("--save-steps must be positive")
    if args.dataset_jsonl and (args.dataset_jsonl.suffix != ".jsonl" or not args.dataset_jsonl.is_file()):
        parser.error("--dataset-jsonl must name an existing .jsonl file")
    if args.dataset and ("/" not in args.dataset or args.dataset.startswith(("/", ".", "http:", "https:"))):
        parser.error("--dataset must name an HF dataset repo; use --dataset-jsonl for local files")
    if args.replay_jsonl and (args.replay_jsonl.suffix != ".jsonl" or not args.replay_jsonl.is_file()):
        parser.error("--replay-jsonl must name an existing .jsonl file")
    if args.replay_dataset and (
        "/" not in args.replay_dataset or args.replay_dataset.startswith(("/", ".", "http:", "https:"))
    ):
        parser.error("--replay-dataset must name an HF dataset repo")
    return args


def prepare_config(text: str, args: argparse.Namespace, output: str) -> dict:
    config = YAML(typ="safe").load(text)
    if not isinstance(config, dict) or config.get("use_peft") is not True:
        raise ValueError("The SFT config must be a mapping with use_peft: true")
    for field in (
        "expert_parallel_size",
        "expert_tensor_parallel_size",
        "tensor_parallel_size",
        "context_parallel_size",
        "pipeline_parallel_size",
    ):
        if config.get(field, 1) != 1:
            raise ValueError(f"Single-GPU Modal SFT requires {field}: 1")
    if config.get("deepspeed") or config.get("fsdp"):
        raise ValueError("Single-GPU Modal SFT does not accept a distributed deepspeed or fsdp config")
    if config.get("attn_implementation") == "flash_attention_4":
        raise ValueError("flash_attention_4 requires Blackwell; H100/H200 use Hopper kernels")
    model = str(config.get("model_name_or_path", "")).lower().replace("_", "-")
    if "gpt-oss" in model or "gptoss" in model:
        targets = config.get("lora_target_modules")
        if (
            config.get("reset_sinks") is not False
            or config.get("train_sinks")
            or config.get("attn_implementation") not in {"eager", "flex_attention"}
            or not isinstance(targets, list)
            or not targets
            or not set(targets) <= {"q_proj", "k_proj", "v_proj", "o_proj"}
            or config.get("lora_modules_to_save")
            or config.get("lora_target_parameters")
            or config.get("merge_expert_lora_on_save")
        ):
            raise ValueError(
                "GPT-OSS adapters for vLLM evaluation require reset_sinks: false, eager or flex_attention, "
                "attention-only lora_target_modules [q_proj, k_proj, v_proj, o_proj], and no "
                "lora_modules_to_save, lora_target_parameters or merge_expert_lora_on_save"
            )
        if config.get("packing") or config.get("padding_free"):
            raise ValueError("GPT-OSS eager/flex_attention requires packing: false and padding_free: false")
        if config.get("moe_balancing") != "none":
            raise ValueError("Attention-only GPT-OSS LoRA requires moe_balancing: none")
    config.update(
        dataset=["/inputs/dataset.jsonl" if args.dataset_jsonl else args.dataset],
        output_dir=output,
        report_to="none",
        push_to_hub=False,
        hub_private_repo=True,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_only_model=True,
        generate_eval_examples=False,
    )
    if not args.enable_eval:
        config["eval_strategy"] = "no"
    if args.max_steps is not None:
        config["max_steps"] = args.max_steps
    if args.replay_jsonl or args.replay_dataset:
        config["dataset"].append("/inputs/replay.jsonl" if args.replay_jsonl else args.replay_dataset)
    return config


def final_save_script() -> str:
    return """
import importlib
import runpy
from pathlib import Path

entrypoint = importlib.import_module('halo.entrypoints.script')
original_run_trainer = entrypoint.run_trainer
def run_and_save_final(trainer, context, **kwargs):
    original_run_trainer(trainer, context, **kwargs)
    if trainer.state.global_step < trainer.state.max_steps:
        raise RuntimeError('SFT ended before its final planned global_step')
    trainer.save_model(trainer.args.output_dir)
    trainer.state.save_to_json(str(Path(trainer.args.output_dir) / 'trainer_state.json'))
entrypoint.run_trainer = run_and_save_final
runpy.run_path('scripts/training/sft.py', run_name='__main__')
"""


def build_remote_command(config: dict, hf_repo: str | None, sha: str, gpu: str = "H200") -> str:
    return redacted_remote_script(
        remote_setup()
        + "\n"
        + f"""
import json
import shutil
import subprocess

import yaml

if {config.get("model_name_or_path")!r} and not Path({config.get("model_name_or_path")!r}).is_dir():
    from huggingface_hub import HfApi
    base_info = HfApi(token=os.environ.get('HF_TOKEN')).repo_info(
        {config.get("model_name_or_path")!r}, repo_type='model', revision={config.get("model_revision")!r})
    model_revision = base_info.sha
else:
    model_revision = None
hf_repo = {hf_repo!r}
if hf_repo:
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ['HF_TOKEN'])
    api.create_repo(repo_id=hf_repo, repo_type='model', private=True, exist_ok=True)
    if api.repo_info(hf_repo, repo_type='model').private is not True:
        raise RuntimeError('Refusing adapter upload: HF model repository is public')
gpu_rows = subprocess.check_output([
    'nvidia-smi', '--query-gpu=name,memory.free,memory.total', '--format=csv,noheader,nounits'
], text=True).strip().splitlines()
if len(gpu_rows) != 1 or {gpu!r} not in gpu_rows[0]:
    raise RuntimeError('Expected exactly one {gpu} GPU')
gpu_name, free_mib, total_mib = gpu_rows[0].rsplit(',', 2)
if float(free_mib) < 0.9 * float(total_mib):
    raise RuntimeError('GPU has less than 90 percent free memory before model load')
if shutil.disk_usage('/tmp').free < 100 * 1024**3:
    raise RuntimeError('Less than 100 GiB free scratch before model download')
ram = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
if int(ram['MemAvailable'].split()[0]) < 64 * 1024**2:
    raise RuntimeError('Less than 64 GiB available host RAM before model load')
config = json.loads({json.dumps(json.dumps(config))})
if model_revision:
    config['model_revision'] = model_revision
config_path = Path('/tmp/modal-sft.yaml')
config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
with subprocess.Popen([sys.executable, '-u', '-c', {final_save_script()!r}, str(config_path)],
                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
    for line in process.stdout:
        token = os.environ.get('HF_TOKEN', '')
        print(line.replace(token, '[REDACTED]') if token else line, end='', flush=True)
    returncode = process.wait()
if returncode:
    raise SystemExit(returncode)
output = Path(config['output_dir'])
adapter = output
if not (adapter / 'adapter_config.json').is_file() or not any(adapter.glob('adapter_model.*')):
    raise RuntimeError('SFT finished without a saved final LoRA adapter')
state = json.loads((adapter / 'trainer_state.json').read_text())
final_step = state['global_step']
if final_step <= 0 or final_step < state['max_steps']:
    raise RuntimeError('Final adapter does not match the completed training global_step')
final_adapter = output.parent / 'adapter'
shutil.copytree(adapter, final_adapter, ignore=shutil.ignore_patterns('checkpoint-*', 'optimizer*', 'scheduler*'))
provenance_path = final_adapter / 'training_provenance.json'
provenance = json.loads(provenance_path.read_text()) if provenance_path.is_file() else {{}}
provenance.update(model_name_or_path=config.get('model_name_or_path'),
                  model_revision=config.get('model_revision'),
                  reset_sinks=config.get('reset_sinks', True), source_commit={sha!r}, global_step=final_step)
provenance_path.write_text(json.dumps(provenance, indent=2) + '\\n', encoding='utf-8')
hf_repo = {hf_repo!r}
if hf_repo:
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ['HF_TOKEN'])
    api.create_repo(repo_id=hf_repo, repo_type='model', private=True, exist_ok=True)
    if api.repo_info(hf_repo, repo_type='model').private is not True:
        raise RuntimeError('Refusing adapter upload: HF model repository is public')
    api.upload_folder(repo_id=hf_repo, repo_type='model', folder_path=str(final_adapter),
                      allow_patterns=['adapter_config.json', 'adapter_model.*', '*token*', 'chat_template*',
                                      'training_provenance.json',
                                      'special_tokens_map.json', 'added_tokens.json', 'vocab.json', 'merges.txt'])
subprocess.run(['sync', '/mnt/halo'], check=True)
print('HALO_SFT_ADAPTER=' + str(final_adapter), flush=True)
"""
    )


def stop_on_signal(signum: int, frame: object) -> None:
    raise KeyboardInterrupt


def run_sandbox(
    image: modal.Image,
    volume: modal.Volume,
    command: str,
    args: argparse.Namespace,
    run_dir: Path,
    record: dict,
    secrets: dict[str, str],
    *,
    modal_secrets: list | None = None,
    stage: str = "sft",
) -> None:
    sandbox = None
    failed = False
    connection_lost = False
    redaction_values = (*secrets.values(), *sensitive_values())
    previous_signal = signal.signal(signal.SIGTERM, stop_on_signal)
    try:
        with modal.App(f"halo-modal-{stage}").run(detach=True) as app:
            try:
                sandbox = modal.Sandbox.create(
                    "python",
                    "-u",
                    "-c",
                    command,
                    app=app,
                    image=image,
                    gpu=args.gpu,
                    cpu=(4, 4),
                    memory=(81920, 81920),
                    timeout=args.timeout_seconds,
                    volumes={"/mnt/halo": volume},
                    secrets=modal_secrets
                    if modal_secrets is not None
                    else ([modal.Secret.from_dict(secrets)] if secrets else []),
                )
                record["sandbox_id"] = sandbox.object_id
                write_json(run_dir / "run.json", record, secrets=redaction_values)
                with (run_dir / "trainer.txt").open("w", encoding="utf-8") as stream:
                    for line in sandbox.stdout:
                        cleaned = redact(line, redaction_values)
                        stream.write(cleaned)
                        stream.flush()
                        logger.info("%s", cleaned.rstrip())
                sandbox.wait()
                stderr = redact(sandbox.stderr.read(), redaction_values)
                (run_dir / "stderr.txt").write_text(stderr, encoding="utf-8")
                record["returncode"] = sandbox.returncode
                if sandbox.returncode != 0:
                    raise RuntimeError(f"Modal {stage.upper()} exited with code {sandbox.returncode}; see {run_dir}")
                record["status"] = "completed"
            except BaseException as exc:
                failed = True
                connection_lost = sandbox is not None and isinstance(exc, modal.exception.ConnectionError)
                record["status"] = "detached" if connection_lost else "failed"
                record["error"] = redact(f"{type(exc).__name__}: {exc}", redaction_values)
                raise
            finally:
                with shield_cleanup():
                    if connection_lost:
                        record["note"] = (
                            "client lost its connection; the sandbox keeps running until it ends or hits timeout_seconds"
                        )
                    elif sandbox is not None:
                        try:
                            sandbox.terminate(wait=True)
                            record["terminated"] = True
                        except BaseException as exc:
                            record["status"] = "failed"
                            record["cleanup_error"] = redact(f"{type(exc).__name__}: {exc}", redaction_values)
                            if not failed:
                                raise
                            logger.error("Modal cleanup failed: %s", record["cleanup_error"])
                    write_json(run_dir / "run.json", record, secrets=redaction_values)
    finally:
        with shield_cleanup():
            write_json(run_dir / "run.json", record, secrets=redaction_values)
        signal.signal(signal.SIGTERM, previous_signal)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    estimate = require_budget(args.max_usd, modal_hourly_price(args.gpu), args.timeout_seconds)
    sha, archive = load_ref(args.ref)
    config_text = read_ref_file(sha, args.config)
    run_dir, record = (
        new_run("modal-sft", sha, args.max_usd, args.run_dir)
        if args.run_dir
        else new_run("modal-sft", sha, args.max_usd)
    )
    run_id = f"{run_dir.parent.name}-{run_dir.name}" if args.run_dir else run_dir.name
    output = f"/mnt/halo/runs/{run_id}/checkpoints"
    config = prepare_config(config_text, args, output)
    record.update(
        run_dir=str(run_dir),
        image=TRAINER_IMAGE,
        gpu=args.gpu,
        timeout_seconds=args.timeout_seconds,
        estimated_max_compute_usd=estimate,
        volume=args.volume,
        adapter_path=f"runs/{run_id}/adapter",
        hf_repo=args.hf_repo,
    )
    command = build_remote_command(config, args.hf_repo, sha, args.gpu)
    compile(command, "modal-sft-bootstrap", "exec")
    if args.dry_run:
        record.update(status="dry-run", config=config, command=command)
        write_json(run_dir / "run.json", record)
        logger.info("SFT plan: %s", json.dumps(record, indent=2))
        return record
    token = project_secret("HF_TOKEN") if args.hf_token_from_host else ""
    secrets = {"HF_TOKEN": token} if token else {}
    if args.hf_repo and not args.secret:
        if not token:
            raise ValueError("--hf-repo requires --secret or --hf-token-from-host with HF_TOKEN available")
        try:
            info = HfApi(token=token).repo_info(args.hf_repo, repo_type="model")
        except RepositoryNotFoundError:
            logger.info("Will create a private adapter repository after training: %s", args.hf_repo)
        else:
            if info.private is not True:
                raise ValueError("--hf-repo must be PRIVATE; refusing to launch")
    write_json(run_dir / "config.json", config, secrets=secrets.values())
    with tempfile.TemporaryDirectory(prefix="halo-sft-") as temporary:
        archive_path = Path(temporary) / "source.tar"
        archive_path.write_bytes(archive)
        image = (
            modal.Image.from_registry(TRAINER_IMAGE)
            .entrypoint([])
            .env(
                {
                    "HALO_IN_CONTAINER": "1",
                    "HF_HOME": "/mnt/halo/hf",
                    "WANDB_MODE": "disabled",
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                }
            )
            .add_local_file(archive_path, "/inputs/source.tar")
        )
        if args.dataset_jsonl:
            image = image.add_local_file(args.dataset_jsonl.resolve(), "/inputs/dataset.jsonl")
        if args.replay_jsonl:
            image = image.add_local_file(args.replay_jsonl.resolve(), "/inputs/replay.jsonl")
        volume = modal.Volume.from_name(args.volume, create_if_missing=True, version=2)
        run_sandbox(
            image,
            volume,
            command,
            args,
            run_dir,
            record,
            secrets,
            modal_secrets=[modal.Secret.from_name(args.secret, required_keys=["HF_TOKEN"])] if args.secret else None,
        )
    logger.info("Adapter: Modal Volume %s:%s", args.volume, record["adapter_path"])
    return record


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        main()
    except KeyboardInterrupt:
        logger.error("Interrupted; Modal sandbox cleanup attempted")
        sys.exit(130)
    except Exception as error:
        logger.error("%s; inspect the stage run record for redacted details", type(error).__name__)
        sys.exit(1)
