"""Merge a GPT-OSS attention adapter on bounded Modal CPU compute into a private Hub checkpoint."""

import argparse
import json
import logging
import math
import tempfile
from pathlib import Path, PurePosixPath

import modal

from competition.infra import modal_sft
from competition.infra.launcher_runtime import (
    TRAINER_IMAGE,
    load_ref,
    modal_hourly_price,
    new_run,
    read_ref_file,
    redacted_cli,
    redacted_remote_script,
    remote_setup,
    require_budget,
    write_json,
)

logger = logging.getLogger(__name__)
BASE_MODEL = "unsloth/gpt-oss-20b-BF16"
MERGE_SCRIPT = "scripts/after_training/merge_peft_adapters.py"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", required=True)
    adapter = parser.add_mutually_exclusive_group(required=True)
    adapter.add_argument("--adapter-path", help="Adapter directory relative to the Modal volume root")
    adapter.add_argument("--adapter-repo", help="PRIVATE Hub adapter repository")
    parser.add_argument("--hf-repo", required=True, help="PRIVATE destination for the merged checkpoint")
    parser.add_argument("--volume", default="halo-sft-runs")
    parser.add_argument("--secret", default="halo-hf", help="Existing Modal secret containing HF_TOKEN")
    parser.add_argument("--timeout-seconds", type=int, default=1800)
    parser.add_argument("--max-usd", type=float, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args(argv)
    if not 0 < args.timeout_seconds <= 86400:
        parser.error("--timeout-seconds must be between 1 and 86400")
    if not math.isfinite(args.max_usd) or args.max_usd <= 0:
        parser.error("--max-usd must be finite and positive")
    for repo in filter(None, (args.hf_repo, args.adapter_repo)):
        if (
            len(repo.split("/")) != 2
            or any(not part or part.startswith(".") for part in repo.split("/"))
            or any(char in repo for char in "\\: \n\r")
        ):
            parser.error("Hub repositories must be owner/repository IDs")
    if args.adapter_repo == args.hf_repo:
        parser.error("The merged destination must differ from the adapter repository")
    if args.adapter_path:
        path = PurePosixPath(args.adapter_path)
        if path.is_absolute() or ".." in path.parts or "\\" in args.adapter_path or ":" in args.adapter_path:
            parser.error("--adapter-path must stay within the Modal volume")
    args.gpu = None
    return args


def build_remote_command(args: argparse.Namespace, output: str) -> str:
    return redacted_remote_script(
        remote_setup()
        + f"""
import json
import math
import shutil
import struct
import subprocess

import torch
from safetensors import safe_open
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import RepositoryNotFoundError
from transformers import AutoConfig, AutoTokenizer

api = HfApi(token=os.environ['HF_TOKEN'])
destination = {args.hf_repo!r}
try:
    destination_info = api.repo_info(destination, repo_type='model')
except RepositoryNotFoundError:
    api.create_repo(repo_id=destination, repo_type='model', private=True)
else:
    if destination_info.private is not True:
        raise ValueError('Merged checkpoint destination must be PRIVATE')
if api.repo_info(destination, repo_type='model').private is not True:
    raise ValueError('Merged checkpoint destination must be PRIVATE')
adapter_repo = {args.adapter_repo!r}
if adapter_repo:
    info = api.repo_info(adapter_repo, repo_type='model')
    if info.private is not True:
        raise ValueError('Adapter repository must be PRIVATE')
    adapter = Path(snapshot_download(adapter_repo, revision=info.sha, token=os.environ['HF_TOKEN']))
else:
    adapter = Path('/mnt/halo') / {args.adapter_path!r}
    if not adapter.resolve().is_relative_to(Path('/mnt/halo').resolve()):
        raise ValueError('Adapter path escaped the Modal volume')
adapter_config = json.loads((adapter / 'adapter_config.json').read_text())
if adapter_config.get('base_model_name_or_path') != {BASE_MODEL!r}:
    raise ValueError('Adapter must name the unsloth GPT-OSS 20B BF16 base')
provenance = json.loads((adapter / 'training_provenance.json').read_text())
if provenance.get('gpt_oss_attention_sinks') != 'live' or provenance.get('reset_sinks') is True:
    raise ValueError('GRPO merge requires recorded live frozen sinks (gpt_oss_attention_sinks: live)')
recorded_revision = adapter_config.get('revision') or provenance.get('model_revision')
if (not isinstance(recorded_revision, str) or len(recorded_revision) != 40
        or any(char not in '0123456789abcdef' for char in recorded_revision)):
    raise ValueError('Adapter must record its immutable training base revision')
if (adapter_config.get('revision') and provenance.get('model_revision')
        and adapter_config['revision'] != provenance['model_revision']):
    raise ValueError('Adapter config and provenance disagree on the training base revision')
if shutil.disk_usage('/tmp').free < 120 * 1024**3:
    raise RuntimeError('Merge requires at least 120 GiB free scratch')
base_info = api.repo_info({BASE_MODEL!r}, repo_type='model', revision=recorded_revision)
if base_info.sha != recorded_revision:
    raise ValueError('Hub returned a different base revision than the recorded training commit')
base = Path(snapshot_download({BASE_MODEL!r}, revision=base_info.sha, token=os.environ['HF_TOKEN']))
output = Path({output!r})
command = [sys.executable, '-u', {MERGE_SCRIPT!r}, '--adapter_dir', str(adapter),
           '--output_dir', str(output), '--streaming', '--base_revision', base_info.sha]
result = subprocess.run(command, capture_output=True, text=True, check=False)
for stream in (result.stdout, result.stderr):
    print(stream.replace(os.environ['HF_TOKEN'], '[REDACTED]'), end='', flush=True)
if result.returncode:
    raise RuntimeError('Halo streaming merge failed with code ' + str(result.returncode))
config = AutoConfig.from_pretrained(output, local_files_only=True, trust_remote_code=False)
tokenizer = AutoTokenizer.from_pretrained(output, local_files_only=True, trust_remote_code=False)
if config.model_type != 'gpt_oss' or config.vocab_size < len(tokenizer):
    raise ValueError('Merged config/tokenizer does not match GPT-OSS vocabulary')
if getattr(config, 'quantization_config', None):
    raise ValueError('Merged checkpoint unexpectedly declares quantization')

def headers(directory):
    tensors = {{}}
    locations = {{}}
    files = sorted(directory.glob('model*.safetensors'))
    if not files:
        raise ValueError('Checkpoint has no safetensor weights')
    for shard in files:
        with shard.open('rb') as stream:
            size = struct.unpack('<Q', stream.read(8))[0]
            if size > 100 * 1024**2:
                raise ValueError('Unexpected safetensor header size')
            header = json.loads(stream.read(size))
        for key, value in header.items():
            if key == '__metadata__':
                continue
            if key in tensors:
                raise ValueError('Duplicate checkpoint weight: ' + key)
            tensors[key] = (value['shape'], value['dtype'])
            locations[key] = shard.name
    index_path = directory / 'model.safetensors.index.json'
    if directory == output or index_path.exists():
        if not index_path.is_file():
            raise ValueError('Merged checkpoint is missing model.safetensors.index.json')
        index = json.loads(index_path.read_text())
        if (index.get('weight_map') != locations
                or set(locations.values()) != {{shard.name for shard in files}}):
            raise ValueError('Checkpoint index does not match emitted shard files and keys')
    return tensors, locations

base_headers, base_locations = headers(base)
merged_headers, merged_locations = headers(output)
if merged_headers != base_headers:
    raise ValueError('Merged weight keys, shapes or stored dtypes differ from the BF16 base')
if not any(dtype == 'BF16' for shape, dtype in merged_headers.values()):
    raise ValueError('Merged checkpoint contains no BF16 weights')
sinks = [key for key in merged_headers if key.endswith('.self_attn.sinks')]
targets = adapter_config.get('target_modules')
if (not isinstance(targets, list) or not targets
        or not set(targets) <= {{'q_proj', 'k_proj', 'v_proj', 'o_proj'}}):
    raise ValueError('Merge validation requires explicit attention-only LoRA target modules')
weights = [key for key in merged_headers
           if any(key.endswith('.self_attn.' + target + '.weight') for target in targets)]
if not sinks or not weights:
    raise ValueError('Checkpoint is missing live sinks or LoRA target weights')
for target in targets:
    if not any(key.endswith('.' + target + '.weight') for key in weights):
        raise ValueError('Checkpoint is missing LoRA target: ' + target)
for key in sinks + weights:
    with safe_open(str(base / base_locations[key]), framework='pt', device='cpu') as source:
        original = source.get_tensor(key)
    with safe_open(str(output / merged_locations[key]), framework='pt', device='cpu') as source:
        merged = source.get_tensor(key)
    if not torch.isfinite(original).all() or not torch.isfinite(merged).all():
        raise ValueError('Non-finite sink or LoRA target: ' + key)
    identical = torch.equal(original.view(torch.uint8), merged.view(torch.uint8))
    if key in sinks:
        if identical is not True or torch.any(original == torch.finfo(original.dtype).min):
            raise ValueError('Merged sinks must remain bit-exact, live base tensors: ' + key)
    elif identical:
        raise ValueError('LoRA target did not change at stored precision: ' + key)
metrics = {{'tensor_count': len(merged_headers),
           'weight_elements': sum(math.prod(shape) for shape, dtype in merged_headers.values()),
           'base_revision': base_info.sha, 'config_loaded': True, 'tokenizer_loaded': True}}
(output / 'merge_validation.json').write_text(json.dumps(metrics, indent=2) + '\\n')
if api.repo_info(destination, repo_type='model').private is not True:
    raise ValueError('Destination privacy changed before upload')
commit = api.upload_folder(repo_id=destination, repo_type='model', folder_path=str(output),
                           delete_patterns=['model*.safetensors', 'model*.safetensors.index.json',
                                            'adapter_config.json', 'adapter_model.*'])
metrics.update(hf_repo=destination, revision=commit.oid)
print('HALO_MERGE_RESULT=' + json.dumps(metrics), flush=True)
"""
    )


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    estimate = require_budget(args.max_usd, modal_hourly_price(None), args.timeout_seconds)
    sha, archive = load_ref(args.ref)
    script = read_ref_file(sha, MERGE_SCRIPT)
    if '"--streaming"' not in script:
        raise ValueError("Selected ref must support Halo's --streaming adapter merge")
    if args.run_dir is None:
        run_dir, record = new_run("modal-merge", sha, args.max_usd)
    else:
        run_dir, record = new_run("modal-merge", sha, args.max_usd, args.run_dir)
    output = "/tmp/halo-merged"
    record.update(
        run_dir=str(run_dir),
        status="dry-run" if args.dry_run else "planned",
        image=TRAINER_IMAGE,
        gpu=None,
        cpu=4,
        memory_gib=80,
        timeout_seconds=args.timeout_seconds,
        estimated_max_compute_usd=estimate,
        hf_repo=args.hf_repo,
        adapter_path=args.adapter_path,
        adapter_repo=args.adapter_repo,
        volume=args.volume,
        secret_name=args.secret,
    )
    command = build_remote_command(args, output)
    compile(command, "modal-merge-remote", "exec")
    (run_dir / "merge-command.txt").write_text(command, encoding="utf-8")
    write_json(run_dir / "run.json", record)
    if args.dry_run:
        logger.info("Merge plan: %s", json.dumps(record))
        return record
    secret = modal.Secret.from_name(args.secret, required_keys=["HF_TOKEN"])
    with tempfile.TemporaryDirectory(prefix="halo-merge-") as temporary:
        source = Path(temporary) / "source.tar"
        source.write_bytes(archive)
        image = (
            modal.Image.from_registry(TRAINER_IMAGE)
            .entrypoint([])
            .env({"HALO_IN_CONTAINER": "1", "HF_HOME": "/mnt/halo/hf", "WANDB_MODE": "disabled"})
            .add_local_file(source, "/inputs/source.tar")
        )
        volume = modal.Volume.from_name(args.volume, create_if_missing=True, version=2)
        modal_sft.run_sandbox(image, volume, command, args, run_dir, record, {}, modal_secrets=[secret], stage="merge")
    lines = (run_dir / "trainer.txt").read_text(encoding="utf-8").splitlines()
    results = [
        json.loads(line.removeprefix("HALO_MERGE_RESULT=")) for line in lines if line.startswith("HALO_MERGE_RESULT=")
    ]
    if len(results) != 1:
        record["status"] = "failed"
        write_json(run_dir / "run.json", record)
        raise RuntimeError("Merge completed without exactly one validation/upload result")
    record.update(results[0])
    write_json(run_dir / "run.json", record)
    return record


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    redacted_cli(main)
