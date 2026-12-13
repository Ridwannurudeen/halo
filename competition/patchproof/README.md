# PatchProof

PatchProof trains and evaluates single-file Python repair with Halo for the White Circle Halo Competition. ExploitFix@1 measures whether a repair passes hidden security and functional tests. PQ-Ready@1 measures interoperability with ML-KEM or ML-DSA reference implementations for the relevant migration task. The shipped checkpoint is SFT600. Pre-registered benchmark v2 scored **139/420 to 168/420** on ExploitFix@1 (paired p = 0.0060160815152493306) and **0/36 to 13/36** on PQ-Ready@1 (pooled p = 0.000244140625, skeleton p = 0.0625). Deserialization tied at 48/105. ECB gained four net passes, with all six merged passes on one skeleton. Its skeleton test gave p = 1.0, and SSRF's gave p = 0.11846923828125. [Submission](../SUBMISSION.md) · [Full results and historical v1 scores](EVIDENCE.md)

`CHANGES-*.md`, `REVIEW-0*-LEDGER.md` and [STATUS.md](STATUS.md) are historical development logs. This README describes the reproduction path.

[Training and evaluation overlap](CONTAMINATION.md) covers the public overlap audit and its limits.

[One-command reproduction](REPRODUCE.md#one-command-reproduction) covers receipt verification, evaluation and training.

## Modules

| Files | Responsibility |
|---|---|
| `environment.py`, `tool_schemas.py` | Halo registration, tools, rewards and episode completion. |
| `tasks.py`, `generator.py`, `generate.py`, `split.py`, `overlap_report.py` | Task schema, seeded construction, validation, splits and overlap screening. |
| `grader.py`, `worker.py`, `sandbox_policy.py`, `modal_grader_client.py` | Hidden grading and isolated candidate execution. |
| `eval_patchproof.py`, `serving.py`, `configs/eval-contract-gptoss-20b.yaml` | Judged evaluation, endpoint lifecycle and frozen contract. |
| `datasets.py`, `data/datasets.json` | Revision- and SHA-pinned task resolution; see [dataset access](data/README.md). |
| `eval_statistics.py`, `fresh_statistics.py`, `public_exports.py` | Task-aware analysis, fixed fresh-75 validation and public artifacts. |
| `teacher_smoke.py`, `prepare_sft.py`, `build_replay.py`, `configs/` | Teacher episodes, verified SFT rows, replay and recipes. |
| `train_patchproof.py`, `advisory/`, `tests/` | GRPO registration, advisory preparation and CPU regressions; GRPO is not shipped. |

## Serving and evaluation

From the checkout root on one H200, use Docker with the tagged Halo vLLM image and pinned model revisions. The serving commands bind the keyless endpoint to loopback on the host. They depend on Halo's parser plugins, Harmony compatibility patch and reasoning-budget completion patch. Those components are included in the Halo image. On 12 Dec 2026 a historical benchmark v1 practice rehearsal ran on Modal with these serving arguments and the v1 evaluator on the stock `vllm-0.32.0-1.3.0` and `hopper-1.3.0` images. All six cells (two models, three seeds) scored 152/152 items with no secrets in the engine. The rehearsal used a token to stage the then-private task archive. The pinned eval archive is now public and requires no token. Fresh-75 stays private as held-out data and is outside the judged v2 rerun. [Dataset access and pins](data/README.md)

On 13 Dec 2026 we replicated the declared benchmark v2 test once on Modal H200s, logged out, with no Hugging Face token in any container and an empty cache at start. It used the Modal launcher's `--no-hf-secret` mode, the declared launch commit `68906fa5` and the image derived from `vllm-0.32.0-1.3.0` (Modal image ID not captured). ExploitFix@1 went from 144/420 to 177/420 (paired 77 wins, 44 losses, 299 ties; sign test p = 0.0034509399701825563) and PQ-Ready@1 from 0/36 to 13/36. This replicates the declared test and does not replace the declared v2 numbers above. Per-family results are noisy secondary results: deserialization gave p = 0.033 and path traversal p = 0.60 in the replication, the reverse of the declared run. [Replication receipts](receipts/benchmark-v2-rerun-result.json) · [Per-arm aggregates and container token checks](receipts/benchmark-v2-rerun/)

### Serving the published models

```bash
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -v "$PWD/jinja-templates:/jinja-templates:ro" -e VLLM_SERVER_DEV_MODE=0 -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=False --entrypoint vllm public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 serve gudman1/patchproof-gptoss20b-sft600-merged --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 131072 --gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser gpt_oss_text --served-model-name gudman1/patchproof-gptoss20b-sft600-merged --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja --max-num-seqs 64 --enable-prefix-caching --enable-lora --max-lora-rank 64 --revision 3efb2bd29265f4ad6fa6a1e0579c102397f5aa20 --tokenizer-revision 3efb2bd29265f4ad6fa6a1e0579c102397f5aa20
```

The base model uses the same line with its own model ID, served name and revision:

```bash
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -v "$PWD/jinja-templates:/jinja-templates:ro" -e VLLM_SERVER_DEV_MODE=0 -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=False --entrypoint vllm public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 serve unsloth/gpt-oss-20b-BF16 --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 131072 --gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser gpt_oss_text --served-model-name unsloth/gpt-oss-20b-BF16 --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja --max-num-seqs 64 --enable-prefix-caching --enable-lora --max-lora-rank 64 --revision 5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e --tokenizer-revision 5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e
```

The scoring setup passes Halo's checkout file `jinja-templates/gpt-oss/gpt-oss-harmony.jinja` as
`--chat-template` for both models. It JSON-encodes tool results. The native base template renders string tool
results as raw text and was unused for scoring. Capped general-capability requests require the
`openai_gptoss` reasoning parser and omit the tool-call stop. Repair also requires `gpt_oss_text` and
automatic tool choice.

### Serving a private merge

Use the full commit hash from the merge receipt as `MERGED_REVISION` and the private repository ID as `MERGED_REPO`.
On the host, use `hf` with authorized read access to that repository. Set `PATCHPROOF_MODEL_ROOT` to an existing
absolute directory on a volume with room for the BF16 snapshot. Download to a new directory so Docker can mount
the complete snapshot as files, including its tokenizer, configuration and weight shards.

```bash
: "${MERGED_REPO:?set owner/private-repository}" "${MERGED_REVISION:?set the full merge revision}" "${PATCHPROOF_MODEL_ROOT:?set the host model directory}"
MERGED_MODEL_DIR=$(mktemp -d "$PATCHPROOF_MODEL_ROOT/patchproof-merge.XXXXXX")
hf download "$MERGED_REPO" --revision "$MERGED_REVISION" --local-dir "$MERGED_MODEL_DIR"
```

Once the download succeeds, start the server with the local path and bind the host port to loopback.
Keep Hub credentials on the host.

```bash
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -v "$PWD/jinja-templates:/jinja-templates:ro" -v "$MERGED_MODEL_DIR:/model:ro" -e HF_HUB_OFFLINE=1 -e VLLM_SERVER_DEV_MODE=0 -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=False --entrypoint vllm public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 serve /model --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 131072 --gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser gpt_oss_text --served-model-name "$MERGED_REPO" --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja --max-num-seqs 64 --enable-prefix-caching --enable-lora --max-lora-rank 64
```

For evaluation set `MODEL="$MERGED_REPO"` and `ROLE=tuned`. This labels the custom model explicitly and matches the name at `/v1/models`.

### Running the evaluator

In the Halo `public.ecr.aws/whitecircle/halo:hopper-1.3.0` runtime, set the reachable endpoint once. Keep
`MODEL` equal to the model's Hugging Face ID. If the endpoint lists a different name at `/v1/models`, pass
`--served_name <name>` to identify it. That override is for diagnostics; judged runs serve the two canonical
model IDs so the score receipt records them. The evaluator refuses the original sealed seed `20261205`. Use the
external endpoint for judged runs. Without one, the evaluator can start the local Compose service in development mode.

`sh competition/patchproof/reproduce.sh eval` runs the cache staging, server and evaluator below for one cell with
`MODEL` and `SEED` set, using a fresh output directory each time. The steps below spell out the same commands.

The measured historical setup shared 20 CPU cores between vLLM and evaluation. On a separate evaluator,
provision 16 dedicated cores as a starting allocation. That figure is audit guidance. Grader slots follow visible
CPU affinity, so align the evaluator's CPU affinity with its allocation when using container CPU quotas.

```bash
export VLLM_SERVER_URL=http://127.0.0.1:8000
MODEL=gudman1/patchproof-gptoss20b-sft600-merged ROLE=tuned SEED=20270211
# For the base server, use this assignment instead:
# MODEL=unsloth/gpt-oss-20b-BF16 ROLE=base SEED=20270211
python competition/patchproof/eval_patchproof.py --model "$MODEL" --seed "$SEED" --benchmark 2 --concurrency 32 --require_contract_sha256 9ac183acd7ba1d6e58e9835602eb6f3f9607d57cb8f12e5855626449c062199b
```

To run that command in the Hopper image with Docker, mount the checkout outside `/workspace` (where the image keeps its own `halo/`), and grant the namespace rights in the Halo sandbox setup. Keep the checkout, task cache (`HF_HOME`) and output directory outside the sandbox's read-only system roots. These include `/usr`, `/usr/local`, `/bin`, `/sbin`, `/lib`, `/lib64`, `/etc` and `/opt`. The evaluator refuses to start if those paths expose hidden material. [Halo sandbox setup](../../agent-docs/training-methods/async-grpo/environments/sandbox.md#bubblewrap-setup)

Prepare a dedicated host cache mounted in the evaluator image. The original contract resolves the BF16 base's
`main` for both models' contract files. The step below downloads all three at the measured revision
`5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`, points the cache's `main` at that snapshot and checks the file hashes
through the default lookup the evaluator uses. The resolver also stages and verifies the pinned sealed reference
for overlap screening. Neither requires a token.

```bash
PP_EVAL_HF_HOME="$HOME/.cache/patchproof-eval-hf"
mkdir -p "$PP_EVAL_HF_HOME"
docker run --rm -i -e HF_HOME=/hf -e HF_HUB_CACHE=/hf/hub -e HF_HUB_DISABLE_IMPLICIT_TOKEN=1 -e BASE_REVISION=5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e -v "$PP_EVAL_HF_HOME:/hf" -v "$PWD:/checkout:ro" -w /checkout --entrypoint sh public.ecr.aws/whitecircle/halo:hopper-1.3.0 -es <<'CACHE'
python - <<'PY'
import hashlib
import os
from pathlib import Path

from huggingface_hub import constants, hf_hub_download, try_to_load_from_cache

repo, revision = "unsloth/gpt-oss-20b-BF16", os.environ["BASE_REVISION"]
files = {}
for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
    path = hf_hub_download(repo, name, revision=revision, token=False)
    files[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
reference = Path(constants.HF_HUB_CACHE, "models--unsloth--gpt-oss-20b-BF16", "refs", "main")
reference.parent.mkdir(parents=True, exist_ok=True)
reference.write_text(revision, encoding="utf-8")
for name, digest in files.items():
    cached = try_to_load_from_cache(repo, name)
    if not isinstance(cached, str) or hashlib.sha256(Path(cached).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{name}: cached main must resolve to the measured snapshot")
PY
python -m competition.patchproof.datasets competition/patchproof/data/sealed.jsonl
CACHE
```

With the server published on loopback port 8000, run the evaluator using the same cache. The cache stays read-only
and offline at `/hf/hub`; `HF_HOME` points at a writable directory inside the container for the dataset loader.
Each run gets a new, empty output directory, so earlier attempts stay intact.

```bash
PP_EVAL_OUT=$(mktemp -d /tmp/patchproof-eval.XXXXXXXX)
docker run --rm --init --network host --cap-add SYS_ADMIN --security-opt seccomp=unconfined --security-opt apparmor=unconfined -e VLLM_SERVER_URL=http://127.0.0.1:8000 -e MODEL="$MODEL" -e ROLE="$ROLE" -e SEED="$SEED" -e HF_HOME=/tmp/patchproof-hf -e HF_HUB_CACHE=/hf/hub -e HF_HUB_OFFLINE=1 -v "$PP_EVAL_HF_HOME:/hf:ro" -v "$PWD:/checkout" -w /checkout -v "$PP_EVAL_OUT:/tmp/patchproof-eval" --entrypoint bash public.ecr.aws/whitecircle/halo:hopper-1.3.0 -c 'mkdir -p /run/fullproc && mount -t proc proc /run/fullproc && exec python competition/patchproof/eval_patchproof.py --model "$MODEL" --role "$ROLE" --seed "$SEED" --benchmark 2 --concurrency 32 --require_contract_sha256 9ac183acd7ba1d6e58e9835602eb6f3f9607d57cb8f12e5855626449c062199b'
```

The Modal rehearsal used the same evaluator image in a sidecar with the checkout at `/tmp/halo-source`.
The mounts, host networking and bubblewrap options above, and `reproduce.sh eval`, have been tested only with
Docker stubbed out; a live Docker-host rehearsal is still to be run.

Results go to `$PP_EVAL_OUT/<run>/summary-seed<SEED>-base-fresh<SEED>-v2.json`. The folder and file names say `base` for both models, because `base` is the evaluator's no-adapter mode. Read the `model` and `role` fields inside the summary instead: `role` is `base` for `unsloth/gpt-oss-20b-BF16` and `tuned` for ours.

The organizers accepted the pinned BF16 distribution as the evaluation base. Use the same three seeds (20270211,
20270212 and 20270213) for base and merged. The standalone command infers the arm from the pinned model ID. The Docker
command uses the explicit `ROLE` from the setup and one `SEED` per invocation. The declaration records the analysis
command for original run directories.

Before comparing, check each new cell and then pool all six (both models, three seeds). `check` applies the
declared validity rules to each raw run directory: expected model, role, seed, contract and dataset digests, one
sample per item, 152 items, complete status, and zero generation errors, deadline cuts and sandbox faults.
`aggregate` fails unless the pooled rows cover three seeds, 420 paired repair episodes and 36 paired PQ episodes.
A new run gives its own counts and p-values, which can differ from the recorded receipts.

```bash
sh competition/patchproof/reproduce.sh check RUN_DIR...
sh competition/patchproof/reproduce.sh aggregate OUTPUT_DIR RUN_DIR_1 RUN_DIR_2 RUN_DIR_3 RUN_DIR_4 RUN_DIR_5 RUN_DIR_6
```

For historical v1, use `--benchmark 1` with that receipt's seed.
[Declaration](../BENCHMARK-V2-DECLARATION.md) · [Saved scores](EVIDENCE.md)
Judged generation screens against the pinned sealed reference. The contract's normalized SHA-256 is
`9ac183acd7ba1d6e58e9835602eb6f3f9607d57cb8f12e5855626449c062199b`.

All six rehearsal cells resolved the evaluator's model configuration and tokenizer from the measured base
snapshot. The evaluator's online fallback allows 20 seconds for all three files combined. The cache step
above runs before that deadline and also supports offline evaluation.

To reproduce training, the merge and the checkpoint-600 selection, see [REPRODUCE.md](REPRODUCE.md).
[Try a PatchProof repair in Colab or from the CLI](demo/README.md).

## CPU tests

In the Halo runtime with bubblewrap, run `python -m pytest competition/patchproof -q -p no:cacheprovider`.
Run framework conventions with `python -m pytest -m cpu tests/cpu/conventions -q -p no:cacheprovider` in the locked environment (`test_the_job_installs_the_locked_pytest` compares the installed pytest with `uv.lock`).
Linux integration tests need sandbox support; a passing mocked endpoint check does not establish model scores.

## Internal codes

`DS-*` are historical implementation batches. `K1` covers task variety; `K4` crypto/PQ review fixes; `K5` grader isolation, accounting and evaluation; `K6` the remaining review findings. `D7` covers contract, deadline and SFT tests; `D8` fresh evaluation, Modal grading and public exports. `review01/02` are review regression batches; `task22` checks teacher/SFT parity; `cpuproof` checks native CPU accounting.
Names stay unchanged so the historical [change notes](CHANGES-K6.md) and regression references remain usable.

## Halo changes

| Path outside this package | Why it changed |
|---|---|
| `.gitignore` | Keep locally resolved, integrity-pinned HF task JSONL files out of Git. |
| `agent-docs/training-methods/async-grpo/environments/sandbox.md` | Document bounded pre-execution setup retries and infrastructure failure without replaying a possibly executed batch input. |
| `agent-docs/training-methods/async-grpo/evaluation.md` | Document episode deadlines, deadline-cut scoring and flushed partial episode files. |
| `agent-docs/training-methods/async-grpo/monitoring.md` | Document grader-fault telemetry retained before the fatal episode-error gate. |
| `halo/entrypoints/generic_env_eval.py` | Pass episode deadlines and a partial trajectory path to the runner; remove the partial file after final trajectory output succeeds. |
| `halo/environments/rollouts/eval_runner.py` | Bound generation by per-episode deadlines, retain earned grades on deadline cuts and flush each completed episode to a partial JSONL. |
| `halo/environments/rollouts/ray_actors.py` | Carry environment-supplied rollout_metrics on exceptions into error RolloutResults. |
| `halo/environments/sandbox/bubblewrap.py` | Retry the recognized setup failure before code execution. Report exhausted retries and lost batch inputs as infrastructure faults. Use `--unshare-cgroup-try` to support hosts such as Modal's gVisor runtime that lack cgroup namespaces. |
| `halo/trainers/grpo/environmental/rollout_metrics.py` | Record round metrics before the error-rate gate and include grader_fault in fatal diagnostics. |
| `pyproject.toml` | Exempt `competition/**` from Ruff's T20 check for CLI output and PLC0415 check for lazy imports. |
| `release/PLATFORMS-USED.md` | Record the platforms, services and costs behind the submission (the writeup's "Platforms used" section). |
| `scripts/environments/inference/eval_env.py` | Expose the optional per-episode deadline on the generic evaluation CLI. |
| `tests/cpu/environments/test_bubblewrap_setup_retry.py` | Test bounded retry recovery/exhaustion, the pre-execution marker and no replay after a run request. |
| `tests/cpu/environments/test_eval_outputs.py` | Test deadline/partial-path plumbing and removal of the partial file after final output. |
| `tests/cpu/environments/test_eval_runner.py` | Test stalled episodes, no request after deadline, unrelated timeout classification and durable partial episodes. |
| `tests/cpu/environments/test_sandbox_batch.py` | Test lost-input infrastructure failure and isolated execution of later batch inputs. |
