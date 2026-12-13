# Reproducing SFT600

The shipped model `gudman1/patchproof-gptoss20b-sft600-merged` at revision `3efb2bd29265f4ad6fa6a1e0579c102397f5aa20` is checkpoint 600 of a 766-step LoRA SFT run on `unsloth/gpt-oss-20b-BF16` at revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`, merged into the base. To reproduce it, run the full 766-step schedule, keep `checkpoint-600` and merge it. Do not pass `--max-steps 600`: that shortens the cosine schedule to 600 steps and trains a different model.

Scoring the result is covered in [README.md](README.md#serving-and-evaluation). The training and merge commands use `--ref HEAD` to package the checked-out commit. The original training and merge refs below identify private pre-squash commits. Their Halo and scripts trees differ from the audited public squash by one bubblewrap line unused in those runs.

## One-command reproduction

Run from the checkout root. CPU verification needs Python 3.12 with `huggingface_hub` and `ruamel.yaml` available, as in the Halo runtime. It reads the public pinned archives anonymously or uses their verified cache files.

```sh
sh competition/patchproof/reproduce.sh verify
```

For a checkout without those packages, use the versions in `uv.lock`.

```sh
uv run --python 3.12 --isolated --no-project --with huggingface_hub==1.33.0 --with ruamel.yaml==0.19.1 sh competition/patchproof/reproduce.sh verify
```

This checks the six saved v2 cell summaries against the declaration and aggregate receipt. It cross-checks model totals by seed, metric and family and recomputes the exact two-sided sign p-values from the receipt's paired counts. Skeleton rows supply the paired family margins. The summaries omit per-item outcomes, deadline-cut rates and sandbox-fault rates, which the full run analysis checks. The command also checks the public task archive files against `datasets.json` and the SFT v2 files against their release checksums. Historical and private diagnostic results are outside this command. [V2 receipts](receipts/benchmark-v2-runs/) · [Aggregate receipt](receipts/benchmark-v2-result.json) · [Dataset checksums](data/README.md)

The CPU run printed the following output.

```text
Benchmark v2: 6 complete cells
ExploitFix@1: 139/420 -> 168/420, 67/38/315 wins/losses/ties, p=0.0060160815152493306
PQ-Ready@1: 0/36 -> 13/36, 13/0/23 wins/losses/ties, p=0.000244140625
Repair excluding ECB: 137/315 -> 162/315, p=0.015432364507309008
crypto_ecb: 2/105 -> 6/105, skeletons=6, item p=omitted, skeleton p=1.0
insecure_deserialization: 48/105 -> 48/105, skeletons=23, item p=1.0, skeleton p=1.0
path_traversal: 82/105 -> 97/105, skeletons=35, item p=0.005924612283706665, skeleton p=0.0192108154296875
pq_dsa_ecdsa: 0/36 -> 13/36, skeletons=6, item p=omitted, skeleton p=0.0625
ssrf: 7/105 -> 17/105, skeletons=29, item p=0.052478790283203125, skeleton p=0.11846923828125
ECB: +4 net passes, 6 merged passes on 1 skeleton
Public archives: 9 task files match SHA-256, byte size and row count in datasets.json
SFT v2: 6 release files match SHA-256
SFT600 inputs: 1521 teacher turns on 283 tasks, 1506 full replay rows and 208 pointers
PASS
```

For a new scored cell, use Linux with Docker, NVIDIA GPU access on an H200, and port 8000 free. Choose either model in the [serving instructions](README.md#serving-the-published-models) and one declared seed. The script stages the evaluator cache at the measured base revision, runs the pinned vLLM server on loopback and runs `finetune.eval_command` in the Halo Hopper image. The evaluator reads that cache offline and read-only, with a writable Hugging Face home inside its container for the dataset loader. The cache defaults to `$HOME/.cache/patchproof-eval-hf` and also holds the serving weights. Set `PP_EVAL_HF_HOME` to an absolute path on a volume with room for both models if needed. The script prints a new output directory under `/tmp` and stops the server on exit. A tokenless H200 run of this wrapper is pending. [Benchmark declaration](../BENCHMARK-V2-DECLARATION.md)

```sh
MODEL=gudman1/patchproof-gptoss20b-sft600-merged SEED=20270211 sh competition/patchproof/reproduce.sh eval
```

Each cell writes one run directory inside the printed output directory. Check a finished cell before using it. The check reads the raw run directory, because the public copy under `public/` omits the deadline-cut and sandbox-fault rates. It requires the declared model, role, seed, evaluation contract and item digest, 152 unique single-sample episodes, a complete headline status and zero generation errors, deadline cuts and sandbox faults. [Validity rules](benchmark_v2_analysis.py)

```sh
sh competition/patchproof/reproduce.sh check /tmp/patchproof-eval.XXXXXXXX/<run-directory>
```

After both models have run on all three seeds, one command checks the six run directories again and pools them with `eval_patchproof.py --aggregate`. It writes the public comparison bundle to an empty output directory and stops unless the pooled rows cover all three seeds, 420 paired repair episodes and 36 paired PQ episodes. A new run produces its own paired counts and p-values. Because sampling is not deterministic, they can differ from the recorded receipts that `verify` checks. [Aggregation and export rules](EVAL-BUDGET.md)

```sh
sh competition/patchproof/reproduce.sh aggregate <empty-output-directory> <six run directories>
```

For training, stage the inputs in [section 1](#1-inputs). The command checks both input hashes and invokes the documented Modal launcher on the committed checkout. The public route is `train --control`, using the replay prepared in [section 5](#5-training-reproduction-using-the-complete-replay-rows). The control omits the withheld replay rows, which also changes the trainer's replay split, and it runs a different schedule. It is a separate replication and does not verify the shipped v2 result. Use `train` only with the original complete replay, which needs the 208 withheld answers. A live training run needs a configured Modal account and uses paid compute. Add `--dry-run` to preview either plan.

```sh
sh competition/patchproof/reproduce.sh train --control --dry-run
```

## 1. Inputs

SFT600 trained on two JSONL files, staged by the launcher as `/inputs/dataset.jsonl` and `/inputs/replay.jsonl`:

| File | Rows | SHA-256 | Contents |
|---|---:|---|---|
| `patchproof-sft/train_v2.jsonl` | 1,521 | `a2112b012ab1b2e90aea08bcd8bdb3b139c23d2ba127848d58b8831e3f114c84` | Per-turn repair conversations from grader-verified teacher episodes on 283 tasks |
| `patchproof-sft/replay_v2.jsonl` | 1,714 | `dcc75d690b920195182b0c1065226c0a3221d3220c941de61ea3e467a5eab97f` | Base-model answers to GSM8K, MMLU auxiliary-train, Dolly and Glaive function-calling prompts |

[PatchProof SFT v2](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/tree/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf) is public and requires no token. The [release SHA-256 table](data/README.md#sft-v2-release-checksums) records all six files at revision 53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf. The table above records the original training inputs.

For row-level comparisons, serialize each row as sorted-key ASCII JSON with compact separators and a trailing LF, in file order. The canonical SHA-256 is `c4f14169ca4f6fdf5a6f18e45e82940236baad1875345d733517d57b253320ba` for the 1,521 SFT rows and `a87ef1169fddd75b39678ffb43bbf19f9f5b15b9bd6740a1fe269a61e8e06062` for the 1,708 replay rows that were complete in the earlier release, omitting its six pointers. The current release's 1,506 complete rows are a subset of them, with canonical SHA-256 `14e48a1a87062f7a001658cab7fe6b0c2bc6eb4bb39d86ff3984475bc67e510b`; `reproduce.sh train --control` checks its input against this hash.

The release `replay.jsonl` keeps all 1,714 row positions, but 208 rows (202 OpenBookQA-derived, four RACE-derived and two `aux_law_90s` rows from `cais/mmlu`) are text-free pointers, because their redistribution rights are restricted, unlicensed or unverified. The pinned revision (`53b220e3...`) is the only revision of the repository. An earlier release held the 202 OpenBookQA rows in full and withheld six; it was replaced when the history was squashed on 13 Dec 2026. The training data and the trained model are unchanged. Their provenance is in [receipts/mmlu-aux-provenance.json](receipts/mmlu-aux-provenance.json).

Rebuild the full replay file with [rebuild_pointers.py](rebuild_pointers.py). It rebuilds each withheld prompt from its pinned upstream revision, adds an answer, and writes the output only when every rebuilt row matches the original row's SHA-256:

```bash
# needs the hf CLI (huggingface_hub) and, for rebuild_pointers.py, the datasets package
hf download gudman1/patchproof-sft-v2 sft.jsonl --repo-type dataset --revision 53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf --local-dir patchproof-sft
hf download gudman1/patchproof-sft-v2 replay.jsonl --repo-type dataset --revision 53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf --local-dir patchproof-sft
sha256sum --check <<'SHA256'
a2112b012ab1b2e90aea08bcd8bdb3b139c23d2ba127848d58b8831e3f114c84  patchproof-sft/sft.jsonl
055bce538bb25b9a3d5344c96df3ead5fa138d7163fc4fd8d9b72c1ca5d0959d  patchproof-sft/replay.jsonl
SHA256
mv patchproof-sft/sft.jsonl patchproof-sft/train_v2.jsonl
# Check all 208 prompts against the public upstream data alone (needs no answers, writes nothing):
python competition/patchproof/rebuild_pointers.py --replay patchproof-sft/replay.jsonl --prompts_only
# Hash-matching rows need the original answers (the unwithheld replay file, which is not distributed):
python competition/patchproof/rebuild_pointers.py --replay patchproof-sft/replay.jsonl --answers original-replay.jsonl --output patchproof-sft/replay_v2.jsonl
```

The 208 answers were written by the base model, and no upstream dataset carries them. Regenerating them (`--base_url` and `--model unsloth/gpt-oss-20b-BF16` in place of `--answers`) uses greedy decoding, which is not bit-stable across GPUs and kernels, so a regenerated row can fail its hash check, and then nothing is written. Without the original answers, the reproducible public run is the v2 control in section 5.

The replay sources and revisions are pinned in [build_replay.py](build_replay.py).

| Dataset | Config / split | Revision | Rows |
|---|---|---|---:|
| `openai/gsm8k` | `main` / `train` | `740312add88f781978c0658806c59bc2815b9866` | 375 |
| `cais/mmlu` | `auxiliary_train` / `train` | `c30699e8356da336a370243923dbaf21066bb9fe` | 375 |
| `databricks/databricks-dolly-15k` | `train` | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | 375 |
| `glaiveai/glaive-function-calling-v2` | `train` | `e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac` | 589 (250 with a call, 339 without: 113 records repeated three times) |

ARC-derived prompts carry CC-BY-SA-4.0, and Dolly records carry CC-BY-SA-3.0. OpenBookQA has no published data licence (Hub card at revision `388097ea7776314e93a529163e0fea805b8a6454`: `license: unknown`; no licence file in the official zip; the Apache-2.0 licence on its GitHub repository covers only code; Hub PR 4 was rejected and discussion 7 is unanswered). Four RACE-derived prompts have non-commercial research terms, and two law prompts have unverified redistribution rights. The pointer release withholds all 208 of these prompts, 6.43% of the 3,235 staged input rows, and preserves their provenance. Their historical use is unchanged and withholding does not clear it.

The 167 ARC-derived rows stay in full with attribution and share-alike notices on the dataset card. [Pinned ARC card](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md), [OpenBookQA card](https://huggingface.co/datasets/allenai/openbookqa), [Row provenance](receipts/mmlu-aux-provenance.json)

## 2. Training

Run from the checkout root with a Modal account. The launcher [competition/infra/modal_sft.py](../infra/modal_sft.py) uploads the committed source of `--ref`, uploads the two input files, applies its overrides to the recipe and trains on one H200 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. This is SFT600's launch, rebuilt from its receipts (run `modal-sft-20261208-050213-d4ddb412`). The receipts record `--ref 12a135a54c8a8c8cf532d6c7647d6684caa2364d` (historical private ref), the H200, `--timeout-seconds 4400`, `--max-usd 7.2` and `save_steps: 100`. No verbatim command line was stored. The two input paths are inferred from the staged `/inputs/dataset.jsonl` and `/inputs/replay.jsonl`, which the launcher creates only from `--dataset-jsonl` and `--replay-jsonl`. SFT600 ran an earlier copy of this launcher, which differed only in detaching from the Modal app, in recording a lost connection, and in leaving `PYTORCH_CUDA_ALLOC_CONF` unset:

The launcher sends no Hugging Face credential to Modal unless you pass `--secret` (a named Modal secret) or `--hf-token-from-host`. The public base, inputs and recipe need none; only a private adapter upload (`--hf-repo`) does.

```bash
uv run --python 3.12 --isolated --no-project --with huggingface_hub==2.6.0 --with modal==1.7.0 --with ruamel.yaml==0.19.1 --with PyYAML==6.0.3 python -m competition.infra.modal_sft --ref HEAD --config competition/patchproof/configs/sft-warmstart-gptoss-20b-patchproof-lora-h200.yaml --dataset-jsonl patchproof-sft/train_v2.jsonl --replay-jsonl patchproof-sft/replay_v2.jsonl --gpu H200 --save-steps 100 --timeout-seconds 4400 --max-usd 7.2
```

Add `--dry-run` first to write the plan without starting anything. On 12 Dec 2026 a dry run from the audited public squash with `--ref HEAD` produced a config equal, key by key and in order, to the SFT600 receipt [receipts/sft600-effective-config.json](receipts/sft600-effective-config.json) once the run ID in `output_dir` is substituted. The committed receipt's SHA-256 is `53ab12c79179a555a850f21e28f548db0c8a3691b6f7e2e8a3de1a4ea8c4a656`, and the dry run's config, written the same way, hashes to the same value. (`cc669ca2171fbbbf0a28eb231a4f556652728a990ae2200622174f1f5cf8bc3c` is the same file with CRLF line endings, the form our internal control-run receipt compared against.) On 13 Dec 2026 the recipe gained one key, `model_revision: 5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`, so a dry run now writes that key second; without it the config still equals the receipt key by key and hashes as above.

The launcher changes the recipe as follows: the two staged inputs, `save_steps: 100` (from `--save-steps`; the recipe says 50), `eval_strategy: "no"`, `report_to: "none"`, no Hub push and `generate_eval_examples: false`. The rest comes from the recipe: LoRA rank 32, alpha 64 on `q_proj`, `k_proj`, `v_proj` and `o_proj`; maximum length 8,192 without packing; batch 1 with gradient accumulation 8; 2 epochs; learning rate 5e-5, cosine, 32 warmup steps; at most 8 checkpoints kept; loss on the last assistant turn only. The config sets no seed, so the trainer default 42 applies. SFT600's recipe named no base `model_revision`, so the launcher recorded what `unsloth/gpt-oss-20b-BF16`'s `main` pointed to at launch: `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`. The recipe now pins that revision, so a rerun trains from the same snapshot even if `main` moves.

What the run produces:

- Halo splits each input file separately at test fraction 0.05 and seed 42: 3,235 rows become 3,072 train and 163 test rows.
- Preprocessing rejects 10 rows (the trainer log reports `Filtered out 10/3235`), which leaves `Num examples = 3,062` and `Total optimization steps = 766`.
- Checkpoints are saved every 100 steps to `runs/<run_id>/checkpoints/checkpoint-<step>` on the Modal volume `halo-sft-runs`. With `save_total_limit: 8`, `checkpoint-600` is kept.
- The run fails unless training reaches its final planned step, and then copies the final adapter to `runs/<run_id>/adapter`. SFT600 is not that final adapter; it is `checkpoint-600`, at epoch 1.567 ([receipts/sft600-trainer_state.json](receipts/sft600-trainer_state.json): `global_step` 600, `max_steps` 766).

The SFT600 client receipt records `failed` with `gaierror: [Errno 11001] getaddrinfo failed`: the local client lost its network connection and its log ends at step 564 of 766, while the sandbox kept training on Modal. Checkpoint 600 was saved and later merged. The control run in section 5 used `--timeout-seconds 5400 --max-usd 9` and finished all of its 764 steps in under an hour of training.

## 3. Merge

```bash
uv run --python 3.12 --isolated --no-project --with huggingface_hub==2.6.0 --with modal==1.7.0 --with ruamel.yaml==0.19.1 --with PyYAML==6.0.3 python -m competition.infra.modal_merge --ref HEAD --adapter-path "runs/${RUN_ID:?set the training run ID}/checkpoints/checkpoint-600" --hf-repo "${MERGED_REPO:?set owner/private-repository}" --secret "${MODAL_SECRET_NAME:?set the Modal secret name}" --max-usd 2
```

[competition/infra/modal_merge.py](../infra/modal_merge.py) runs Halo's `scripts/after_training/merge_peft_adapters.py --streaming` on Modal CPU (4 cores, 80 GiB) against the adapter's recorded base revision. It refuses to upload unless:

- the merged weight keys, shapes and stored dtypes equal the BF16 base;
- the attention sinks stay bit-exact;
- every LoRA target changed;
- the destination repository is private.

SFT600's merge was `modal-merge-20261208-085120-adac8f92` at historical private ref `ab2b876c9597a40aefadf96a1b60d543a668f745`. It used base revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`, 411 tensors, 20,914,757,184 weight elements, uploaded as revision `3efb2bd29265f4ad6fa6a1e0579c102397f5aa20`. For a new merge, set `MERGED_REVISION` to the full revision recorded by the merge receipt and follow the [private merge serving steps](README.md#serving-a-private-merge). Stage the exact snapshot with authorized Hub access on the host. The server reads the local snapshot from a read-only mount and uses your private repository ID as the served name.

## 4. Evaluation

Follow the [evaluation steps](README.md#running-the-evaluator) for each pinned full model at seeds 20270211, 20270212 and 20270213. Use `--benchmark 2` at concurrency 32 with the frozen contract digest. The declared v2 ExploitFix@1 is 139/420 for base and 168/420 for the merged checkpoint. PQ-Ready@1 is 0/36 and 13/36. [V2 evidence and recorded-cell analysis](EVIDENCE.md#pre-registered-benchmark-v2)

Historical benchmark v1 used `--benchmark 1` at seeds 20270101–03 and scored 113/420 and 170/420 for ExploitFix@1. The 12 Dec stock-image practice run reported 113/420 and 180/420. Sampling is at temperature 1.0, one sample per item, so exact scores from new inference calls may vary. The historical evaluator ref 55ad112f is private pre-squash provenance.

## 5. Training reproduction using the complete replay rows

After downloading the release in section 1, keep its complete replay rows and write the input path used by the training command. The current release has 1,506. The control run recorded below used the earlier release's 1,708 rows and omitted six; omitting all 208 is a different, unmeasured control.

```bash
python -c "import json; from pathlib import Path; source = Path('patchproof-sft/replay.jsonl'); rows = [line for line in source.read_text(encoding='utf-8').splitlines() if line.strip() and 'withheld' not in json.loads(line)]; assert len(rows) == 1506, len(rows); Path('patchproof-sft/replay_v2.jsonl').write_text('\n'.join(rows) + '\n', encoding='utf-8')"
```

Use the command in section 2 with `--timeout-seconds 5400 --max-usd 9`. The control run starts from 3,229 rows, filters 10 in preprocessing after the test split, and so has 3,056 training examples and 764 optimization steps. We ran this as a replication control (with `--timeout-seconds 5400 --max-usd 9`), merged its checkpoint 600 at historical private ref `ab2b876c` and scored it with the same harness: run `modal-sft-20261211-211931-59ce4d86`, merge `modal-merge-20261211-223436-80a2bc7e`, session `h200-20261211-223713-437560-55ad112f`. On historical benchmark v1 it scored 179/420 ExploitFix@1 (56, 64 and 59 per seed) against the recorded SFT600's 170/420. A paired bootstrap 95% interval for the control minus base is +0.098 to +0.219, so the gain reproduces without those six rows. This control ran before the OpenBookQA rows were withheld and was not re-run without them. The control is not the shipped model.
