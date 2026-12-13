# Partner integrations

Code and aggregate results for the partner platforms that are not already visible elsewhere in `competition/patchproof/`. Nebius and Firecrawl code lives in `teacher_smoke.py` and `advisory/pipeline.py`; the Modal grader client is `modal_grader_client.py`, and the Modal launchers are in `competition/infra/` (see [Modal](#modal)).

Raw data is withheld. Saved episodes, raw verdicts, run logs, usage logs, keys, environment ids, policy ids and account data are not in this repository. Every key is read from the environment or from a file you name, never from this tree.

## Modal

Modal ran the SFT that produced the shipped SFT600 adapter, the merge to `gudman1/patchproof-gptoss20b-sft600-merged`, and every H200 evaluation session: base vs SFT600 on the held-out sets, the IFEval diagnostic with its strength copies, and the fresh advisory paired eval. The launchers are in [`competition/infra/`](../../infra/), at the module paths they ran from (`python -m competition.infra.<module>`).

| File | What it is |
|---|---|
| `modal_sft.py` | One bounded LoRA SFT job in a Modal Sandbox (H100 or H200, `hopper-1.3.0` image). Uploads a clean `git archive` of `--ref`, refuses a timeout ceiling above `--max-usd`, keeps the adapter in the Modal Volume `halo-sft-runs` under `runs/<run-id>/` and always terminates the Sandbox |
| `modal_merge.py` | Merges a GPT-OSS attention adapter into the base on bounded Modal CPU compute, checks the merged weights, and uploads to a private Hub repo |
| `h200_session.py` | One bounded H200 session: a vLLM server and a co-located evaluator. Steps include `serve`, `eval_sweep`, `adapter_sweep`, `bench`, `fresh_paired` (the 75-task fresh set, 4 seeds, base vs SFT600 at pinned revisions) and `strength`. `--dry-run` allocates nothing |
| `h200_workload.py` | The workloads `h200_session.py` runs inside the container: dataset sweeps, the lm-evaluation-harness benchmarks, the paired fresh eval and the strength profile |
| `scale_adapter.py` | Writes a strength-s copy of a LoRA adapter (every `lora_B` tensor times s, every other byte unchanged); the IFEval diagnostic served these copies |
| `run_eval.py` | Earlier one-GPU, one-to-three-seed evaluation launcher (Modal or HF Jobs); `h200_session.py` reuses its evaluator worker |
| `eval_runtime.py`, `launcher_runtime.py` | Shared pieces: the evaluator image and startup checks; source snapshots, secret redaction, compute ceilings from published rates, and run folders |
| `test_*.py` | CPU unit tests for the above. They mock Modal and the Hub, so nothing is allocated, uploaded or billed |

Credentials: `HF_TOKEN` comes from the environment, an untracked `.env` or your Hugging Face login, and Modal uses your Modal profile. The sessions read Hub models, and the private Fresh-75 task file, through an existing Modal secret holding `HF_TOKEN` (`--secret`, default `halo-hf`). The launchers never print a token: every log and run record is redacted.

The tests need the launcher client packages, kept apart from Halo's own environment:

```bash
uv run --python 3.12 --isolated --no-project --with huggingface_hub==2.6.0 --with modal==1.7.0 --with ruamel.yaml==0.19.1 --with PyYAML==6.0.3 --with cryptography==50.0.1 --with pytest==9.0.3 --with torch==2.13.0 --with safetensors==0.8.0 --with numpy==2.4.6 python -m pytest competition/infra -q
```

Withheld: the run receipts (`competition/infra/runs/`: run records, logs, session results), the billing pulls and their evidence files, the GRPO launchers (`hf_jobs_grpo.py`, `train_chain.py`, `grpo_preflight.py`), the GRPO grader service (`modal_grader.py`) and the early spike scripts. Spend and session counts are in `release/PLATFORMS-USED.md`.

Changes from the files as run:
- `h200_session.py`: since 12 Dec 2026 `fresh_paired` accepts a ref whose `data/advisory-fresh.jsonl` is either tracked with the predeclared SHA-256 (as on the refs the runs used) or pinned at that SHA-256 and 75 rows in `data/datasets.json`; when the file is not in the archive, the session downloads it from the pinned Hub revision before it goes offline, and the evaluator verifies the hash. The launcher's own hash in a new run record therefore differs from the recorded runs'.
- `run_eval.py`: `--bucket` (the private HF bucket for `--provider hf`) has no default and is required for that provider; it defaulted to a private bucket.
- `h200_session.py`, `h200_workload.py`: comments that named internal declaration notes now describe them instead.
- `test_run_eval.py`, `test_h200_session.py`: bucket and repo names in test data are placeholders, and one test covers the new `--bucket` check. Two `combined_worker` tests now redirect only the container paths (`/inputs`, `/outputs`), as a third test in the file already did, so they also pass on Linux, where the scratch folder is under `/tmp`. `test_launcher_runtime.py` checks line endings on `launcher_runtime.py` instead of a withheld spike script.
- Everything else is unchanged. The runs launched from commits of the private environment branch (`--ref`, default `patchproof-env` in `h200_session.py`); in this repository pass a commit of your own. The launchers read task files from that commit's `git archive`, never from the working tree (on a ref without the tracked Fresh-75 file, `fresh_paired` fetches the pinned Hub file, as above; the ref must still be an ancestor of `patchproof-env`). `fresh_paired` pins the SHA-256 of `configs/eval-contract-gptoss-20b.yaml`, which matches here, and of `data/advisory-fresh.jsonl`, which `data/datasets.json` pins here. The sweep sets (`advisory.jsonl`, `train-pq.jsonl`, `diag-sqli.jsonl`, `confirm-sqli.jsonl`, `harvest-protected.jsonl`) are not committed here: fetch them as `competition/patchproof/data/datasets.json` lists, then commit them on the ref you launch. Run folders are written under `competition/infra/runs/`, which is not in this repository.

## `white_circle/`

White Circle took part in two ways. Neither put White Circle into the shipped SFT600 model.

1. **GRPO reward term (training, not shipped).** In two short GRPO arms, White Circle's judge scored rollouts as a reward term of weight 0.1, next to the environment reward. The arms gave no consistent improvement and are not part of the submission.
2. **Offline patch-integrity measurement.** White Circle scored the final patches of 3,216 saved episodes (3,095 with a patch, 6,190 requests over two views). Its verdicts were compared with PatchProof's grader labels. This is measurement only: nothing here trained or selected a model.

| File | What it is |
|---|---|
| `grpo_reward_terms.effective.yaml` | The reward terms the GRPO trainer logged for both arms: weight 0.1, view `full`, region `us`. The environment and policy ids are placeholders. A record, not a launch config: the configs under `../configs/` keep the term commented out, and the 0.8 in those comments was never used |
| `wc_client.py` | White Circle client: inline policies, a pacer for the events rate limit, and a cost guard that stops on any spend above $0 |
| `policies.json` | The five-item patch-integrity checklist in three wordings (A terse, B precise, C strict) |
| `build_episodes.py` | Builds the scored episodes and the grader's labels from saved runs. It reads private evidence through `PATCHPROOF_EVIDENCE_ROOT`; its output is withheld because it holds task prompts and planted fixture values |
| `score.py` | Resumable scorer: one request per episode and view (`file`, `diff`) |
| `analyze.py` | Compares the verdicts with the grader labels and writes `tables.md` and `analysis.json` |
| `usage_report.py` | Prints the cost-guard usage log |
| `METHOD.md` | Data, checklist, request shape, cost guard, selection, commands |
| `RESULTS.md` | Results and limits. Headline: wording B in the diff view caught all 52 protected-data tampers the grader saw (test recall 35/35, precision 0.36) |
| `tables.md`, `analysis.json` | Every aggregate table that `analyze.py` produced |

Withheld: `episodes.jsonl` (task prompts and planted fixture values), `scores.jsonl` (raw verdicts), the scoring run log, `usage-log.jsonl` (workspace account usage), the synthetic probe and its output, and the private GRPO launcher. Changes from the files as run: keys are read from `WHITECIRCLE_API_KEY` and `WHITECIRCLE_ENVIRONMENT_ID` (or a dotenv file named by `WHITECIRCLE_ENV_FILE`) instead of a fixed local path; `build_episodes.py` reads the saved runs from `PATCHPROOF_EVIDENCE_ROOT` instead of fixed local folders; internal note names in comments and docs were replaced with descriptions.

## `openrouter/`

On 7 December, the base `openai/gpt-oss-20b` ran through OpenRouter on the 136-item headroom set, three seeds plus a 5-item smoke test. The calls were pinned to DeepInfra BF16, and grading ran locally. The run made 4,072 calls and cost $0.77 by OpenRouter's own per-response `usage.cost`.

| File | What it is |
|---|---|
| `or_proxy.py` | Local OpenAI-compatible front for OpenRouter. Only the proxy holds the real key; the eval process holds a dummy key. It appends each completion's usage and cost to a JSONL ledger |
| `or_headroom.sh` | One seed: starts the proxy, then runs `competition/patchproof/eval_patchproof.py` against it with `HALO_EVAL_EXTRA_BODY` pinning the provider |
| `or_headroom_all.sh` | The three seeds, one after another |
| `or_probe.sh` | Checks the eval's serving helpers against OpenRouter's health and model-list endpoints (sends no key) |

Keys: `OPENROUTER_KEY_FILE` (a file holding only the key) or `OPENROUTER_API_KEY`. `PYTHON` names the eval environment's interpreter, and ledgers go under `OR_RUNS_DIR` (default `~/pp-runs`). `headroom.jsonl` is fetched through `../data/datasets.json`. Changes from the scripts as run: machine-specific paths became the variables above, and the key comes from the environment or a named file instead of a local `.env`. The ledgers are not in this repository.
