# Eval budget: two hours per run

This page describes historical benchmark v1 and its recorded practice rehearsal. Use the README example for current
benchmark v2 runs. [Benchmark v2 example](README.md#running-the-evaluator) · [Measured results](EVIDENCE.md)

The original judged plan generates **152 items** from each evaluation seed, with one sample per item.
The four repair families have 35 items each and the PQ family has 12. Three seeds give 420 paired
ExploitFix episodes per model. The sealed archive supplies the overlap reference.
Two validated spare candidates per family replace dropped validations. After one retry, the generator
exits if it cannot fill a family.

```
PATCHPROOF_BASE_URL=http://<host>:8000/v1 \
python competition/patchproof/eval_patchproof.py --model <Hugging Face model ID> --seed <seed> --benchmark 1
```

| Setting | Judged default |
|---|---|
| Run cap (`--time_budget`) | 6000 s, twenty minutes spare inside two hours |
| Episode scheduling | One rolling pool for all 152 items |
| Concurrent episodes (`--concurrency`) | 32 |
| Grade budget | 60 s, plus 10 s kill slack |
| Episode stall guard | 1800 s; shortened if the process budget cannot fit startup and grading |
| Request timeout | 600 s per attempt |
| Serving capacity | `--max-num-seqs 64` |
| Target GPU (`run.hardware`) | H200 |
| Turns and token limits | Frozen evaluation contract described in [EVIDENCE.md](EVIDENCE.md#serving-and-decoding) |

The [documented server launch](README.md#serving-and-evaluation) sets `--max-num-seqs 64`.
`--wave_size` is an optional diagnostic split. The judged command leaves it unset.
`--full` scores the full archived dataset with three samples and no time budget.
`--no_fresh` selects the archived items explicitly.

The cap starts before fresh generation, validation and endpoint checks. The process
reserves 15 s for result merging. Each episode deadline is the smaller of 1800 s and
the process timeout less 30 s startup and 70 s grading reserve, with a 30 s floor.
A process killed at the cap contributes only finished partial trajectories; the summary
lists missing items. Aggregation rejects an incomplete judged seed.

## Sizing and observed runtime

The two-hour plan assumes roughly 14k tokens per base episode. Its sizing rule is
`episodes <= 0.5 * cap * aggregate_tokens_per_second / base_tokens_per_episode`.
152 episodes fit this rule at 710 aggregate tokens/s (rounded up). This is sizing
arithmetic, not a GPU measurement. Historical desktop generation/grade measurements
covered the earlier 30-item plan and do not establish the current H200 wall time.

The 12 Dec Modal practice rehearsal on H200 at concurrency 32 ran two models across three seeds.
Each cell completed all 152 items in 9.6–11.6 minutes of evaluator wall time with a ready inference server.
See [the rehearsal details](REPRODUCE.md).

## Contract, isolation and result integrity

The evaluator looks for `config.json`, `tokenizer_config.json` and `tokenizer.json` in the local Hugging
Face cache. It allows one 20-second Hub fetch unless `HF_HUB_OFFLINE` is set, then exits if the files
remain unavailable. The original contract resolves the BF16 model's `main` for this lookup. Use the
[cache preparation instructions](README.md#running-the-evaluator) to mount a dedicated cache, verify the
three files resolved through `main` against the measured snapshot and stage the pinned sealed reference
for offline use. The summary records the effective turn budget, contract hash, tokenizer source, seed, score
denominators and fault rates.

The endpoint is explicit (`--base_url`, `PATCHPROOF_BASE_URL` or `VLLM_SERVER_URL`),
and `/v1/models` must list the served name. A degraded generation run exits nonzero.
Agent workspaces stay isolated, and bubblewrap rejects hidden material under roots
bound into the agent jail. Public exports contain only the task's public surface and
sanitized verdicts and trajectories. No GPU or paid API execution is required for the
offline contract and export tests.

## Public exports

Every run writes `public_tasks.jsonl`, `public_verdicts.jsonl` and
`public_trajectories.jsonl` next to its private evidence. The publishable copy lives
under `<run>/public/runs/<run-name>/`, including an allowlisted summary. Only that
`public/` bundle belongs in the Results Space: the raw run directory contains
private tasks, prompts, reasoning and host paths. The private summary also carries
`dataset_tag`, the canonical public task/source SHA-256, `by_metric` and `by_family`.
Deadline-cut episodes retain their environment grade in both summary and public scores.
A judged run is expected to have `deadline_cut_rate == 0.0`. The private run summary and
same-model pooling without `--output_dir` report the rate. The private headline warns
when the rate is nonzero. Public trajectories carry per-episode `deadline_cut` flags.
The public summary and aggregate files omit the rate. Deadline cuts retain their grade
and can enter aggregation.

Combine base and tuned runs without a model call:

```
python competition/patchproof/eval_patchproof.py --aggregate <base-run> <tuned-run> --output_dir <empty-public-directory>
```

This writes `runs/`, `aggregate-base.json`, `aggregate-tuned.json` and
`paired_comparison.json`. Wilson intervals apply to fresh single-sample tasks;
repeated task samples use deterministic task-cluster bootstrap intervals. Paired
intervals use task-cluster bootstrap and exact McNemar counts. Only compatible,
complete seed pairs enter the pooled comparison. The export tests load this bundle
with the Results Space's actual `loaders.py`.

`grader_backend: modal` uses the single client in
`competition/patchproof/modal_grader_client.py`; it does not read another checkout.
Transport and service errors score zero and cannot satisfy a startup self-test.
The deployed service must return public case details for remote per-case display;
a coarse-only service reply is marked unavailable, never assigned invented cases.
