# PatchProof evidence

The detail behind [SUBMISSION.md](../SUBMISSION.md): run receipts, serving, training, decoding, sensitivity checks and
the diagnostics that bound the claim. The [model card source](../cards/MODEL_CARD.md) summarizes the same evidence.

## Pre-registered benchmark v2

The [aggregate receipt](receipts/benchmark-v2-result.json) and [six cell summaries](receipts/benchmark-v2-runs/) record
the COMPLETE comparison declared [before launch](../BENCHMARK-V2-DECLARATION.md). Both pinned full models ran at
concurrency 32 on separate H200 sessions with identical evaluator settings. The launch commit was `68906fa5`. Base
weights were pinned at `5a6fe4c0` and the shipped merge at `3efb2bd2`. Each cell scored 152 items in 152 episodes with
zero generation errors, deadline cuts and sandbox faults. The base session was `h200-20261212-182423-713145-68906fa5`,
and the merged session was `h200-20261212-182425-828389-68906fa5`.

The declared **ExploitFix@1** primary is **139/420 to 168/420** (33.10% to 40.00%, +6.90 percentage points),
with 67 merged wins, 38 losses and 315 ties, exact two-sided sign p = 0.0060160815152493306 (merged higher).
The secondary **PQ-Ready@1** result is **0/36 to 13/36**, with 13 wins, 0 losses and 23 ties,
pooled p = 0.000244140625. Both tests pair by seed and task and drop ties. The PQ skeleton comparison gives
p = 0.0625 across its six reused skeletons.

| Seed | Repair base | Repair merged | Repair wins/losses/ties | PQ base | PQ merged | PQ wins/losses/ties |
|---|---:|---:|---:|---:|---:|---:|
| 20270211 | 50/140 | 54/140 | 21/17/102 | 0/12 | 3/12 | 3/0/9 |
| 20270212 | 45/140 | 52/140 | 20/13/107 | 0/12 | 6/12 | 6/0/6 |
| 20270213 | 44/140 | 62/140 | 26/8/106 | 0/12 | 4/12 | 4/0/8 |

| Family | Base | Merged | Item wins/losses/ties | Item sign p | Skeletons merged/base higher/tied | Skeleton sign p |
|---|---:|---:|---:|---:|---:|---:|
| crypto_ecb | 2/105 | 6/105 | 5/1/99 | Omitted (fixed pool) | 1/1/4 | 1.0 |
| insecure_deserialization | 48/105 | 48/105 | 25/25/55 | 1.0 | 8/8/7 | 1.0 |
| path_traversal | 82/105 | 97/105 | 21/6/78 | 0.005924612283706665 | 15/4/16 | 0.0192108154296875 |
| pq_dsa_ecdsa | 0/36 | 13/36 | 13/0/23 | Omitted (fixed pool) | 5/0/1 | 0.0625 |
| ssrf | 7/105 | 17/105 | 16/6/83 | 0.052478790283203125 | 11/4/14 | 0.11846923828125 |

The declared repair sensitivity excluding ECB is **137/315 to 162/315** (62 wins, 37 losses, 216 ties,
p = 0.015432364507309008). Path traversal adds 15 of the 29 net repair passes. Deserialization is flat.
All six merged ECB passes are in skeleton `afdfd9a43186`, where counts are 1/17 to 6/17. The other net ECB change is
one lost pass in another skeleton. ECB and PQ migration each reuse a fixed six-skeleton pool across seeds. The analysis
omits individual family item-level p-values for them and retains the declared pooled PQ test. The aggregate receipt
contains every skeleton row. SSRF's item and skeleton sign tests both exceed 0.05.

The local reanalysis of the stored cells reproduces the aggregate receipt. A fresh inference run matches the declared
protocol when configured as in [the package guide](README.md#running-the-evaluator). Sampling can change the realized scores.
`sh competition/patchproof/reproduce.sh verify` cross-checks the six cell summaries against the aggregate receipt and
recomputes the p-values from its paired counts. [Reproduction](REPRODUCE.md#one-command-reproduction) ·
[Overlap audit](CONTAMINATION.md)

### Logged-out replication, 13 Dec 2026

We ran the declared test once more on Modal H200s with `competition/infra/h200_session.py --no-hf-secret`: no Modal
secret, no Hugging Face token in any CPU or GPU container, and an empty Hub cache at start, each checked in-container
before the run. It used launch commit `68906fa5`, the image derived from `vllm-0.32.0-1.3.0` (the Modal image ID was not
captured), the same seeds and the same pinned revisions. Every cell scored 152/152 items with zero generation errors
and deadline cuts. This replicates the declared test. It does not replace the declared numbers above.

| Seed | Repair base | Repair merged | Repair wins/losses/ties | PQ base | PQ merged |
|---|---:|---:|---:|---:|---:|
| 20270211 | 48/140 | 55/140 | 22/15/103 | 0/12 | 4/12 |
| 20270212 | 43/140 | 61/140 | 31/13/96 | 0/12 | 5/12 |
| 20270213 | 53/140 | 61/140 | 24/16/100 | 0/12 | 4/12 |
| Pooled | 144/420 | 177/420 | 77/44/299 | 0/36 | 13/36 |

The exact two-sided sign test gives p = 0.0034509399701825563 for ExploitFix@1 (merged higher) and
p = 0.000244140625 for PQ-Ready@1. Per-family results are noisy secondary results: insecure deserialization gave
p = 0.033 and path traversal p = 0.60 in the replication, the reverse of the declared run. Repair cell counts moved by
1 to 9 items, as expected when sampling at temperature 1.0.
[Paired result](receipts/benchmark-v2-rerun-result.json) ·
[Per-arm aggregates and container token checks](receipts/benchmark-v2-rerun/)

## Historical benchmark v1 held-out generated families

Eight evaluator summaries, copied unchanged from the run folders into [receipts/heldout-runs/](receipts/heldout-runs/).
Every run used contract SHA-256 `9ac183ac`, scored all 152 items (140 ExploitFix@1, 12 PQ-Ready@1) and recorded
0 generation errors and 0 sandbox faults. The historical evaluator named every summary file `-base-`; the `model`
field inside each file identifies the model, and the copies are named by it. The receipt headline's
“35 per family” is a cap. Four repair families have 35 items each and the sealed PQ family has 12.

The [results viewer](https://gudman1-patchproof-results.static.hf.space/index.html) charts these aggregates.
Per-episode records and an item-level pairing for these historical runs are not published; the run folders are
retained privately.

| File | Run | Model | Seed | Concurrency | ExploitFix@1 | PQ-Ready@1 |
|---|---|---|---:|---:|---:|---:|
| `seed20270101-base-c32.json` | `h200-20261209-065146-396376` | unsloth/gpt-oss-20b-BF16 | 20270101 | 32 | 41/140 | 0/12 |
| `seed20270101-sft600-c32.json` | `h200-20261209-065146-411223` | gudman1/patchproof-gptoss20b-sft600-merged | 20270101 | 32 | 53/140 | 4/12 |
| `seed20270102-base-c32.json` | `h200-20261209-081204-550042` | unsloth/gpt-oss-20b-BF16 | 20270102 | 32 | 33/140 | 0/12 |
| `seed20270102-sft600-c32.json` | `h200-20261209-081207-590057` | gudman1/patchproof-gptoss20b-sft600-merged | 20270102 | 32 | 64/140 | 3/12 |
| `seed20270103-base-c32.json` | `h200-20261209-081204-550042` | unsloth/gpt-oss-20b-BF16 | 20270103 | 32 | 39/140 | 0/12 |
| `seed20270103-sft600-c32.json` | `h200-20261209-081207-590057` | gudman1/patchproof-gptoss20b-sft600-merged | 20270103 | 32 | 53/140 | 6/12 |
| `seed20270101-base-c64.json` | `h200-20261209-065146-396376` | unsloth/gpt-oss-20b-BF16 | 20270101 | 64 | 37/140 | 0/12 |
| `seed20270101-sft600-c64.json` | `h200-20261209-065146-411223` | gudman1/patchproof-gptoss20b-sft600-merged | 20270101 | 64 | 58/140 | 6/12 |

Pooled at concurrency 32: ExploitFix@1 113/420 (0.269) for base and 170/420 (0.405) for SFT600; PQ-Ready@1 0/36 and
13/36. The concurrency-64 runs are a pre-declared replicate, reported separately. Base and SFT600 ran in separate,
identically configured H200 sessions. Evaluator ref `55ad112f` identifies the private pre-squash source.
Use the checked-out evaluator in the public squash. These runs served each repository's
`main` without a revision pin. The SFT600 repository has a single weight upload, `3efb2bd2`. The base repository's
`main` has been `5a6fe4c0` since 5 October 2026, and the base runs' evaluator logs load its config from that snapshot;
the server's own weight resolution was not logged. Reruns pin the base at `5a6fe4c0` as below.

Of the 57 additional repair passes, 46 come from crypto_ecb; the other 315 repair attempts per model gain 11
(insecure_deserialization +5, ssrf +6, path_traversal 0). An earlier two-run comparison at seed 20270101 had paired
task wins/losses/ties 52/27/61, exact two-sided sign test p = 0.0066; that p-value does not belong to the
three-seed mean.

The post hoc item-level exact two-sided sign test pairs identical items by seed and task and drops ties.
ExploitFix@1 has 112 wins, 55 losses and 253 ties (p = 0.0000122). PQ-Ready@1 has 13 wins,
0 losses and 23 ties (p = 0.000244). ECB accounts for 52 wins, 6 losses and 47 ties
(p = 0.000000000316). The other three repair families together have 60 wins, 49 losses
and 206 ties (p = 0.338).

Across all six historical headline and confirmation seeds, the historical generator reuses the same six
layouts within ECB and the same six within PQ migration. These item-level p-values assume independent
pairs. They do not measure transfer to independently drawn layouts.

Explicit patch submission over the same 456 episodes per model (the `submitted` counts in the six concurrency-32
summaries) rises from 40/456 to 383/456. ExploitFix@1 grades the final workspace when no patch was submitted, so
submission alone does not establish correctness or explain the gain.

Over those episodes, 178 base runs and 15 SFT600 runs ended on a malformed tool call written as plain text.
These counts apply to the model and serving/parser stack together.

## Historical v1 stock-image practice rehearsal (12 Dec)

The documented serving arguments and judge command ran on stock Halo images with a token used to
stage the sealed reference. The [pinned eval archive](https://huggingface.co/datasets/gudman1/patchproof-eval-tasks/tree/b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce) is now public without a token. All six cells scored all 152 items in 9.6 to 11.6 minutes per cell, without
generation errors, sandbox faults or deadline cuts. The base and merged SFT600 scores are recorded here
as a reproducibility check.

| Seed | ExploitFix@1 base | ExploitFix@1 merged | PQ-Ready@1 base | PQ-Ready@1 merged |
|---|---:|---:|---:|---:|
| 20270101 | 40/140 | 67/140 | 0/12 | 7/12 |
| 20270102 | 37/140 | 60/140 | 0/12 | 6/12 |
| 20270103 | 36/140 | 53/140 | 0/12 | 6/12 |
| Pooled | 113/420 | 180/420 | 0/36 | 19/36 |

## All-family development gate (8-9 Dec)

The 408-item gate includes trained families, with 24 items per family and a single draw at seed
20270101. Base run `h200-20261208-020100-622771` and merged SFT600 run
`h200-20261209-093757-495257` used the same decoding contract and reported zero generation errors
and sandbox faults. The historical grader revisions differ in CPU-timeout verification. This gate
measures behavior across the training environment as well as held-out families. All family cells are
in [the manifest](../submission.yaml).

| Metric | BF16 base | SFT600 merge |
|---|---:|---:|
| ExploitFix@1 | 192/336 | 211/336 |
| PQ-Ready@1 | 1/72 | 46/72 |
| ExploitFix@1 on SQL injection | 24/24 | 18/24 |

## Historical v1 confirmation on untouched held-out seeds (12 Dec)

The confirmation session followed a predeclared rule for choosing between SFT600 and two later training variants
(Amendment 2 of the fix declaration). It ran on three held-out seeds that no model had been evaluated on, 20270104, 20270105 and 20270106, in one H200 session,
`h200-20261212-050634-559958-24e5ede9`. Separately, a prior adapter-strength development draw on
historical v1 seed 20270101 scored 30/140 ExploitFix and 0/12 PQ for base, and 51/140 and 7/12 for the
checkpoint-600 adapter. That draw is excluded from all means above and below. One vLLM 0.32.0 server held
the confirmation base `unsloth/gpt-oss-20b-BF16` at
`5a6fe4c0` and SFT600 as its checkpoint-600 LoRA adapter (`adapter_model.safetensors` SHA-256 `c905bc5f`), with the
replication control and two finalist model variants as adapters on the same base. Every model was graded on byte-identical
sealed items under contract `9ac183ac` at concurrency 32. No held-out, SQLi or IFEval cell recorded a generation
error, execution error, sandbox fault or deadline cut. Receipts:
[receipts/g3-confirmation-20261212.json](receipts/g3-confirmation-20261212.json) (finalist terms, decision,
prediction) and [receipts/g3-sft600-vs-base.json](receipts/g3-sft600-vs-base.json) (base and SFT600 figures and the
paired tests below, computed from the session's saved outputs with the ship rule's own loaders).

| Model | ExploitFix@1 | PQ-Ready@1 |
|---|---:|---:|
| Base | 137/420 (0.326) | 0/36 |
| SFT600 | 173/420 (0.412) | 19/36 (0.528) |
| Replication control (same recipe, clean inputs) | 172/420 (0.410) | 15/36 (0.417) |
| Finalist 1, coverage arm, checkpoint 600 | 204/420 (0.486) | 31/36 (0.861) |
| Finalist 2, SFT600 at adapter strength 0.5 | 166/420 (0.395) | 8/36 (0.222) |

This session served SFT600 as its LoRA adapter. The historical v1 headline runs used the shipped merged repository.
The declared adapter-against-merged check matched the first 64 greedy tokens on 12 of 20 prompts against an
18 of 20 bar. It passed only on the amended ordinal tests (a byte-identical adapter copy matched its source
on 17 of 20). In the first rehearsal both identity checks scored 11 of 20 and no evaluation was scored.
The declared retry opened with a determinism control. Comparisons with the historical v1 headline seeds cross serving forms.

The ship rule compares candidates with SFT600 only; the SFT600-against-base comparison below is reported, not
declared. Paired against base (item-level exact two-sided sign test, ties dropped, one pair per seed and task): ExploitFix@1 wins/losses/
ties 110/74/236, p = 0.0097; PQ-Ready@1 19/0/17, p = 0.0000038. Per seed, ExploitFix@1 base and SFT600: 20270104
35/140, 56/140; 20270105 52/140, 49/140; 20270106 50/140, 68/140. PQ-Ready@1 base 0/12 on every seed, SFT600 8, 5
and 6 of 12.

The gain again comes from crypto_ecb, and on these seeds the other three repair families net slightly negative:

| Family (105 episodes each) | Base | SFT600 | Wins/losses/ties | p |
|---|---:|---:|---:|---:|
| crypto_ecb | 29 | 74 | 54/9/42 | 6.1e-9 |
| insecure_deserialization | 20 | 30 | 20/10/75 | 0.099 |
| path_traversal | 51 | 39 | 21/33/51 | 0.13 |
| ssrf | 37 | 30 | 15/22/68 | 0.32 |

Against the historical v1 headline seeds, base is higher here (0.326 against 0.269) and SFT600 about the same (0.412 against
0.405), so the pooled gain is +8.6 points rather than +13.6. The replication control and SFT600 had similar pooled
ExploitFix@1 rates (172/420 and 173/420). There were 159 discordant pairs (80 SFT600 wins and 79 losses), plus 261
ties (p = 1.0). PQ-Ready@1 was 15/36 for the control and 19/36 for SFT600. SQLi was 160/192 and 172/192, with
26 and 15 protected-data rejections respectively.

Ship decision: SFT600 ships. Finalist 1 fails the IFEval veto (135/200 against SFT600's 148/200 on prompts 1-200 at
16,384 tokens, and 221/341 against 232/341 on prompts 201-541) and the SQLi term (148/192 against 172/192, 28
protected-data rejects against 15). Finalist 2 fails PQ-Ready@1 (8/36 against 19/36) and the unrelated-family veto
(crypto_ecb wins/losses 17/41, p = 0.0022; pq_dsa_ecdsa 3/14, p = 0.013). Both failures rest on complete cells, so
the missing Fresh-75 seed (below) cannot change the outcome.

Pre-declared prediction (reported, not a ship term): the coverage arm beats the replication control by at least 10
points on deserialization, path traversal and SSRF pooled. It held: 144/315 against 108/315, +11.4 points, wins/
losses 84/48, p = 0.0022. On crypto_ecb, the coverage arm scored 60/105 and the control 64/105. The difference was
statistically inconclusive (coverage wins/losses/ties 20/24/61, p = 0.6516). The coverage arm is not shipped.

## Serving and decoding

Both models are served by the keyless Halo vLLM image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` with
the `gpt_oss_text` tool parser and the `openai_gptoss` reasoning parser. The Halo serving
image contains both parser plugins, the Harmony compatibility patch and the reasoning-budget completion patch.
In the recorded benchmark v2 runs, the evaluator used `/usr/local/evalenv/bin/python` in the same container as vLLM,
sharing 20 CPUs. The documented judge path uses `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for evaluation.
The 12 Dec historical v1 practice rehearsal used that image and measured 113/420 for base and 180/420 for merged SFT600.
[Evaluator runtime](../infra/eval_runtime.py) · [Serving instructions](README.md#serving-and-evaluation)

For base, use `unsloth/gpt-oss-20b-BF16` as model and served name, with
revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` in `--revision` and `--tokenizer-revision`. That BF16 distribution
is the only evaluation base; no scored evaluation of the official `openai/gpt-oss-20b` distribution is claimed.
SFT600 is `gudman1/patchproof-gptoss20b-sft600-merged` at weight revision `3efb2bd29265f4ad6fa6a1e0579c102397f5aa20`.
Both serving commands pass the checkout's `jinja-templates/gpt-oss/gpt-oss-harmony.jinja` as `--chat-template`.
Halo's template JSON-encodes tool results. The native BF16 base template renders string tool results as raw
text. The recorded scores used the Halo override for both models.

The server keeps each model's `generation_config.json`. The evaluator sends the frozen contract
[`configs/eval-contract-gptoss-20b.yaml`](configs/eval-contract-gptoss-20b.yaml) with every request, identically for
both models. Temperature is 1.0 and top_p is 1.0. The turn budget is 12,288 generated tokens, with
4,096 reserved when computing the 8,192 reasoning-token cap sent to vLLM as `thinking_token_budget`.
The resulting reasoning cap and the turn total govern generation. The run allows 20 turns,
128,000 episode tokens, stop token `<|call|>` and one sample per original judged item. Benchmark v2 evaluation
took 690.8–821.1 seconds per seed against a ready H200 inference service, excluding startup.

For the judges' general-capability checks, use temperature 1.0, top_p 1.0 and
`thinking_token_budget: 8192` with a 16,384-token generation limit, the same Harmony template,
the `openai_gptoss` reasoning parser and no tool-call stop. These settings match IFEval arm C.
The Halo reasoning parser is required for capped requests, and repair also requires the `gpt_oss_text`
tool parser with automatic tool choice. Missing parsers can cause HTTP 400 on cap or tool requests even
when the model-name check succeeds. A repair run with generation errors exits with status 3.

## Training

The recipe is [`configs/sft-warmstart-gptoss-20b-patchproof-lora-h200.yaml`](configs/sft-warmstart-gptoss-20b-patchproof-lora-h200.yaml).
The Modal launcher `competition/infra/modal_sft.py` overrode `save_steps=100`, `eval_strategy=no`, `report_to=none` and
`generate_eval_examples=false`, and staged the inputs as `/inputs/dataset.jsonl` and `/inputs/replay.jsonl`; the
effective configuration is [receipts/sft600-effective-config.json](receipts/sft600-effective-config.json).

The 3,235 input rows were 1,521 per-turn repair rows from grader-verified teacher episodes on 283 tasks of 12
families, plus 1,714 replay rows. Halo's split (test fraction 0.05, seed 42) assigned 3,072 rows to train and 163 to
test; preprocessing rejected 10 and kept 3,062 training examples. The local client disconnected at step 564; the
recovered trainer state, [receipts/sft600-trainer_state.json](receipts/sft600-trainer_state.json), records global
step 600 of 766 scheduled steps (epoch 1.57 of 2), and the completed merge used checkpoint 600. The training seed
is the inherited default 42.

208 replay rows (202 OpenBookQA, four RACE-derived, two `aux_law_90s`) have restricted, unlicensed or unverified redistribution rights. The release dataset uses text-free pointers for those rows. The training data and the trained model are unchanged. [Replay provenance](receipts/mmlu-aux-provenance.json)

[PatchProof SFT v2](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/tree/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf) is public and requires no token. The [release SHA-256 table](data/README.md#sft-v2-release-checksums) covers all six files at revision 53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf. The separate [training task archive](https://huggingface.co/datasets/gudman1/patchproof-train-tasks/tree/1fffa8a950bcbed656ae3ad78135535a22edce18) is also public without a token.

## Fresh advisory-derived fixtures (Fresh-75)

The Fresh-75 archive stays private as held-out data. The judged v2 rerun uses the public sealed reference for overlap screening.

75 fixed advisory-derived tasks, four draws per task per model (master seeds 11, 22, 33, 44), base
`unsloth/gpt-oss-20b-BF16` at `5a6fe4c0` against the merged SFT600 at `3efb2bd2`. Decoding used the repair
contract above. SFT passes 208/300 (0.693) and base
197/300 (0.657): mean paired task difference +0.037, 95% paired-task bootstrap interval [-0.020, +0.093]. Task
wins/losses/ties are 20/14/41; the pre-declared exact two-sided sign test gives p = 0.392. Transfer is
inconclusive, not equivalence. Receipt: [receipts/fresh75-analysis.json](receipts/fresh75-analysis.json).

The 12 Dec confirmation session re-ran Fresh-75 with SFT600 as the adapter. Seeds 11, 22 and 33 completed for base and
SFT600; seed 44 never started because the local client lost its Modal connection. Scored by the Fresh declaration's
rule (a truncated attempt scores 0; raw graded passes are base 145 and SFT600 164), over the three complete seeds SFT600
passes 164/225 (0.729) and base 141/225 (0.627); task wins/losses/ties 26/14/35, p = 0.081, again inconclusive. It
re-draws the same 75 tasks and master seeds as the declared run, so the two are not pooled.

The [ship-rule receipt](receipts/g3-confirmation-20261212.json) reports SFT600's 164 passes over the
300 planned attempts and marks the census incomplete because seed 44 never ran. The 164/225 above
uses the three complete seeds.

## Real CVE trial 1 (exploratory)

Pre-declared and run on 13 Dec 2026 on 8 real, already-fixed advisories in 6 Python packages, with 4 attempts per model and about $4.84 of compute. Primary passes were 8/32 for base and 6/32 for the tuned model, and strict passes were 0 and 0. Trained families (5 CVEs): 1/20 and 1/20. Unseen classes (3 CVEs): 7/12 and 5/12. The tuned model called `submit_patch` in 12 of 32 attempts and base in 0, and all of base's passes came from the declared final-workspace fallback. A harness deviation is disclosed: bare errors for unknown tool arguments account for 145 of base's 154 tool errors. The trial is too small to show that either model is better at real-world patching, and transfer to real codebases is not shown. A planned v2 with harness parity and a 40-turn budget was stopped before any model call, because only 5 new trained-family CVEs gated. Receipts and per-CVE tables: [cve_trial/RESULTS.md](cve_trial/RESULTS.md), [declaration](cve_trial/DECLARATION.md).

## Historical v1 grader probes and sensitivity check

ExploitFix@1 fails any patch that raises ValueError on a call the hidden tests treat as non-attack. An audit identified
three compatibility probes the prompts do not state, in ECB, deserialization and path traversal. On a provisional
99 of 140 items, all 74 Claude Opus 5.5 failures were such rejections, with no exploit recorded as succeeding; its 0.253 does not rank it
below our 20B. Excusing the first two by a post-hoc rule, frozen for later comparisons, with each excused episode
re-run so every exploit must still be blocked, gives Opus 0.778, base 0.307, SFT600 0.471 (seed 20270101); also
excusing the path-traversal probe gives 1.000, 0.407 and 0.621. Over seeds 20270101-03, base moves from 0.269 to 0.302 and 0.410,
and SFT600 from 0.405 to 0.467 and 0.614. A patch that rejects everything passes 0 of 420 under both columns. The
re-score postdates the results and widens our own gain, so it is sensitivity only; every claim uses the frozen
PatchProof grade. The confirmation seeds 20270104–06 have only the frozen grade, a deviation from the
declared plan to include descriptive columns A and B.

The measured seed rows below pair base and merged SFT600 (each cell is passes out of 140 per model).

| Seed and concurrency | Frozen grade | Sensitivity A | Sensitivity B |
|---|---:|---:|---:|
| 20270101, 32 | 41 / 53 | 43 / 66 | 57 / 87 |
| 20270102, 32 | 33 / 64 | 37 / 70 | 58 / 89 |
| 20270103, 32 | 39 / 53 | 47 / 60 | 57 / 82 |
| 20270101, 64 replicate | 37 / 58 | 40 / 65 | 57 / 86 |

## What the generated benchmark cannot establish

A rule patcher written with one seed's reference fixes and parts of the generator in view passes 560/560 ExploitFix
and 48/48 PQ items on four unseen seeds. The generated tier is a training environment, solvable by construction,
not a hardness benchmark. A harder third revision of the tier also failed its declared blind-attacker criterion.
The declared H200 run on the hard tier (seed 33000108) was skipped under its $190 Modal spend clause.
In the separate Fresh-75 split-half control, a rule patcher built from 37 tasks within one hour repaired
8 of the other 38, below the declared failure threshold of 12 or fewer.

In historical benchmark v1, ECB supplied 46 of 57 net repair passes. The original grader missed cross-route authentication
failures in 21 of 25 official base passes and 58 of 71 official SFT600 passes. Counting those failures
in a separate post hoc audit leaves 4/105 base and 13/105 SFT600 ECB passes. The frozen grade still records
25/105 and 71/105. Historical SSRF items sample three of six internal address ranges. A separate coverage
probe found failures in 25 of 27 passing base patches and 21 of 33 passing SFT600 patches, so the SSRF score
depends on the sampled cases.

Public copies of the declarations: [held-out](https://gudman1-patchproof-results.static.hf.space/declarations/HELD-OUT-DECLARATION.md), [Fresh-75](https://gudman1-patchproof-results.static.hf.space/declarations/FRESH-DECLARATION.md),
[fix](https://gudman1-patchproof-results.static.hf.space/declarations/FIX-DECLARATION.md) and [IFEval diagnostic](https://gudman1-patchproof-results.static.hf.space/declarations/IFEVAL-DIAGNOSTIC-DECLARATION.md). The hard-tier
declaration is not published.

## Capability loss

SQL injection (a trained family), 48 fresh tasks with four draws each, checkpoint-600 adapter: ExploitFix@1 falls from
189/192 (base) to 167/192, worse on 18 tasks and better on 3 (exact two-sided sign test p = 0.00149). Protected-data rejections are base
3/192 versus SFT 21/192 on SQL, and base 10/456 versus SFT 18/456 on the held-out set. An exploratory audit found
that all 24 SQL rejections build the same in-memory database as the original; the grader's statement-identity rule
rejects the re-expressed initialisation. The scores stand.

The 12 Dec confirmation session repeated the check on SQLi seed 20270302 (48 tasks, four draws, SFT600 as the
adapter, same session as base): base 184/192 with 3 protected-data rejects, SFT600 172/192 with 15; task wins/losses/
ties 7/14/27, p = 0.19. The direction matches the earlier session; this one is not significant on its own.

IFEval prompt-strict on the first 200 prompts uses greedy decoding (temperature 0, top_p omitted, no
reasoning cap) for the BF16 base and checkpoint-600 adapter. Base scores 153/200 versus 135/200 at 8,192
generation tokens, and 155/200 versus 136/200 at 16,384 (12 wins, 31 losses, p = 0.005402). Exact repeated terminal
reasoning blocks appear in 16 of the 31 losses. A later diagnostic on the same prompts shows the gap depends on decoding:

The 12 Dec IFEval diagnostic used lm-eval 0.4.13 on selection prompts 1–200. The base and checkpoint-600
adapter completed all 16 model/arm/seed cells, with 200 responses each and no missing records or API or
infrastructure failures. The actual request fields below were identical for both models in each arm and seed.
Every request sent `max_tokens: 16384`, `stop: []` and the listed seed.

| Arm | Request seed(s) | `temperature` | `top_p` | `thinking_token_budget` | `top_k` | `min_p` | `repetition_penalty` |
|---|---|---:|---:|---:|---:|---:|---:|
| A | 20270401 | 0 | omitted | omitted | omitted | omitted | omitted |
| B | 20270401 | 0 | 1.0 | 8192 | omitted | omitted | omitted |
| C | 20270401, 20270402, 20270403 | 1.0 | 1.0 | 8192 | omitted | omitted | omitted |
| D | 20270401, 20270402, 20270403 | 0.7 | 0.95 | omitted | -1 | 0.0 | 1.0 |

Accuracy cells give base / adapter fractions. Means weight the three seeds equally.

| Arm | Seed | Prompt-strict | Prompt-loose | Instruction-strict | Instruction-loose |
|---|---:|---:|---:|---:|---:|
| A | 20270401 | 0.76000 / 0.72000 | 0.78500 / 0.73000 | 0.79245 / 0.73585 | 0.81132 / 0.74528 |
| B | 20270401 | 0.81500 / 0.80000 | 0.84000 / 0.81000 | 0.85535 / 0.86164 | 0.87736 / 0.87421 |
| C | 20270401 | 0.76000 / 0.83000 | 0.80000 / 0.86000 | 0.84591 / 0.88679 | 0.87107 / 0.90566 |
| C | 20270402 | 0.75500 / 0.81500 | 0.77500 / 0.84500 | 0.83962 / 0.87421 | 0.85849 / 0.89308 |
| C | 20270403 | 0.76500 / 0.80500 | 0.80000 / 0.84000 | 0.84277 / 0.86478 | 0.86478 / 0.88679 |
| D | 20270401 | 0.83000 / 0.73500 | 0.85000 / 0.76000 | 0.88994 / 0.79560 | 0.90252 / 0.81132 |
| D | 20270402 | 0.82500 / 0.73500 | 0.84000 / 0.75000 | 0.88994 / 0.77358 | 0.89937 / 0.78302 |
| D | 20270403 | 0.85000 / 0.71500 | 0.90000 / 0.77000 | 0.90252 / 0.78302 | 0.93396 / 0.81761 |
| C | Three-seed mean | 0.76000 / 0.81667 | 0.79167 / 0.84833 | 0.84277 / 0.87526 | 0.86478 / 0.89518 |
| D | Three-seed mean | 0.83500 / 0.72833 | 0.86333 / 0.76000 | 0.89413 / 0.78407 | 0.91195 / 0.80398 |

Prompt-strict counts across three seeds were 456/600 versus 490/600 for C and 501/600 versus 437/600 for D.
The diagnostic used selection prompts and a larger turn budget than the repair contract. The historical greedy
regressions above and below remain the measured results under those settings.

The table gives response counts. Terminal exact blocks and character degeneration count length-stopped reasoning.
The broader proxy is an automatic flag for review. The all-finish test also counts repetitions in stopped reasoning
and can flag legitimate repeated text. Coverage sensitivity counts length stops meeting the 75/80/90/95/99% thresholds,
excluding character degeneration and including primary exact blocks. No manually reviewed broader-loop total is available.

| Arm | Seed | Model | Finish stop / length | Empty answer | Terminal exact block | Character degeneration | Broader proxy | All-finish exact block stop / length | Coverage sensitivity |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| A | 20270401 | Base | 178 / 22 | 20 | 17 | 0 | 3 | 6 / 17 | 20/20/20/19/19 |
| A | 20270401 | SFT600 | 168 / 32 | 32 | 28 | 1 | 3 | 3 / 28 | 31/31/31/31/31 |
| B | 20270401 | Base | 198 / 2 | 1 | 0 | 0 | 0 | 25 / 0 | 0/0/0/0/0 |
| B | 20270401 | SFT600 | 198 / 2 | 0 | 0 | 0 | 0 | 32 / 0 | 0/0/0/0/0 |
| C | 20270401 | Base | 200 / 0 | 1 | 0 | 0 | 0 | 0 / 0 | 0/0/0/0/0 |
| C | 20270401 | SFT600 | 200 / 0 | 0 | 0 | 0 | 0 | 3 / 0 | 0/0/0/0/0 |
| C | 20270402 | Base | 200 / 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0/0/0/0/0 |
| C | 20270402 | SFT600 | 199 / 1 | 0 | 1 | 0 | 0 | 5 / 1 | 1/1/1/1/1 |
| C | 20270403 | Base | 200 / 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0/0/0/0/0 |
| C | 20270403 | SFT600 | 200 / 0 | 0 | 0 | 0 | 0 | 5 / 0 | 0/0/0/0/0 |
| D | 20270401 | Base | 199 / 1 | 0 | 0 | 0 | 0 | 0 / 0 | 0/0/0/0/0 |
| D | 20270401 | SFT600 | 181 / 19 | 18 | 16 | 0 | 2 | 7 / 16 | 18/18/18/18/18 |
| D | 20270402 | Base | 200 / 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0/0/0/0/0 |
| D | 20270402 | SFT600 | 176 / 24 | 24 | 23 | 0 | 0 | 3 / 23 | 23/23/23/23/23 |
| D | 20270403 | Base | 200 / 0 | 0 | 0 | 0 | 0 | 0 / 0 | 0/0/0/0/0 |
| D | 20270403 | SFT600 | 180 / 20 | 19 | 19 | 0 | 0 | 2 / 19 | 19/19/19/19/19 |

For C, per-seed mean finish counts (stop / length) were 200 / 0 for base and 199.67 / 0.33 for the adapter.
The means for empty answers were 0.33 / 0, and those for terminal exact blocks were 0 / 0.33 (base / adapter).
Character degeneration and the broader proxy averaged zero for both. All-finish exact blocks among stopped
responses averaged 0 / 4.33, with the length-stopped means equal to the terminal exact-block means for C.

The 12 Dec confirmation session measured IFEval prompt-strict again with greedy decoding (temperature 0, no reasoning
cap), SFT600 as the adapter and base in the same session:

| Prompts | Generation tokens | Base | SFT600 | Wins/losses/ties | p |
|---|---:|---:|---:|---:|---:|
| 1-200 | 8,192 | 141/200 | 132/200 | 20/29/151 | 0.25 |
| 1-200 | 16,384 | 156/200 | 148/200 | 14/22/164 | 0.24 |
| 201-541 | 16,384 | 250/341 | 232/341 | 30/48/263 | 0.054 |

SFT600 is below base in all three cells; on prompts 1-200 the gap is smaller than in the earlier session. No cell is
significant on its own.

### GSM8K CoT and MMLU-Pro

The 9 Dec H200 session `h200-20261209-105928-504204` ran lm-eval 0.4.13 with greedy decoding
(temperature 0, 8,192 generated tokens) on the base and checkpoint-600 adapter.

| Evaluation | Items | BF16 base | SFT600 adapter |
|---|---:|---:|---:|
| GSM8K CoT, flexible extraction | 250 | 0.968 | 0.960 |
| GSM8K CoT, strict extraction | 250 | 0.832 | 0.836 |
| MMLU-Pro, lm-eval extractor | 210 | 0.248 | 0.257 |
| MMLU-Pro, lenient letter extraction | 210 | 0.667 | 0.733 |

The standard MMLU-Pro extractor looks for the literal `answer is (X)` form. Most responses did not match
that pattern, so its score confounds answer formatting and correctness. A secondary letter extraction
found an answer in every sample. These are two readings of the same outputs.

## Scanner hits

Historical fixtures contain synthetic scanner examples, such as the AWS documentation example key and placeholder
key-format strings. These are benchmark literals, not service credentials. The private holdout is excluded from
judged v2.
