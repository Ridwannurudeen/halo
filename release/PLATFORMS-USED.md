# Platforms used

Updated 13 December 2026. The submitted model is the merged SFT checkpoint `gudman1/patchproof-gptoss20b-sft600-merged`, trained with White Circle's Halo. The write-up is the [PatchProof results Space](https://huggingface.co/spaces/gudman1/patchproof-results).

Money is shown rounded to cents. The exact receipt figures are in [Exact figures](#exact-figures) at the end. Paths under `competition/` are in this code repository. Billing exports, run folders and ledgers that hold account data are retained privately for organizer review and are marked as such below.

## Shipped model and experiments

The shipped SFT600 model came from one path: teacher episodes on Nebius Token Factory, Halo supervised fine-tuning on a Modal H200, a merge on Modal, and evaluation sessions on Modal. Its weights and data are on Hugging Face.

The GRPO arms were separate experiments and are not in the shipped model. They used Hugging Face Jobs for the trainer and rollouts, Modal for the sandbox and grader services, and White Circle as a reward term. They gave no consistent improvement in the tested evaluations, so they were not promoted. The same holds for the later protected-data continuation and the coverage-arm and strength variants: each was scored, failed its declared rule, and was not shipped. [Release checkpoint provenance](../competition/patchproof/EVIDENCE.md).

## Modal

**What ran.** Halo SFT training, checkpoint merges, the H200 evaluation sessions (including both benchmark v2 sessions), the practice judge-path rehearsal, and the sandbox and grader services the GRPO arms called. Small CPU jobs also uploaded cards and verified archives on Hugging Face.

**How much.** Modal billed **$450.64 from 5 December through 12 December UTC** ([exact](#modal-exact)). The daily report pulled on 13 December at 03:48 UTC returned no rows for 13 December. That total includes development probes, failed attempts and the GRPO services, so it is not the cost of SFT600 alone. The two benchmark v2 sessions on 12 December cost $8.77 (base) and $8.00 (merged). On 13 December a logged-out replication of benchmark v2 ran two more H200 sessions, one per model, with no Modal secret attached: about $4.80 and $4.78 (about $9.58) by the launcher's rate-times-time estimate. It is outside the billed total above, because no 13 December billing was available when that report was pulled. The exploratory 13 December real-CVE trial (8 advisories, two models, 4 attempts each) also ran on Modal and cost about $4.84 by `modal billing report` at 06:09 UTC (its component rows sum to $4.83 because of rounding), also outside the billed total above. [Trial cost table](../competition/patchproof/cve_trial/RESULTS.md#cost) [Replication receipts](../competition/patchproof/receipts/benchmark-v2-rerun-result.json)

**Why Modal.** It gave single-H200 sessions on demand for the one-GPU recipe and the evaluation contract, and isolated sandboxes for running untrusted candidate patches. Each run is its own Modal app, so the billing rows trace to the work below.

Per-workload split from the 10 December snapshot ($283.12 across 96 application IDs):

| Workload group | Application IDs | Billed | Billing descriptions |
|---|---:|---:|---|
| SFT training | 6 | $13.44 | `halo-modal-sft` |
| Checkpoint merge | 2 | $0.17 | `halo-modal-merge` |
| Evaluation sessions | 26 | $104.78 | `h200-*`, `eval-*` |
| GRPO sandbox and grader services | 3 | $163.76 | `halo-sandbox`, `patchproof-grader`, `patchproof-grader-k16` |
| Infrastructure probes | 59 | $0.98 | all other descriptions |
| Total | 96 | $283.12 | 98 daily billing rows |

The evaluation group includes base, SFT and GRPO checkpoint sweeps, benchmark sessions and failed setup attempts. The shared sandbox and grader apps are grouped by app, and their billing does not separate runs. The six SFT app IDs also include later development training.

Work from 11 December through the end of 12 December, by Modal app:

| Date (UTC) | Modal app description | Work | Billed | Receipt estimate |
|---|---|---|---:|---:|
| 11 Dec | `h200-20261211-111816-951839-24e5ede9` | Fresh-75 paired evaluation, base vs SFT600 | $10.88 | $6.67 |
| 11 Dec | `h200-20261211-125220-332519-24e5ede9` | IFEval at 16,384 generation tokens | $2.98 | $2.15 |
| 11 Dec | `h200-20261211-200740-112266-24e5ede9` | Merge-strength session, partial attempt | $2.27 | $3.84 |
| 11 to 12 Dec | `h200-20261211-214246-827947-24e5ede9` | Merge-strength session | $37.04 | $22.13 |
| 11 Dec | `halo-modal-sft` | Replication-control SFT (six withheld replay rows excluded), scored on historical benchmark v1 | $5.35 | about $5.36 |
| 11 Dec | `halo-modal-merge` | Replication-control merge | $0.12 | at most $0.41 |
| 11 Dec | `h200-20261211-223713-437560-55ad112f` | Replication-control scoring | $7.43 | $4.55 |
| 12 Dec | `halo-modal-sft` | Coverage-arm SFT | $8.30 | about $8.34 |
| 12 Dec | `halo-modal-merge` | Coverage-arm merges: one refused by Hugging Face private storage, one completed | $0.19 | at most $0.83 |
| 12 Dec | `h200-20261212-045456-815092-55ad112f` | Coverage-arm scoring | $7.65 | $4.66 |
| 12 Dec | `h200-20261212-033432-185872-24e5ede9` | Merge-strength session 2 | $14.53 | $8.86 |
| 12 Dec | `h200-20261212-045953-328994-24e5ede9` | Confirmation session, failed start | $0.13 | $0.34 |
| 12 Dec | `h200-20261212-050634-559958-24e5ede9` | Confirmation session | $44.64 | $25.91 |
| 12 Dec | `patchproof-judge-rehearsal` | Practice judge-path rehearsal and its two smoke tests | $9.21 | about $13.80 |
| 12 Dec | `h200-20261212-182423-713145-68906fa5` | Benchmark v2, pinned base | $8.77 | none |
| 12 Dec | `h200-20261212-182425-828389-68906fa5` | Benchmark v2, pinned merged SFT600 | $8.00 | none |
| 12 Dec | eight CPU-only upload and verify jobs | Hugging Face cards, visibility and archives | under $0.01 | none |
| | | Total, 11 December to end of 12 December | $167.52 | |

Receipt estimates use a planning rate per hour and stop when the local client stops, so they are not billing. The confirmation session lost its client connection, and Modal billed it for the full sandbox lifetime. The replication-control SFT estimate comes from the trainer-log span at the launcher's $5.8192 per hour. The rehearsal estimate is the published-rate figure in its receipt. The coverage arm (SFT, two merges and scoring) was billed $16.14, against about $14.04 estimated in its result note.

Evidence: Modal billing reports pulled read-only with Modal 1.7.0 (commands in [Exact figures](#exact-figures)); the exports are retained privately because they list account app IDs. Workload receipts are the run folders of the SFT, merge and `h200-*` sessions, also retained privately. The public summaries of the benchmark v2 and confirmation sessions are in [`competition/patchproof/receipts/`](../competition/patchproof/receipts/).

## Nebius Token Factory

**What ran.** Nebius served `openai/gpt-oss-120b` as the teacher that played the training tasks. Its graded episodes became the SFT conversations. Nebius also drafted and repaired the advisory-derived evaluation exercises with `zai-org/GLM-5.4` (drafts) and `openai/gpt-oss-120b` (repair rounds), and served three reference models on 11 and 12 December.

**How much.**

- Teacher episodes: six saved run summaries record 17,261,110 prompt tokens (15,368,176 cached) and 3,885,859 completion tokens, with estimated costs of $4.15 in their final segments and $4.29 including saved resume costs. The runner estimates cost from token usage. Two summaries also record 42 and 18 episodes skipped on resume, whose earlier counters are absent, so this is not a full campaign total.
- Advisory drafting: the pipeline ledger records 1,967 calls, 23,636,247 prompt tokens and 12,598,497 completion tokens. It records $53.81 settled plus $5.28 unsettled, $59.08 in all, against a $59.19 cap, at Nebius list prices.
- Reference runs: $17.59 at recorded token list prices for gpt-oss-120b, DeepSeek-V4.1-Flash-1017 (fp4) and 100 GLM-5.4 items, on the generated benchmark and Fresh-75. The GLM-5.4 Fresh-75 run stopped after 17 of 75 items.

| Teacher summary | Completed in final segment | Prompt tokens | Cached prompt tokens | Completion tokens |
|---|---:|---:|---:|---:|
| `teacher_train` | 338 | 6,647,112 | 5,811,952 | 1,623,977 |
| `teacher_train_pass2` | 210 | 5,338,385 | 4,807,744 | 1,188,431 |
| `teacher_train_pass3` | 160 | 3,809,183 | 3,440,320 | 896,933 |
| `pq_pass1` | 30 | 788,882 | 690,816 | 91,521 |
| `pq_pass2` | 19 | 410,694 | 374,720 | 49,254 |
| `pq_pass3` | 12 | 266,854 | 242,624 | 35,743 |
| Total | 769 | 17,261,110 | 15,368,176 | 3,885,859 |

**Why Nebius.** It serves `openai/gpt-oss-120b`, a larger model of the same family and Harmony format as the student, so teacher episodes convert to SFT rows without a format change. Cached prompt tokens were 89% of teacher prompt tokens, which kept the teacher cost at a few dollars.

Evidence: the six run summaries and the drafting and reference ledgers are retained privately. The [teacher runner](../competition/patchproof/teacher_smoke.py) defines the Nebius default and prints these costs as estimates. The advisory pipeline is [`competition/patchproof/advisory/pipeline.py`](../competition/patchproof/advisory/pipeline.py), and the task pins are in [`datasets.json`](../competition/patchproof/data/datasets.json).

## White Circle

**What ran.** Two separate uses, neither in the shipped model.

1. **GRPO reward term (experiment, not shipped).** White Circle's judge supplied a reward term of weight 0.1 next to the environment reward in the two GRPO arms. The trainer logs show the term and requests to its events API. Across nine inspected GRPO launch logs there are 20,778 White Circle POST response lines, of which 20,777 report HTTP 200. Setup calls and HTTP 200 responses that carry rate-limit failures mean these counters are not unique trajectories or completed verdicts. The logged term, with the environment and policy IDs as placeholders, is in [`grpo_reward_terms.effective.yaml`](../competition/patchproof/partners/white_circle/grpo_reward_terms.effective.yaml).
2. **Offline patch-integrity measurement.** On 11 December White Circle scored 3,095 available final patches from 3,216 saved episodes. The other 121 episodes had no patch and were not sent. Each patch was scored in a full-file view and a diff view, 6,190 requests in all, with none unscored. A five-item checklist ran in three wordings, and the verdicts were compared with PatchProof's grader labels. On the test split, wording B in the diff view caught every protected-data tamper the grader saw (35/35; 52/52 over all splits) at precision 0.36. Wording A flagged surviving exploits at precision 0.87 and recall 0.22. This is measurement only. It trained and selected nothing.

**How much.** The available usage snapshots reported $0.00 at every check. White Circle notes that prices may be unset under competition credit and billing can lag, so the final billed cost is unverified. Workspace-day snapshots for 8 December end at 2,949 messages and 36,837 tool events with `total_micros: 0`. From 1 to 11 December the workspace logged 14,991 messages and 52,414 tool events (checked 11 December, 19:36 UTC) with `cost_micros: 0`. These are workspace-wide counts, not PatchProof-only counts. The second GRPO arm has no saved final usage snapshot.

**Why White Circle.** Its policy judge checks a patch against a written checklist. The measurement compares that signal with the hidden grader's labels.

Evidence: [`competition/patchproof/partners/white_circle/`](../competition/patchproof/partners/white_circle/) holds the code, policies, method, [results](../competition/patchproof/partners/white_circle/RESULTS.md) and aggregate tables. Raw episodes, verdicts, usage logs and the GRPO launch logs are retained privately because they hold task prompts, planted fixture values or account data.

## Firecrawl

**What ran.** Firecrawl `POST /v2/scrape` returned 574 advisory pages as markdown, 91 for the earlier advisory split and 483 for the fresh set, against a cap of 630. Another 334 requests got HTTP 429 with no page and are not counted. The pages were source material for drafting both advisory evaluation sets, including Fresh-75. The funnel for the fresh set was 1,410 advisories discovered, 1,000 selected, 483 drafted, 163 kept, 78 after rekeying and 75 after the sandbox check.

**How much.** No monetary billing receipt was retrieved. The count above is the usage record.

**Why Firecrawl.** It returned each advisory page as markdown, the input the drafting stage reads.

Fresh-75 was used on 11 December for a paired base versus SFT600 evaluation on Modal: 75 tasks, four seeds, 600 attempts, status COMPLETE. The ExploitFix@1 difference is +0.037 (95% paired bootstrap interval -0.020 to +0.093). The sign test gives 20 wins, 14 losses and 41 ties, p = 0.39, so transfer is inconclusive. Evidence: the scrape stage of [`advisory/pipeline.py`](../competition/patchproof/advisory/pipeline.py) and the [Fresh-75 analysis receipt](../competition/patchproof/receipts/fresh75-analysis.json). The drafting ledger is retained privately.

## Tavily

Tavily is a tool, not a partner track. 69 Tavily `POST /search` calls, the cap, including three manual probes, found post-cutoff advisory IDs on `github.com/advisories` and `osv.dev` for the fresh set. No billing amount was retrieved. One search API covered both advisory sources for the discover stage. Evidence: the discover stage of [`advisory/pipeline.py`](../competition/patchproof/advisory/pipeline.py); the ledger is retained privately.

## OpenRouter

**What ran.** Two diagnostics, neither part of training or the shipped model.

1. On 7 December the base `openai/gpt-oss-20b` ran on the 136-item headroom set (17 families), three seeds plus a 5-item smoke test, with grading local. Requests were pinned to `deepinfra/bf16` through `HALO_EVAL_EXTRA_BODY`. ExploitFix@1 was 0.045, 0.045 (135 of 136 items) and 0.027. PQ-Ready@1 was 0.000 in all three. The headroom set includes training tasks, so this is a base-model diagnostic, not a held-out result.
2. On 11 and 12 December OpenRouter served reference runs for Claude Opus 5.5, GPT-6.3 Astra, Gemini 4 Neon, Qwen4-35B-A3B, DeepSeek-V4.1-Flash-1017, gpt-oss-20b and 52 items of the mixed-route GLM-5.4 row. Standalone OpenRouter rows are provisional partial runs. The account reached HTTP 402 with zero purchased credits.

**How much.** $0.77 for the 7 December diagnostic, from OpenRouter's own `usage.cost` per response, logged by a local proxy. About $12.41 for the reference runs by key usage, including interrupted calls, against $12.34 in the per-call ledger.

| Run | Calls | HTTP 200 | Prompt tokens | Cached | Completion tokens | Cost |
|---|---:|---:|---:|---:|---:|---:|
| seed 20261206 | 1,391 | 1,226 | 3,592,287 | 2,660,032 | 1,283,832 | $0.25 |
| seed 20261207 | 1,358 | 1,245 | 3,657,967 | 2,697,536 | 1,405,755 | $0.27 |
| seed 20261208 | 1,278 | 1,197 | 3,514,062 | 2,622,496 | 1,312,294 | $0.25 |
| smoke-5 | 45 | 45 | 118,317 | 78,912 | 59,708 | $0.01 |
| Total | 4,072 | 3,713 | 10,882,633 | 8,058,976 | 4,061,589 | $0.77 |

**Why OpenRouter.** One key reached every reference model, and provider pinning held the base diagnostic to one BF16 provider. Evidence: the proxy and launchers are in [`competition/patchproof/partners/openrouter/`](../competition/patchproof/partners/openrouter/); the ledgers are retained privately.

## Hugging Face

**What ran.**

- **Model.** The merge job uploaded SFT `checkpoint-600` to [`gudman1/patchproof-gptoss20b-sft600-merged`](https://huggingface.co/gudman1/patchproof-gptoss20b-sft600-merged), evaluated at revision `3efb2bd29265f4ad6fa6a1e0579c102397f5aa20`. The BF16 evaluation base is `unsloth/gpt-oss-20b-BF16` at revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`.
- **Datasets.** The ten managed task files sit at pinned revisions in three repositories: [`gudman1/patchproof-eval-tasks`](https://huggingface.co/datasets/gudman1/patchproof-eval-tasks/tree/b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce) at `b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce`, [`gudman1/patchproof-train-tasks`](https://huggingface.co/datasets/gudman1/patchproof-train-tasks/tree/1fffa8a950bcbed656ae3ad78135535a22edce18) at `1fffa8a950bcbed656ae3ad78135535a22edce18`, and `gudman1/patchproof-fresh-tasks` at `354d522dff58c3d4c0be2c7779f4441aac3cfee5`. The eval and train archives are public and need no token. Fresh-75 stays private as held-out data; a CPU-only Modal job re-downloaded it at that revision and verified its SHA-256, 360,042 bytes and 75 rows. The [SFT conversations and replay release](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/tree/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf) is public and needs no token. [Task pins and hashes](../competition/patchproof/data/datasets.json) · [SFT v2 release hashes](../competition/patchproof/data/README.md#sft-v2-release-checksums)
- **Coding-agent trajectories.** The sessions behind the build are at [`gudman1/patchproof-trajectories`](https://huggingface.co/datasets/gudman1/patchproof-trajectories/tree/bda1be8848b7e29cdf1806e994639bc42df1a809), revision `bda1be8848b7e29cdf1806e994639bc42df1a809`. They are not model training data.
- **Write-up.** The static [PatchProof results Space](https://huggingface.co/spaces/gudman1/patchproof-results) hosts the write-up, open to anyone without sign-in. It also hosts the [held-out declaration](https://gudman1-patchproof-results.static.hf.space/declarations/HELD-OUT-DECLARATION.md) and the Fresh-75, failed continuation and IFEval diagnostic declarations.
- **Jobs (GRPO experiments only).** Hugging Face Jobs hosted the GRPO trainer and rollout jobs. Modal covered the sandbox side of those experiments.

**How much.** Hugging Face Jobs compute and hosting charges were not retrieved, so no figure is claimed. Model, dataset and Space hosting carry no billing receipt.

**Why Hugging Face.** The organizers ask for a public Hugging Face model and datasets, and judges rerun from them. Pinned revisions with SHA-256 checks let the judged benchmark v2 run from public inputs without a token (Fresh-75 is a separate private diagnostic with a public aggregate receipt), and a static Space serves the write-up with no sign-in. The GRPO launch receipts are retained privately.

## Exact figures

All amounts are USD as returned by each receipt.

<a id="modal-exact"></a>**Modal.** Daily report from 2 December, pulled 13 December 03:48 UTC, 127 rows from 5 to 12 December UTC: **450.63787502**. By UTC day: 5 Dec 0.10094768; 6 Dec 2.17704625; 7 Dec 3.30013236; 8 Dec 176.39417571; 9 Dec 101.14606758; 10 Dec 0.00349674; 11 Dec 54.70983570; 12 Dec 112.80617300. The hourly report from 12 December, pulled at the same time, sums 12 December to 112.80617298 (29 rows; the last bucket starts 19:00 UTC). The earlier dated pulls agree: 283.11836958 for the 10 December snapshot (96 application IDs), 337.83170202 through 11 December, and 433.86427466 through 12 December 09:00 UTC. The 12 December buckets after 09:00 UTC add 16.77360034: benchmark v2 base 8.77303108 (5.41870875 + 3.35432233), benchmark v2 merged 7.99895720 (5.42841545 + 2.57054175), and four CPU jobs 0.00161206.

Commands, read-only, Modal 1.7.0:

```text
uv run --python 3.12 --isolated --no-project --with modal==1.7.0 python -m modal billing report --start 2026-12-02 --resolution d --json
uv run --python 3.12 --isolated --no-project --with modal==1.7.0 python -m modal billing report --start 2026-12-12 --resolution h --json
```

| Modal item | Exact USD |
|---|---:|
| SFT training, 10 Dec snapshot | 13.44043166 |
| Checkpoint merge, 10 Dec snapshot | 0.16551108 |
| Evaluation sessions, 10 Dec snapshot | 104.78147693 |
| GRPO sandbox and grader services, 10 Dec snapshot | 163.75560027 |
| Infrastructure probes, 10 Dec snapshot | 0.97534964 |
| Fresh-75 paired evaluation | 10.88275330 |
| IFEval at 16,384 tokens | 2.97763629 |
| Merge-strength session, partial attempt | 2.27013392 |
| Merge-strength session | 37.04444775 (25.67213547 + 11.37231228) |
| Replication-control SFT | 5.35366518 |
| Replication-control merge | 0.12370380 |
| Replication-control scoring | 7.42980774 |
| Coverage-arm SFT | 8.30214238 |
| Coverage-arm merges | 0.18940218 |
| Coverage-arm scoring | 7.65241767 |
| Merge-strength session 2 | 14.53076501 |
| Confirmation session, failed start | 0.13266920 |
| Confirmation session | 44.64056866 |
| Practice judge-path rehearsal | 9.21124691 |
| Benchmark v2, pinned base | 8.77303108 |
| Benchmark v2, pinned merged | 7.99895720 |
| CPU upload and verify jobs on 12 Dec | 0.00266041 |
| Total, 11 Dec to end of 12 Dec | 167.51600868 |
| Coverage arm, all four apps | 16.14396223 |

| Other item | Exact USD |
|---|---:|
| Nebius teacher, final-segment `cost_usd` sum | 4.15227310 |
| Nebius teacher, `cumulative_cost_usd` sum | 4.28914165 |
| Nebius advisory drafting, settled | 53.80547840 |
| Nebius advisory drafting, unsettled | 5.27794275 |
| Nebius advisory drafting, conservative exposure | 59.08342115 |
| Nebius reference runs (gpt-oss-120b 0.93, DeepSeek-V4.1-Flash 1.50, GLM-5.4 11.61; Fresh-75 0.36, 0.92, 2.28) | 17.59 at token list prices; 17.60 as a sum of rounded charges |
| OpenRouter 7 Dec diagnostic | 0.7742 (0.2476 + 0.2661 + 0.2498 + 0.0107) |
| OpenRouter reference runs, key usage | about 12.41 |
| OpenRouter reference runs, per-call ledger | 12.34 |
| White Circle usage snapshots | 0 (`total_micros` and `cost_micros`) |
