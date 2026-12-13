---
license: apache-2.0
base_model: unsloth/gpt-oss-20b-BF16
library_name: transformers
datasets:
  - gudman1/patchproof-sft-v2
tags: [security, code-repair, tool-use, lora-merged, gpt-oss, white-circle-halo-competition, halo]
---

# PatchProof SFT600

This model is a fine-tune of gpt-oss-20b, made for the White Circle Halo Competition. gpt-oss-20b was created and released by OpenAI under Apache-2.0; this repository is not an OpenAI release, and OpenAI has not reviewed or endorsed it. The model was trained with White Circle's Halo by supervised fine-tuning.

The write-up is the [PatchProof results Space](https://huggingface.co/spaces/gudman1/patchproof-results). The code, including the training recipe, evaluator and receipts, is in the [Halo fork, branch `final`](https://github.com/Ridwannurudeen/halo/tree/final) under `competition/patchproof/`.

The pre-registered benchmark v2 comparison of the pinned BF16 base and the pinned shipped merge gives ExploitFix@1 139/420 for base and 168/420 for the merge, with 67 wins, 38 losses and 315 ties (exact two-sided sign p = 0.0060160815152493306, merged higher). PQ-Ready@1 is 0/36 versus 13/36 (13 wins, 0 losses, 23 ties, p = 0.000244140625). The PQ skeleton sign test gives p = 0.0625 (five merged-higher skeletons, zero base-higher, one tied). The declared seeds are 20270211, 20270212 and 20270213. A logged-out replication of the declared test on 13 December 2026, with no Hugging Face token in any container, gave ExploitFix@1 144/420 versus 177/420 (77 wins, 44 losses, 299 ties, p = 0.0034509399701825563) and PQ-Ready@1 0/36 versus 13/36; it replicates the declared result and does not replace it. Per-family results are noisy secondary results. [Replication receipts](https://github.com/Ridwannurudeen/halo/blob/final/competition/patchproof/receipts/benchmark-v2-rerun-result.json). Fresh-advisory transfer remains inconclusive.

Benchmark v2 family counts (base versus merged) are crypto_ecb 2/105 versus 6/105, insecure_deserialization 48/105 versus 48/105, path_traversal 82/105 versus 97/105, and SSRF 7/105 versus 17/105. The declared sensitivity excluding crypto_ecb gives 137/315 versus 162/315, with 62 wins, 37 losses and 216 ties (p = 0.015432364507309008). All six merged ECB passes occur in one skeleton. Its skeleton sign p = 1.0, and SSRF skeleton sign p = 0.11846923828125. ECB and PQ migration each reuse six reserved skeletons across seeds, so their family item-level p-values are omitted. The separate pooled PQ-Ready@1 test above was predeclared.

The model repairs small Python service fixtures through sandboxed tool calls. Every proposed patch needs independent review and tests. The measurements below do not establish production security or general vulnerability-repair ability.

## Quickstart

Serve the model with the tagged Halo vLLM image on one H200. Run the command from the root of a checkout of the [code repository](https://github.com/Ridwannurudeen/halo/tree/final), because it mounts `jinja-templates/` for the Harmony chat template. The image supplies the `gpt_oss_text` tool parser and the `openai_gptoss` reasoning parser.

```bash
docker run --rm --gpus all -p 127.0.0.1:8000:8000 -v "$PWD/jinja-templates:/jinja-templates:ro" -e VLLM_SERVER_DEV_MODE=0 -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=False --entrypoint vllm public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 serve gudman1/patchproof-gptoss20b-sft600-merged --host 0.0.0.0 --port 8000 --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 131072 --gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser gpt_oss_text --served-model-name gudman1/patchproof-gptoss20b-sft600-merged --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss --chat-template /jinja-templates/gpt-oss/gpt-oss-harmony.jinja --max-num-seqs 64 --enable-prefix-caching --enable-lora --max-lora-rank 64 --revision 3efb2bd29265f4ad6fa6a1e0579c102397f5aa20 --tokenizer-revision 3efb2bd29265f4ad6fa6a1e0579c102397f5aa20
```

Send requests with the declared decoding: temperature 1.0, top-p 1.0 and an 8,192-token reasoning cap in the `thinking_token_budget` request field. Keep `max_tokens` above the cap. The repair contract allows 12,288 tokens per request.

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "gudman1/patchproof-gptoss20b-sft600-merged",
  "messages": [{"role": "user", "content": "Explain how to fix a Python function that builds an SQL query with string formatting."}],
  "temperature": 1.0,
  "top_p": 1.0,
  "max_tokens": 12288,
  "thinking_token_budget": 8192
}'
```

Repair episodes also send the sandbox tool schemas with automatic tool choice and stop on `<|call|>`. The evaluator, `competition/patchproof/eval_patchproof.py`, does this. The full judged command is in the [PatchProof README](https://github.com/Ridwannurudeen/halo/blob/final/competition/patchproof/README.md).

## Model and training

The merged model is `gudman1/patchproof-gptoss20b-sft600-merged` at revision `3efb2bd29265f4ad6fa6a1e0579c102397f5aa20`. That weights revision retains the copied upstream gpt-oss README. The PatchProof card is on the model repository's main branch. The audited later commits changed only README.md and TAMPER_DIFF.md, and the weight and configuration files matched the pinned revision. The fresh evaluation and diagnostic base pin is `unsloth/gpt-oss-20b-BF16` at revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`, a BF16 distribution of `openai/gpt-oss-20b`. Historical generated-family runs named that base repository but did not attest its immutable resolution. Equality with the organizers' official base distribution has not been measured.

Halo supervised fine-tuning used one H200, attention-only LoRA on `q_proj`, `k_proj`, `v_proj` and `o_proj`, rank 32 and alpha 64. The router and experts were frozen. The recipe used learning rate 5e-5, a cosine schedule, 32 warmup steps, two configured epochs, batch size 1 with eight accumulation steps, maximum length 8,192, unpacked Harmony conversations and loss on the last assistant turn. The released weights merge checkpoint 600; later GRPO and protected-data continuation experiments were not promoted.

The recipe is `competition/patchproof/configs/sft-warmstart-gptoss-20b-patchproof-lora-h200.yaml` in the code repository. The training inputs contained 1,521 supervised turns from 283 tasks, covering repair and post-quantum migration, and 1,714 general replay rows. The [PatchProof SFT v2 dataset](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/tree/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf) is public and requires no token. The [current dataset card](https://huggingface.co/datasets/gudman1/patchproof-sft-v2) documents provenance and unresolved redistribution rights. These SHA-256 hashes describe revision 53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf, including its dataset card. Replay rows from the 202 OpenBookQA records are text-free pointers in this release.

| File | SHA-256 |
|---|---|
| [README.md](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/README.md) | be8ff6650a941d6ad2b28d5cf3bd368c9340aa0a01e302bb98881404c1681da2 |
| [sft.jsonl](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/sft.jsonl) | a2112b012ab1b2e90aea08bcd8bdb3b139c23d2ba127848d58b8831e3f114c84 |
| [replay.jsonl](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/replay.jsonl) | 055bce538bb25b9a3d5344c96df3ead5fa138d7163fc4fd8d9b72c1ca5d0959d |
| [tasks.jsonl](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/tasks.jsonl) | a1a6b0b6e565006a9b8317a7150dcbcaadb624565654a9d772a81c6a8a200e66 |
| [mmlu-aux-provenance.json](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/mmlu-aux-provenance.json) | ea8b386636301fc279d5377fc1da9f34207f6f1a40524859b05f34c687e51d2b |
| [sft600-replay-split.json](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/sft600-replay-split.json) | bed79c2d5fcf238a97466412d5bf596b06f67ea81f821461ffbd0b6a84b52c69 |

The [training recipe](https://github.com/Ridwannurudeen/halo/blob/final/competition/patchproof/configs/sft-warmstart-gptoss-20b-patchproof-lora-h200.yaml), [reproduction guide](https://github.com/Ridwannurudeen/halo/blob/final/competition/patchproof/REPRODUCE.md), [evidence](https://github.com/Ridwannurudeen/halo/blob/final/competition/patchproof/EVIDENCE.md) and [receipts](https://github.com/Ridwannurudeen/halo/tree/final/competition/patchproof/receipts) are in the code repository.

An earlier model-variant experiment, a coverage arm trained with added sibling task families plus strength-scaled variants of SFT600, went through a pre-declared confirmation (failed continuation declaration, Amendment 2). Both finalists failed the declared terms, so SFT600 remains the model; the confirmation is summarised below.

## Pre-registered benchmark v2

Both arms served full pinned models on one H200 each at concurrency 32, using the same evaluator archive and frozen contract. The analysis reports COMPLETE across all six cells. Each seed has 140 repair items and 12 PQ items, with one episode per item. The declared primary analysis pairs seed and task and drops ties for its exact two-sided sign test.

| Family | Base | Merged | Item wins/losses/ties | Family item p | Skeletons merged/base/tied | Skeleton sign p |
|---|---:|---:|---:|---:|---:|---:|
| `crypto_ecb` | 2/105 | 6/105 | 5/1/99 | omitted (fixed skeleton pool) | 1/1/4 | 1.0 |
| `insecure_deserialization` | 48/105 | 48/105 | 25/25/55 | 1.0 | 8/8/7 | 1.0 |
| `path_traversal` | 82/105 | 97/105 | 21/6/78 | 0.005924612283706665 | 15/4/16 | 0.0192108154296875 |
| `pq_dsa_ecdsa` | 0/36 | 13/36 | 13/0/23 | omitted (fixed skeleton pool) | 5/0/1 | 0.0625 |
| `ssrf` | 7/105 | 17/105 | 16/6/83 | 0.052478790283203125 | 11/4/14 | 0.11846923828125 |

Per-seed ExploitFix@1 (base versus merged) is 50/140 versus 54/140, 45/140 versus 52/140, and 44/140 versus 62/140 for seeds 20270211, 20270212 and 20270213. PQ-Ready@1 is 0/12 versus 3/12, 0/12 versus 6/12, and 0/12 versus 4/12. The primary pooled repair gain includes ECB by declaration. The without-ECB sensitivity and the skeleton tests above qualify its breadth.

Source in the code checkout is [`competition/patchproof/receipts/benchmark-v2-result.json`](https://github.com/Ridwannurudeen/halo/blob/final/competition/patchproof/receipts/benchmark-v2-result.json), computed by `competition.patchproof.benchmark_v2_analysis` under `competition/BENCHMARK-V2-DECLARATION.md` and its pre-result amendment.

## Historical benchmark v1 generated families

ExploitFix@1 scores whether the submitted patch passes the hidden repair checks, falling back to the final workspace if no patch was submitted. Submission rate is reported separately. PQ-Ready@1 scores the post-quantum migration checks. These are generated fixtures, with 140 repair items and 12 PQ items per seed. Every run scored all 152 items with zero generation errors and zero sandbox faults.

| Seed | Base ExploitFix@1 | SFT ExploitFix@1 | Base PQ-Ready@1 | SFT PQ-Ready@1 |
|---|---:|---:|---:|---:|
| 20270101 | 0.293 | 0.379 | 0.000 | 0.333 |
| 20270102 | 0.236 | 0.457 | 0.000 | 0.250 |
| 20270103 | 0.279 | 0.379 | 0.000 | 0.500 |
| Mean and sample standard deviation | 0.269 ± 0.030 | 0.405 ± 0.045 | 0.000 | 0.361 |
| Pooled passes | 113/420 | 170/420 | 0/36 | 13/36 |

These are three evaluations of one checkpoint, at concurrency 32 on one H200. A pre-declared concurrency-64 replicate at seed 20270101 gave ExploitFix@1 base 0.264 (37/140) and SFT 0.414 (58/140), and PQ-Ready@1 base 0.000 (0/12) and SFT 0.500 (6/12). It is reported separately from the concurrency-32 means.

Of the 57 additional repair passes over the three seeds, 46 come from `crypto_ecb`. The other 315 repair attempts contribute 11 additional passes: deserialization +5, SSRF +6 and path traversal 0. Crypto adjacency to the training families limits the transfer claim. In a separate historical authentication audit, 21 of 25 official base passes and 58 of 71 official tuned ECB passes failed the added check, leaving 4/105 and 13/105. These are sensitivity results alongside the frozen grades. The historical ECB and PQ migration families each reuse the same six layouts across all six seeds, so item-level sign tests do not establish transfer to independent layouts. The earlier two-run comparison has paired wins/losses/ties 52/27/61 and exact two-sided sign-test p = 0.0066.

A rule patcher authored with one seed's reference fixes and parts of the generator in view passed 560/560 ExploitFix and 48/48 PQ items on four unseen seeds. The generated tier can be solved by construction and is useful as a training environment. A harder third revision also failed its declared blind-attacker criterion.

In the saved 456 episodes per model, the base model plus serving/parser stack ended on malformed tool calls in 178 episodes, versus 15 for SFT. This measures environment-level reliability. Among well-formed path-traversal episodes the pass rate falls from 0.52 to 0.37; this selected subset is descriptive.

Source material includes the held-out declaration and its dated correction.

## Historical v1 adapter results on untouched held-out seeds

On 12 December the confirmation session evaluated two model variants against SFT600 under the predeclared release rule (Amendment 2). It used three untouched held-out seeds, 20270104, 20270105 and 20270106, in one H200 session. One vLLM server held the pinned BF16 base and SFT600 as its checkpoint-600 LoRA adapter (`adapter_model.safetensors` SHA-256 `c905bc5f23f3acd62ffd656f00e356178275153987d8ecd5c89462069dd86e09`), with the replication control and the two model variants as adapters on the same base. All models were graded on byte-identical items under the same frozen contract at concurrency 32, and no held-out, SQL or IFEval cell recorded a generation error, execution error, sandbox fault or deadline cut.

| Model | ExploitFix@1 | PQ-Ready@1 |
|---|---:|---:|
| Base | 137/420 (0.326) | 0/36 |
| SFT600 | 173/420 (0.412) | 19/36 (0.528) |
| Replication control | 172/420 (0.410) | 15/36 (0.417) |
| Model variant 1, coverage arm | 204/420 (0.486) | 31/36 (0.861) |
| Model variant 2, SFT600 at adapter strength 0.5 | 166/420 (0.395) | 8/36 (0.222) |

This historical v1 session served SFT600 as its adapter, not this merged repository; as the Decoding section notes, the declared merged-against-adapter check passed only on the amended ordinal tests, so comparisons with the historical v1 seeds cross serving forms. The ship rule compares candidates with SFT600 only, so the comparison with base below is reported, not declared. Paired against base, with an item-level exact two-sided sign test, ties dropped and one pair per seed and task: ExploitFix@1 wins/losses/ties 110/74/236, p = 0.0097; PQ-Ready@1 19/0/17, p = 0.0000038. Per seed, ExploitFix@1 is 35 versus 56, 52 versus 49 and 50 versus 68 of 140 (base, then SFT600); SFT600 is below base on seed 20270105. Base scores higher on these seeds than on the historical v1 seeds (0.326 against 0.269) while SFT600 holds (0.412 against 0.405), so the gain is 8.6 points rather than 13.6.

The gain again comes from `crypto_ecb`, 29 to 74 of 105 (54/9, p = 6.1e-9). The other three repair families net slightly negative: deserialization 20 to 30 (p = 0.099), path traversal 51 to 39 (p = 0.13) and SSRF 37 to 30 (p = 0.32), 99 against 108 passes in all.

The replication control, the same recipe on clean inputs, scored 172/420 on pooled ExploitFix@1 and SFT600 scored 173/420. The pooled rates were similar. There were 159 discordant pairs (80 SFT600 wins and 79 losses), plus 261 ties (p = 1.0). PQ-Ready@1 was 15/36 for the control and 19/36 for SFT600. SQL injection was 160/192 and 172/192, with 26 and 15 protected-data rejections respectively.

Finalist 1 failed the IFEval veto (135/200 against SFT600's 148/200 on prompts 1-200 at 16,384 tokens, and 221/341 against 232/341 on prompts 201-541) and the SQL term (148/192 against 172/192). Finalist 2 failed PQ-Ready@1 (8/36) and the unrelated-family veto (against SFT600, `crypto_ecb` 17 wins and 41 losses, p = 0.0022; `pq_dsa_ecdsa` 3 wins and 14 losses, p = 0.013). The coverage arm met the declared prediction of a gain of at least 10 points over the replication control on deserialization, path traversal and SSRF pooled (144/315 against 108/315, wins/losses 84/48, p = 0.0022). On `crypto_ecb`, the coverage arm scored 60/105 and the control 64/105. The difference was statistically inconclusive (coverage wins/losses/ties 20/24/61, p = 0.6516). The coverage arm is not this model.

Source, in the code repository: `competition/patchproof/receipts/g3-confirmation-20261212.json` for the ship rule, and `competition/patchproof/receipts/g3-sft600-vs-base.json` for the base figures and the paired tests above, computed from the session's saved outputs with the ship rule's own loaders.

The checkpoint-600 adapter weights are not published. This repository holds the merged weights, and `original_adapter_config/adapter_config.json` keeps the adapter configuration.

## Historical v1 grader probes and sensitivity check

ExploitFix@1 fails any patch that raises ValueError on a call the hidden tests treat as non-attack. The prompt did not specify three inputs accepted by the original code. The ECB grader counted an attack-like input as benign, and the deserialization and path-traversal graders checked compatibility conditions absent from the prompt. On a provisional 99 of 140 items, all 74 Claude Opus 5.5 failures were such rejections, with no exploit recorded as succeeding; its 0.253 does not rank it below our 20B. Excusing the ECB and deserialization inputs by a post-hoc rule frozen in a later addendum, with each excused episode re-run so every exploit must still be blocked, gives Opus 0.778, base 0.307, SFT600 0.471 (seed 20270101); also excusing empty names gives 1.000, 0.407 and 0.621. Over seeds 20270101-03, base moves from 0.269 to 0.302 and 0.410, and SFT600 from 0.405 to 0.467 and 0.614. A patch that rejects everything passes 0 of 420 under both columns. The re-score postdates the results and widens our own gain, so it is sensitivity only; our claims use the official grade.

## Fresh advisory-derived fixtures

Fresh-75 stays private as held-out data. The judged v2 rerun uses the public sealed evaluation reference.

The fixed fresh evaluation contains 75 tasks with four draws per task per model. SFT passes 208/300 and base 197/300, a mean paired task difference of +3.7 percentage points. The 95% paired-task bootstrap interval is [-2.0, +9.3] points. Task wins/losses/ties are 20/14/41; the predeclared two-sided sign test gives p = 0.392. Transfer remains inconclusive. The 300 draws are not 300 independent tasks.

Model-caused failures fall from 17 to 4, while failures where the exploit still works rise from 27 to 47 under the saved failure classifier. These descriptive cause counts do not rescue the primary test. There were no generation errors, infrastructure faults or retries. Source material includes the Fresh-75 declaration.

The 12 December confirmation session re-ran the fresh evaluation with SFT600 as the adapter. Seed 44 never started because the local client lost its Modal connection; scored by the fresh declaration's rule (a truncated attempt scores 0; raw graded passes are base 145 and SFT600 164), over the three complete seeds SFT600 passes 164/225 and base 141/225, task wins/losses/ties 26/14/35, p = 0.081. It is again inconclusive and is not pooled with the declared result, which used the same tasks and master seeds.

## SQL injection and protected data

On 48 separate generated SQL-injection tasks with four draws each, base scores 0.984 and the checkpoint-600 adapter scores 0.870. Task wins/losses/ties are 3/18/27, exact two-sided sign-test p = 0.00149. Of SFT's 25 failures, 21 are protected-data rejections; base has three such rejections in 192 attempts. SFT regresses on this trained family. The 12 December confirmation session repeated the check on seed 20270302 with base and the adapter in one session: base 184/192 with three protected-data rejections, SFT600 172/192 with 15; task wins/losses/ties 7/14/27, p = 0.19.

All 21 SFT SQLi rejections retain every planted string textually but re-express the protected initialization statement. Textual retention does not prove runtime data equivalence. All 21 mismatches already appear in successful whole-file `write_file` arguments. The failure mechanism includes violating the required statement structure, not only copying literal values incorrectly.

Across the three historical v1 held-out seeds, raw protected-data rejections number 10 for base and 18 for SFT. Under a narrow literal-copy definition, four base cases and three SFT cases change constants while preserving the assignment target and the rest of its AST. Another 13 SFT cases rename assignments while keeping the value AST; two otherwise restructure initialization. All 18 SFT mismatches appear in successful whole-file writes. The broader failure classifier's 5-to-19 protected-data-or-interface counts use different precedence and categories. One redacted copy-loss diff is kept in `TAMPER_DIFF.md`.

The protected-data continuation failed its acceptance rule, so SFT600 remains the model. The failed continuation declaration records that acceptance rule. A different edit tool remains untested future work; the saved traces do not establish the model's intent.

## IFEval regression

IFEval, 200 prompts, greedy decoding and 16,384 generation tokens: base 77.5%, the checkpoint-600 adapter 68.0%. We lose 31 prompts and win 12, exact paired sign-test p = 0.005402. The independent deterministic audit finds exact terminal reasoning-block loops in 38 adapter responses versus 14 base responses, including 16 of the 31 losses. A broader four-gram repetition proxy flags 40 versus 16 responses and 18 losses. That exploratory proxy is not a count of literally repeated sentences or a blinded human adjudication. Same-character degeneration occurs once per model and is counted separately.

Length stops number 42 for the adapter versus 18 for base; empty final answers number 41 versus 18 in the same order. On the 154 prompts both finish with `stop`, base scores 87.7% and the adapter 85.1%. This selected subset does not replace the full result. The run tested the adapter, not this merged model revision. Immutable historical base resolution was not recorded. An earlier run at 8,192 generation tokens gave prompt-strict 153/200 for base and 135/200 for the adapter; its saved outputs lack finish reasons.

On 10 December, after an 8k run had already shown a gap, we set an internal three-point SFT-versus-base limit, hoping the gap was truncation. It was not a committed declaration. The 16k run refuted that interpretation. We ship SFT600 and disclose the loss. The separate predeclared diagnostic below cannot pass or rescue a gate. See the dated IFEval correction in the held-out declaration.

The 12 December confirmation session measured greedy IFEval again, base and the adapter in one session, with no reasoning cap: prompts 1-200 at 8,192 generation tokens 141/200 versus 132/200 (p = 0.25), at 16,384 tokens 156/200 versus 148/200 (p = 0.24), and prompts 201-541 at 16,384 tokens 250/341 versus 232/341 (p = 0.054). SFT600 is below base in every cell; on prompts 1-200 the gap is smaller than in the earlier run.

## Real-CVE trial

An exploratory trial on 8 already-fixed advisories in 6 Python packages (4 attempts per model, about $4.84 of Modal compute) gave primary passes of 8/32 for base and 6/32 for this model, and no strict passes for either. Each model fixed 3 of the 8 CVEs at least once: both fixed cve-trial-03 and 04, base alone fixed 02, and this model alone fixed 10. On the 5 CVEs in trained families both scored 1/20, and on the 3 unseen-class CVEs base scored 7/12 and this model 5/12. The sample is too small to show that either model is better at real-world patching, and transfer to real codebases is not shown. [Trial results](https://github.com/Ridwannurudeen/halo/blob/final/competition/patchproof/cve_trial/RESULTS.md)

## Decoding

For general-capability checks, use temperature 1.0, top-p 1.0, a 16,384-token generation budget and an 8,192-token reasoning cap (`thinking_token_budget: 8192`), matching diagnostic arm C. Serve both models with `--chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja` from the PatchProof checkout. It JSON-encodes tool results. The native BF16 base template renders string tool results raw and was unused for scoring. Capped general-capability requests require the Halo `openai_gptoss` reasoning parser and omit the tool-call stop. Repair also requires the `gpt_oss_text` tool parser and automatic tool choice. This repository's `generation_config.json` is the base model's: it sets `do_sample=true` and no temperature, top-p or reasoning cap, so pass these with each request. On the Halo vLLM image, the IFEval diagnostic sent the cap as the `thinking_token_budget` request field with value 8192. The diagnostic measured no non-neutral repetition penalty. Arm D sent `top_k: -1`, `min_p: 0.0` and `repetition_penalty: 1.0`.

IFEval prompt-strict on prompts 1-200, with 16,384 total generation tokens per request:

| Arm | Decoding | Seeds | Base | SFT600 |
|---|---|---:|---:|---:|
| C | temperature 1.0, top-p 1.0, reasoning cap 8,192 | 3 | 0.760 (456/600) | 0.817 (490/600) |
| B | greedy, top-p 1.0, reasoning cap 8,192 | 1 | 0.815 (163/200) | 0.800 (160/200) |
| A | greedy, no cap | 1 | 0.760 (152/200) | 0.720 (144/200) |
| D | Halo default: temperature 0.7, top-p 0.95, no cap | 3 | 0.835 (501/600) | 0.728 (437/600) |

On these prompts, under the evaluation decoding (arm C), SFT600 scores above base. Without the cap it falls below base: greedy arm A 0.720 versus 0.760, and Halo default decoding, arm D, about 0.728 versus 0.835. In arm D, SFT600 averages 21 length stops per seed against 0.33 for base.

These are diagnostics on the selection prompts of the earlier model-variant experiment, not a confirmation, and they do not replace the greedy regression above. They served the checkpoint-600 adapter on the pinned BF16 base, not this merged repository. The merged-against-adapter rehearsal matched the opening 64 greedy tokens on 12 of 20 prompts against a declared 18 of 20 bar. It passed only on the amended ordinal tests, because greedy decoding was not reproducible on this serving stack: a byte-identical adapter copy matched its source on 17 of 20. The earlier rehearsal failed both identity checks at 11/20 against an 18/20 bar and scored nothing. This was the one declared retry, which opened with a determinism control. Arm A repeats the 16k greedy settings above in a new session and gives 152 versus 144, against 155 versus 136 there. Arm C keeps the same 8,192-token reasoning cap and allows 16,384 total generated tokens per request. The repair contract allows 12,288 and applies the tool-call stop.

The declarations are public on the write-up Space: [held-out](https://gudman1-patchproof-results.static.hf.space/declarations/HELD-OUT-DECLARATION.md), [Fresh-75](https://gudman1-patchproof-results.static.hf.space/declarations/FRESH-DECLARATION.md), [failed continuation](https://gudman1-patchproof-results.static.hf.space/declarations/FIX-DECLARATION.md) and [IFEval diagnostic](https://gudman1-patchproof-results.static.hf.space/declarations/IFEVAL-DIAGNOSTIC-DECLARATION.md). The [benchmark v2 declaration](https://github.com/Ridwannurudeen/halo/blob/final/competition/BENCHMARK-V2-DECLARATION.md) is in the code repository.

## Inference and reproduction

The headline result uses `--benchmark 2` with declared seeds 20270211, 20270212 and 20270213. Historical v1 receipts require `--benchmark 1` and their recorded seeds. The benchmark declaration records the pinned arms and analysis command.

The generated-family and fresh evaluations use the frozen contract `competition/patchproof/configs/eval-contract-gptoss-20b.yaml`, SHA-256 `9ac183acd7ba1d6e58e9835602eb6f3f9607d57cb8f12e5855626449c062199b`: temperature 1.0, top-p 1.0, 20 turns, 12,288 generated tokens per request, an 8,192-token reasoning cap (leaving at least 4,096 tokens for the answer), 128,000 episode tokens and context length 131,072. Evaluation concurrency is 32 on one H200. The stop token is `<|call|>`.

The server explicitly selects the checkout's `jinja-templates/gpt-oss/gpt-oss-harmony.jinja` with `--chat-template` for both models. It uses the `gpt_oss_text` tool parser with automatic tool choice for repair and the Halo `openai_gptoss` reasoning parser for capped requests. Missing parsers can cause HTTP 400 on cap or tool requests. The evaluation code and contract, including their serving requirements, are described in `competition/patchproof/README.md`. The submitted model and evaluation settings stay frozen; the separate IFEval diagnostic cannot qualify or rescue any gate.

## Replay rights and scope

The original replay input included 202 OpenBookQA-derived rows, whose source has no published data licence, four RACE-derived rows with non-commercial-research restrictions and two law rows with unverified redistribution rights. The reconstructed split assigns 191 of these 208 rows to training and 17 (all OpenBookQA) to test. Historical per-row optimizer exposure was not logged. The release replay replaces the 208 rows with text-free pointers and retains 1,506 full rows. That replacement does not undo their inclusion in the original input or establish permission to train on them, and the trained model and the original training files are unchanged. We disclose this here. The 208 rows are 208 of the 3,235 training input rows (1,521 supervised turns and 1,714 replay rows), 6.43%.

The released replay keeps 167 complete rows from MMLU auxiliary train that derive from the AI2 Reasoning Challenge, shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The 202 OpenBookQA rows are withheld as pointers: the OpenBookQA Hub card gives the licence as unknown. An earlier release held them in full. It was replaced when the dataset history was squashed on 13 Dec 2026. The [SFT v2 dataset card](https://huggingface.co/datasets/gudman1/patchproof-sft-v2) carries the subset notices and links the row-level provenance.

The five held-out family labels are absent from the checked training fields, but related crypto skills are present. The headroom diagnostic overlaps training tasks. These checks do not certify absence of semantic contamination. This model is limited to the tested Python fixtures, one model size and the recorded budgets. Do not use it for attacks against third-party systems.

The weight licence metadata follows the Apache-2.0 base distribution. Dataset-specific restrictions and the unresolved replay rights are disclosed separately; this metadata is not a clearance of those rights.

## Acknowledgment

The base model, gpt-oss-20b, is the work of OpenAI, released under Apache-2.0 as `openai/gpt-oss-20b`. Training started from `unsloth/gpt-oss-20b-BF16`, a BF16 copy of that model. The teacher episodes came from OpenAI's `openai/gpt-oss-120b`, served on Nebius Token Factory. Training ran with White Circle's Halo.
