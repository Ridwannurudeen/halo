# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, nebius, firecrawl, white-circle
- Team lead: @Ridwannurudeen
- Branch of the public fork that holds the final code: final

## What changed and why

A plausible repair can leave users exposed or break legitimate use. PatchProof checks both. We trained a LoRA with Halo SFT on verified Python repairs and general replay, then merged checkpoint 600 into the BF16 base.

## Result

On pre-registered benchmark v2 (seeds 20270211, 20270212 and 20270213), ExploitFix@1 rose from **139/420 (33.10%) to 168/420 (40.00%)**. The declared two-sided sign test gave 67 merged wins, 38 losses and 315 ties (p = 0.0060160815152493306). PQ-Ready@1 rose from **0/36 to 13/36** (pooled p = 0.000244140625, skeleton p = 0.0625). Both pinned full models ran on one H200 each at concurrency 32. [Declaration](BENCHMARK-V2-DECLARATION.md) · [Measured points](submission.yaml) · [Receipts](patchproof/EVIDENCE.md)

**Replication.** On 13 Dec 2026 we reran the declared test once, logged out, with no Hugging Face token in any container. ExploitFix@1 went from 144/420 to 177/420 (77 wins, 44 losses, 299 ties; p = 0.0034509399701825563) and PQ-Ready@1 from 0/36 to 13/36. This replicates the declared test; the declared numbers above stand. Per-family results are noisy secondary results: deserialization gave p = 0.033 and path traversal p = 0.60 here, the reverse of the declared run. [Replication receipts](patchproof/receipts/benchmark-v2-rerun-result.json)

- Path traversal rose from 82/105 to 97/105. Deserialization tied at 48/105. SSRF rose from 7/105 to 17/105 with skeleton p = 0.11846923828125. ECB rose from 2/105 to 6/105. All six merged ECB passes came from one skeleton (p = 1.0 across skeletons).
- The declared sensitivity excluding ECB was 137/315 versus 162/315, with 62 wins, 37 losses and 216 ties (p = 0.015432364507309008).
- Historical benchmark v1 scores were 113/420 versus 170/420. On separate v1 confirmation seeds 20270104–06, base and the checkpoint-600 adapter scored 137/420 versus 173/420 and 0/36 versus 19/36 PQ. Adapter-to-merge matched 12/20 against an 18/20 bar. Amended ordinal checks passed.
- Fresh-75 transfer was inconclusive (197/300 base, 208/300 merged, p = 0.392). A partial adapter rerun was also inconclusive (141/225 versus 164/225, p = 0.081).
- With the adapter, greedy 16,384-token IFEval fell from 155/200 to 136/200. GSM8K CoT flexible extraction was 0.968 versus 0.960. Lenient MMLU-Pro was 0.667 versus 0.733. [Measured points](submission.yaml) · [Receipts](patchproof/EVIDENCE.md)

**Real CVEs.** An exploratory trial on 8 real, already-fixed advisories in 6 Python packages (4 attempts per model, about $4.84) gave primary passes of 8/32 for base and 6/32 for the tuned model, and 0 and 0 strict passes. On the 5 CVEs in trained families both scored 1/20. On the 3 unseen-class CVEs base scored 7/12 and tuned 5/12. The tuned model called `submit_patch` in 12 of 32 attempts and base in 0, so all of base's passes came from the declared final-workspace fallback. The harness returned bare errors for unknown tool arguments, which accounts for 145 of base's 154 tool errors. The sample is too small to show that either model is better at real-world patching, and transfer to real codebases is not shown. [Trial results](patchproof/cve_trial/RESULTS.md)

**Declared decoding for both models.** Use temperature 1.0, top_p 1.0 and an 8,192-token reasoning cap (vLLM `thinking_token_budget`) with Halo's Harmony template and reasoning parser. Repair adds the tool parser and tool-call stop, with 12,288 tokens per turn and 4,096 reserved for the answer. General judging uses 16,384 tokens without that stop. This IFEval diagnostic scored 456/600 versus 490/600 across three seeds on prompts 1–200.

## How to reproduce

[Serve the pinned BF16 base or merged checkpoint](patchproof/README.md#serving-and-evaluation) and set `VLLM_SERVER_URL`. This is `run.command`, one cell: the shipped model at the first declared seed.

```bash
python competition/patchproof/eval_patchproof.py --model gudman1/patchproof-gptoss20b-sft600-merged --seed 20270211 --benchmark 2 --concurrency 32 --require_contract_sha256 9ac183acd7ba1d6e58e9835602eb6f3f9607d57cb8f12e5855626449c062199b
```

`finetune.eval_command` covers the full comparison: set `MODEL` to `unsloth/gpt-oss-20b-BF16` or `gudman1/patchproof-gptoss20b-sft600-merged` and `SEED` to 20270211, 20270212 and 20270213 in turn, one H200 per cell. Then check and pool the six cells with `reproduce.sh check` and `aggregate`. [Evaluator steps](patchproof/README.md#running-the-evaluator) · [One-command reproduction](patchproof/REPRODUCE.md#one-command-reproduction)

Measured benchmark v2 evaluator time was 690.8–821.1 seconds per cell after serving started. The [pinned eval archive](https://huggingface.co/datasets/gudman1/patchproof-eval-tasks/tree/b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce) is public and requires no token. Its sealed reference is required for overlap screening. We recomputed the aggregate from the original run directories. The CPU verifier (`reproduce.sh verify`) cross-checks the six saved cell summaries and recomputes the p-values from the paired counts in the aggregate receipt. A new model run uses sampled decoding and may produce different scores. [Overlap audit](patchproof/CONTAMINATION.md)

The 13 Dec replication confirmed anonymous access: every container had no Hub token and an empty cache, and the pinned models and eval archive downloaded logged out. It used the Modal launcher, not the Docker steps, which are tested only with Docker stubbed out.

## Contamination

Five scored generator families were held out of checked training inputs. Judged items regenerate from seed and undergo sealed-reference screening. Generated tasks carry the `patchproof-9c41e7f2-canary` marker. Fresh-75 draws on advisories dated 2025-08-06 or later and stays private as held-out data. The judged v2 rerun uses the public sealed reference.

## What it builds on

GPT-OSS and the Unsloth BF16 distribution, GSM8K, MMLU auxiliary train (Hub label MIT), Dolly and Glaive. ARC retains CC-BY-SA-4.0. OpenBookQA has no published data licence. The 202 OpenBookQA, 4 RACE and 2 law prompts (208 of the 1,714 replay rows) are withheld from the public replay file as text-free pointers. The training data and the trained model are unchanged. After the download, `python competition/patchproof/rebuild_pointers.py --replay patchproof-sft/replay.jsonl --prompts_only` verifies all 208 prompt hashes from public data; it does not recover the original answers. [Credits and versions](submission.yaml)

[PatchProof SFT v2](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/tree/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf) and the separate [training task archive](https://huggingface.co/datasets/gudman1/patchproof-train-tasks/tree/1fffa8a950bcbed656ae3ad78135535a22edce18) are public and require no token. [Pinned release SHA-256s](patchproof/data/README.md#sft-v2-release-checksums)

Evaluation sources include IFEval, MMLU-Pro and GitHub/OSV advisories. GLM-5.4 and gpt-oss-120b drafted exercises on Nebius. Reference runs included Claude Opus 5.5 via OpenRouter. [Source and license details](patchproof/REPRODUCE.md)

## Limits

ECB and PQ each reuse six reserved skeletons across seeds. The pooled PQ test describes those items. A generator-informed patcher solves the generated tier mechanically. SQL repair regressed. PQ-Ready@1 checks ECDSA-to-ML-DSA-65 migration through interoperability, known-answer vectors and functional tests.

The historical v1 grader missed cross-route authentication failures in 21 of 25 official base ECB passes and 58 of 71 official merged ECB passes. The separate audit leaves 4/105 and 13/105. The original frozen scores remain in the historical record.

## Platforms used

Modal ran one-H200 SFT (53m 31s for the 764-step replication control), merges, evaluation and sandboxing ($450.64 billed for 5 to 12 Dec UTC, including the two benchmark v2 sessions at $8.77 and $8.00; the 13 Dec replication, about $9.58 estimated, came after). Nebius served teacher rollouts, advisory drafting and reference runs. Tavily and OSV supplied advisory candidates. Firecrawl scraped 574 pages. White Circle supplied GRPO rewards and scored 3,095 available final patches from 3,216 saved episodes offline; the other 121 had no patch and were not sent. Hugging Face hosts artifacts and the write-up Space, and ran development GRPO. Reference runs cost $17.59 on Nebius and $12.34 on OpenRouter. [Usage and spend](../release/PLATFORMS-USED.md)

Hugging Face Spaces hosts the [PatchProof write-up](https://huggingface.co/spaces/gudman1/patchproof-results).

## Acknowledgment

- Rules read and accepted by: @Ridwannurudeen, 2026-12-05
