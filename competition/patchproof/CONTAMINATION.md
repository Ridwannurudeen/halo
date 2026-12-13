# Training and evaluation overlap

The judged benchmark v2 uses newly generated instances of five repair and migration families. Those families are held out from the SFT600 repair data. The overlap audit found no matching source, normalized AST or skeleton between the judged items and the SFT task catalog used to build the model. The evaluation still reuses templates across its own items. [Benchmark v2 declaration](../BENCHMARK-V2-DECLARATION.md) · [Benchmark v2 receipt](receipts/benchmark-v2-result.json)

## What was compared

Run from the checkout root with the CPU dependencies in [REPRODUCE.md](REPRODUCE.md#one-command-reproduction) and `cryptography` with ML-DSA support, as pinned in `uv.lock`.

```sh
python3 -m competition.patchproof.contamination_audit
```

The audit checks the pinned public files, selects only the 283 catalog tasks named by the 1,521 released teacher turns and takes user messages from those turns and the complete replay rows (1,708 in the earlier release, 1,506 after the OpenBookQA rows were withheld). For each declared seed it reconstructs the judged items in memory with the evaluator's sealed-reference screen and checks their task ID and source digest against the declaration. All three digests matched, each with 152 items and zero screened replacements. The audit compares content statically and prints aggregate counts. [Dataset pins and release checksums](data/README.md) · [Audit code](contamination_audit.py) · [Declared item digests](../BENCHMARK-V2-DECLARATION.md#seeds-and-items)

| Reference for the 456 regenerated judged items | Comparison | Exact matches | Items at or above 0.85 | Highest Jaccard |
|---|---|---:|---:|---:|
| SFT repair task catalog, selected rows | Source, reference fix and hidden tests | 0 | 0 | 0.241047 |
| Public sealed reference | Source, reference fix and hidden tests | 0 | 0 | 0.486253 |
| SFT teacher turns | Actual user messages vs. rendered eval prompts | 0 | 0 | 0.219020 |
| Complete replay rows | Actual user messages vs. rendered eval prompts | 0 | 0 | 0.000000 |

The similarity calculation uses sets of eight consecutive lowercase identifier-like tokens. Exact text matches use the original strings. The source checks also found zero matches against either the selected SFT tasks or the sealed reference by raw source SHA-256, normalized AST SHA-256 and skeleton SHA-256. The normalized AST ignores formatting and comments. The skeleton additionally normalizes names, literals, containers and top-level statement order. These are comparison rules for visible artifacts. The prompt comparison covers complete user messages, and the task comparison covers the catalog's reference fixes and tests. The judged items in this audit are regenerated, not the stored copies the scored runs used. Their task IDs, vulnerable source and prompts match the declaration. The PQ hidden tests contain an ML-DSA signature, and signing is randomized, so every PQ test body differs between builds. The audit therefore does not verify the scored hidden tests byte for byte. The audit does not measure overlap in teacher answers or the 208 withheld replay messages. [Overlap rules](overlap_report.py)

## Template reuse within evaluation

| Family | Judged items across the three seeds | Distinct source hashes | Distinct skeletons |
|---|---:|---:|---:|
| ECB | 105 | 105 | 6 |
| Deserialization | 105 | 105 | 23 |
| Path traversal | 105 | 105 | 35 |
| PQ signature migration | 36 | 36 | 6 |
| SSRF | 105 | 105 | 29 |

ECB and PQ signature migration each draw from a fixed pool of six skeletons across the seeds. They also have related training topics in symmetric crypto repair and PQ key exchange, respectively. All families use the same repair prompt format and tool interface. Variations in source and prompt text can leave the underlying repair problem similar. The v2 receipt therefore includes skeleton-based tests. For example, the pooled PQ p-value is 0.000244140625 and the skeleton p-value is 0.0625. [Split rules](split.py) · [Task prompt renderer](tasks.py) · [Benchmark v2 receipt](receipts/benchmark-v2-result.json)

## Training inputs and development data

- **Teacher data.** SFT600's repair input contains 1,521 per-turn rows derived from grader-verified episodes on 283 tasks in 12 training families. The teacher was `openai/gpt-oss-120b` served by Nebius. Preparation checks the task's training split and family and verifies the submitted repair before extracting turns. Halo applied a row-level split to the inputs. The overlap audit covers every released repair row, including those assigned to the trainer's internal test split. [Training receipt summary](EVIDENCE.md#training) · [SFT preparation](prepare_sft.py) · [Teacher provenance](../cards/MODEL_CARD.md)
- **Replay data.** The BF16 base answered prompts from pinned training splits of GSM8K, MMLU auxiliary train, Dolly and Glaive. The original run used 1,714 replay rows. The public release preserves 208 as text-free provenance pointers (202 OpenBookQA, 4 RACE, 2 aux_law_90s). The audit as run covered the 1,708 rows that were complete in the earlier release; it was not re-run on the 1,506 complete rows of the current release, which are a subset of those. The original answers for the 208 pointers are needed to reproduce the original inputs byte for byte. [Replay sources and release limits](REPRODUCE.md#1-inputs) · [MMLU row provenance](receipts/mmlu-aux-provenance.json)
- **Development data.** Headroom contains 71 of the 283 SFT task IDs and 72 GRPO training prompts. The advisory set supported checkpoint and GRPO development. The SQL checks measure capability in a trained family and are separate diagnostics. Fresh-75 is also reported separately and is outside this public overlap audit. [Disclosed data uses](../submission.yaml) · [Diagnostic evidence](EVIDENCE.md)

## What the seeds establish

The declared seeds fix the generated task set for both arms when used with the same generator, sealed reference and validation rules. The receipt digest binds task IDs and vulnerable source. The declared launch code also fixes how prompts, tests and reference fixes are built. The PQ test signatures are the exception. They are randomized at each build, while the key and message stay fixed by the seed. Task IDs can repeat across seeds because they name a family and variant index. Pairing uses the seed as well as the task ID. The seeds do not make the models' sampled answers deterministic or make related skeletons independent. Earlier observations informed family selection and v2 benchmark design, before the declared v2 runs. [Declaration and analysis rules](../BENCHMARK-V2-DECLARATION.md) · [Dataset digest code](public_exports.py)

The comparison shares the same pinned BF16 base between arms. We cannot audit its full pretraining corpus or the teacher's training corpus. Prior exposure to public advisory material, common repair patterns, upstream replay tasks or similar code remains possible. The audit establishes separation for the tested artifacts and comparisons. It cannot establish that the models had never seen related problems. [Model and data provenance](../cards/MODEL_CARD.md)
