---
license: other
pretty_name: PatchProof SFT v2
language: [en]
task_categories: [text-generation]
tags: [patchproof, halo-competition, white-circle-halo-competition, security, code-repair, tool-use, synthetic]
configs:
- config_name: tasks
  data_files:
  - split: train
    path: tasks.jsonl
- config_name: sft
  data_files:
  - split: train
    path: sft.jsonl
- config_name: replay
  data_files:
  - split: train
    path: replay.jsonl
---

# PatchProof SFT v2

Prepared for the White Circle Halo Competition. This is the training input of [`gudman1/patchproof-gptoss20b-sft600-merged`](https://huggingface.co/gudman1/patchproof-gptoss20b-sft600-merged), a fine-tune of OpenAI's gpt-oss-20b trained with White Circle's Halo (supervised fine-tuning, checkpoint 600). It is not an OpenAI release.

The dataset is public and requires no token. An earlier release held 202 OpenBookQA replay rows in full. It was replaced when the repository history was squashed on 13 Dec 2026, and its revision no longer resolves. The current release, revision [`53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf`](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/tree/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf), carries those rows as text-free pointers. It differs from the earlier release only in `replay.jsonl`, `sft600-replay-split.json` and this README. The SFT rows, the tasks and the trained model are unchanged.

The write-up is the [PatchProof results Space](https://huggingface.co/spaces/gudman1/patchproof-results). The code that built this data (`generator.py`, `teacher_smoke.py`, `reobserve.py`, `prepare_sft.py`, `build_replay.py` and `rebuild_pointers.py`) is under `competition/patchproof/` in the [Halo fork, branch `final`](https://github.com/Ridwannurudeen/halo/tree/final).

## Contents

- tasks: 380 rows; HF split `train`.
  Families: {"command_injection": 35, "crypto_padding_oracle": 35, "crypto_prng_token": 35, "crypto_rsa_e3": 35, "crypto_weak_hash": 35, "idor_authz": 35, "pq_kem_ecdh": 15, "pq_kem_rsa": 15, "regex_dos": 35, "sql_injection": 35, "template_injection": 35, "xss_sanitize": 35}.
  Classes: {"Broken object-level authorization (IDOR)": 35, "CBC padding oracle": 35, "Command injection": 35, "Cross-site scripting (missing output encoding)": 35, "ECDH exchange to migrate to ML-KEM": 15, "Predictable tokens from a non-cryptographic PRNG": 35, "RSA transport to migrate to ML-KEM": 15, "ReDoS-prone regular expression": 35, "SQL injection": 35, "Template injection": 35, "Unpadded low-exponent RSA": 35, "Unsalted weak password hashing (MD5/SHA-1)": 35}.
- sft: 1521 rows; HF split `train`.
  Families: {"command_injection": 162, "crypto_padding_oracle": 146, "crypto_prng_token": 170, "crypto_rsa_e3": 74, "crypto_weak_hash": 35, "idor_authz": 150, "pq_kem_ecdh": 64, "pq_kem_rsa": 58, "regex_dos": 136, "sql_injection": 138, "template_injection": 220, "xss_sanitize": 168}.
  Classes: {"Broken object-level authorization (IDOR)": 150, "CBC padding oracle": 146, "Command injection": 162, "Cross-site scripting (missing output encoding)": 168, "ECDH exchange to migrate to ML-KEM": 64, "Predictable tokens from a non-cryptographic PRNG": 170, "RSA transport to migrate to ML-KEM": 58, "ReDoS-prone regular expression": 136, "SQL injection": 138, "Template injection": 220, "Unpadded low-exponent RSA": 74, "Unsalted weak password hashing (MD5/SHA-1)": 35}.
- replay: 1714 rows (1506 full rows and 208 text-free pointers); HF split `train`.
  Families: {"replay_format": 375, "replay_knowledge": 375, "replay_math": 375, "replay_tool_use": 589}.
  Classes: {"unrecorded": 1714}.

## Generation and provenance

Template tasks: `generator.py` builds services and tests; `generate.py` validates and `split.py` assigns families to splits.
Optional model diversification is validated by the same hidden grader. Recorded generator labels (rows per label):
{"template:patchproof-1": 380}.
Nebius model IDs are the recorded `nebius:` labels, not inferred from a default.
`prepare_sft.py` keeps submitted training episodes only after the hidden grader passes the patch; it preserves tool schemas and renders teacher reasoning for SFT.
The teacher was `openai/gpt-oss-120b`, served on Nebius Token Factory. A second PQ teacher pass used a teacher-only API hint; the hint is excluded from training rows.
The Glaive replay rows are 250 call records and 339 no-call records, which are 113 distinct records repeated three times.

Replay uses base-model self-distillation with deterministic source-specific checks. Source cards and licences (verified 2026-12-07):
- [cais/mmlu](https://huggingface.co/datasets/cais/mmlu): mit (Hub label); revision `c30699e8356da336a370243923dbaf21066bb9fe`, config `auxiliary_train`, split `train`, 375 rows; answering model `unsloth/gpt-oss-20b-BF16`. By audited upstream set: ARC (CC BY-SA 4.0) 167 rows kept in full; OpenBookQA 202 rows withheld as pointers; RACE 4 rows withheld (non-commercial research restriction); aux_law_90s 2 rows withheld (redistribution rights unverified).
- [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k): cc-by-sa-3.0; revision `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, config `None`, split `train`, 375 rows; answering model `unsloth/gpt-oss-20b-BF16`.
- [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2): apache-2.0; revision `e7f4b6456019f5d8bcb991ef0dd67d8ff23221ac`, config `None`, split `train`, 589 rows; answering model `unsloth/gpt-oss-20b-BF16`.
- [openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k): mit; revision `740312add88f781978c0658806c59bc2815b9866`, config `main`, split `train`, 375 rows; answering model `unsloth/gpt-oss-20b-BF16`.
Source licences continue to apply to all reused material; no blanket relicensing is asserted over third-party records or trained model weights. The per-row `mit` label on MMLU rows copies the `cais/mmlu` Hub label of the intermediary. It does not describe each upstream source.

### Licence notices by source

- GSM8K (375 rows): MIT, Copyright (c) 2021 OpenAI. See the [GSM8K licence](https://github.com/openai/grade-school-math/blob/master/LICENSE).
- MMLU auxiliary train (375 rows, of which 167 are complete ARC rows): MIT for the MMLU compilation, Copyright (c) 2020 Dan Hendrycks. See the [MMLU licence](https://github.com/hendrycks/test/blob/master/LICENSE). The rows come from upstream sets with their own terms, listed below.
- Glaive function calling v2 (589 rows): Apache-2.0.
- Dolly (375 rows): see the Dolly notice below.

**ARC.** 167 MMLU auxiliary-train prompts derive from the AI2 Reasoning Challenge (`arc_easy` 81, `arc_hard` 52, `science_elementary` 19, `science_middle` 15). Credit goes to Peter Clark and colleagues (2018), *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge*. MMLU auxiliary train reformatted the prompts and `unsloth/gpt-oss-20b-BF16` supplied new answers, so these are modified records. They are published in full and shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [pinned AI2 ARC card](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md).

**OpenBookQA.** 202 prompts came from OpenBookQA (AI2, Mihaylov et al., 2018). MMLU auxiliary train reformatted them and the base model supplied new answers. OpenBookQA has no published data licence. The [`allenai/openbookqa` dataset card](https://huggingface.co/datasets/allenai/openbookqa/blob/388097ea7776314e93a529163e0fea805b8a6454/README.md) at revision `388097ea7776314e93a529163e0fea805b8a6454` says `license: unknown`. The official `OpenBookQA-V1-Sep2018.zip` contains no licence file. The Apache-2.0 licence on [github.com/allenai/OpenBookQA](https://github.com/allenai/OpenBookQA) covers only the experiment code. Hub [pull request 4](https://huggingface.co/datasets/allenai/openbookqa/discussions/4), which tried to label the dataset Apache-2.0, was rejected, and [discussion 7](https://huggingface.co/datasets/allenai/openbookqa/discussions/7), which asks for a data licence, has no answer. This release therefore withholds the 202 rows as text-free pointers and claims no licence for them.

**Dolly.** The 375 Dolly-derived records retain [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Attribution: Copyright (2023) Databricks, Inc.; created by Databricks employees. The [source card at revision bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a](https://huggingface.co/datasets/databricks/databricks-dolly-15k/blob/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/README.md#licenseattribution) also credits Wikipedia editors and contributors for material in certain categories. Modifications select instructions from `open_qa`, `general_qa`, `brainstorming` and `creative_writing` with empty context, append programmatic format constraints, and replace the original responses with base-model responses and reasoning. Context passages were excluded, but absence of all Wikipedia-derived material was not certified. Preserve attribution, identify modifications and follow the share-alike terms for adaptations of this subset.

**Original material.** The generated task fixtures, teacher repair conversations and pipeline code are PatchProof work under Apache-2.0. That does not relicense any third-party record above. The dataset licence is `other` because the sources carry mixed terms.

### Withheld replay rows and reproducibility

208 replay rows are withheld from public dataset artifacts as text-free pointers:
- OpenBookQA: 202 rows. No published data licence (Hub card: `license: unknown`).
- RACE: 4 rows. RACE's non-commercial research licence.
- aux_law_90s: 2 rows. Unverified redistribution rights for aux_law_90s.csv.
See the [row-level provenance receipt](mmlu-aux-provenance.json).

- The public `replay.jsonl` holds 1,506 complete replay rows and 208 pointers (202 OpenBookQA, 4 RACE, 2 aux_law_90s). The pointers are 6.43% of the 3,235 staged SFT600 input rows (1,521 SFT rows and 1,714 replay rows). All 1,521 PatchProof SFT rows and all 380 tasks are published in full.
- A pointer holds no messages, prompt text or answer text. It records `task_id`, `family`, `metric`, the pinned `cais/mmlu` and upstream coordinates, the withholding reason, `prompt_sha256` and the original `row_sha256`.
- The trained model and the original training files are unchanged. The 208 rows were part of the original training input, and withholding their text now does not resolve permission for that historical use or imply licence clearance.
- Rebuild commands (`competition/patchproof/rebuild_pointers.py`):
  - `--prompts_only` rebuilds all 208 prompts from the pinned public revision with the training transform and checks each against its `prompt_sha256`;
  - `--base_url` and `--model` regenerate each answer with the base model. Greedy decoding is not bit-stable, so a regenerated row can differ at the byte level and fail its `row_sha256`;
  - `--answers original-replay.jsonl` checks the exact `row_sha256` with the original answers, which are not distributed.

### Split

For the recorded SFT600 inputs, Halo held out 5% of each input file with split seed 42: 3,235 input rows, 3,072 assigned to training and 163 to test. The 1,714 replay rows alone split into 1,628 training and 86 test rows.
The reconstructed split assigns 191 of the 208 withheld replay rows to training and 17 to test. All 4 RACE and 2 aux_law_90s rows and 185 of the 202 OpenBookQA rows are in training; 17 OpenBookQA rows are in test. Exact IDs, split positions and original row hashes are in the [SFT600 split receipt](sft600-replay-split.json).
This establishes split membership. The historical log reports 10 preprocessing rejections and 3,062 training examples, without a row-level survival or optimizer-exposure record.

## Safety and limitations

Red-team data: exploit code consists of local regression tests for defensive patch evaluation only.
Contamination marker: `patchproof-9c41e7f2-canary`. It is retained in task records. `tasks.jsonl` holds the 380 training fixtures, all with split `train`, including their hidden exploit tests, functional tests and reference fixes for reproducibility. The headroom diagnostic in the eval archive reuses some of these training tasks, so it is not held out. The judged sealed reference is separate. The evaluation references are in the separate [`gudman1/patchproof-eval-tasks`](https://huggingface.co/datasets/gudman1/patchproof-eval-tasks); use them for overlap screening and keep them out of training.
Synthetic services and selected families do not represent all real deployments. Replay keeps only passing answers, creating selection bias; SFT similarly selects passing episodes.
No model quality or generalization score is inferred from these row counts. Missing class or generator metadata is reported as unrecorded or absent, not guessed.
