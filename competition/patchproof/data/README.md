# PatchProof datasets

The dataset manifest pins ten task JSONL files across three Hugging Face archives.
The pinned eval and train archives are public and require no token. The nine public
task files match the SHA-256 hashes in the [task manifest](datasets.json).
Fresh-75 stays private as held-out data. The judged v2 rerun uses the sealed
reference from the public eval archive for overlap screening.

- [Eval tasks](https://huggingface.co/datasets/gudman1/patchproof-eval-tasks/tree/b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce), revision `b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce`.
- [Train tasks](https://huggingface.co/datasets/gudman1/patchproof-train-tasks/tree/1fffa8a950bcbed656ae3ad78135535a22edce18), revision `1fffa8a950bcbed656ae3ad78135535a22edce18`.
- Fresh-75 tasks (private held-out data, not needed for judged v2): `gudman1/patchproof-fresh-tasks`, revision `354d522dff58c3d4c0be2c7779f4441aac3cfee5`.

The [manifest](datasets.json) records each immutable revision, SHA-256, byte size,
row count and role. Files retain their exact checkout paths inside the HF repos.
Hashes describe the uploaded bytes. Nine files preserve the Windows working
copies' CRLF endings. `advisory-fresh.jsonl` preserves the LF bytes covered by
its pre-declared SHA-256.
Dataset cards document schema, Apache-2.0 generated-task licensing, advisory
provenance and the contamination canary `patchproof-9c41e7f2-canary`.
Do not train on the eval or Fresh-75 repos. Headroom is diagnostic and overlaps training;
advisory tasks were used for development, as disclosed in the submission.

| File | Rows | Bytes | Role |
|---|---:|---:|---|
| [`sealed.jsonl`](https://huggingface.co/datasets/gudman1/patchproof-eval-tasks/blob/b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce/competition/patchproof/data/sealed.jsonl) | 152 | 3588389 | pinned sealed evaluation reference for screening fresh items |
| [`advisory.jsonl`](https://huggingface.co/datasets/gudman1/patchproof-eval-tasks/blob/b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce/competition/patchproof/data/advisory.jsonl) | 55 | 564635 | advisory-derived evaluation and checkpoint-development tasks |
| [`confirm-sqli.jsonl`](https://huggingface.co/datasets/gudman1/patchproof-eval-tasks/blob/b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce/competition/patchproof/data/confirm-sqli.jsonl) | 48 | 509411 | SQL capability-loss confirmation evaluation |
| [`diag-sqli.jsonl`](https://huggingface.co/datasets/gudman1/patchproof-eval-tasks/blob/b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce/competition/patchproof/data/diag-sqli.jsonl) | 48 | 506836 | SQL diagnostic evaluation |
| [`headroom.jsonl`](https://huggingface.co/datasets/gudman1/patchproof-eval-tasks/blob/b0c40ca9c8a2fcc2f734abfabb8f7aacea658fce/competition/patchproof/data/headroom.jsonl) | 136 | 3323477 | diagnostic headroom evaluation; includes tasks also used for training |
| [`train-grpo.jsonl`](https://huggingface.co/datasets/gudman1/patchproof-train-tasks/blob/1fffa8a950bcbed656ae3ad78135535a22edce18/competition/patchproof/data/train-grpo.jsonl) | 264 | 5418996 | GRPO training tasks |
| [`train-grpo-mixed.jsonl`](https://huggingface.co/datasets/gudman1/patchproof-train-tasks/blob/1fffa8a950bcbed656ae3ad78135535a22edce18/competition/patchproof/data/train-grpo-mixed.jsonl) | 192 | 4260452 | mixed GRPO training tasks |
| [`train-pq.jsonl`](https://huggingface.co/datasets/gudman1/patchproof-train-tasks/blob/1fffa8a950bcbed656ae3ad78135535a22edce18/competition/patchproof/data/train-pq.jsonl) | 30 | 1622583 | post-quantum training tasks |
| [`harvest-protected.jsonl`](https://huggingface.co/datasets/gudman1/patchproof-train-tasks/blob/1fffa8a950bcbed656ae3ad78135535a22edce18/competition/patchproof/data/harvest-protected.jsonl) | 130 | 1447493 | teacher trajectory harvest tasks for training |
| [`advisory-fresh.jsonl`](https://huggingface.co/datasets/gudman1/patchproof-fresh-tasks/blob/354d522dff58c3d4c0be2c7779f4441aac3cfee5/competition/patchproof/data/advisory-fresh.jsonl) | 75 | 360042 | fixed Fresh-75 advisory-derived comparison tasks (four draws per task per model) |

## SFT v2 release checksums

[PatchProof SFT v2](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/tree/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf) is public and requires no token. These SHA-256 hashes cover the exact bytes at revision 53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf, including the dataset card at that revision. This is the only revision of the repository: its history was squashed on 13 Dec 2026, and the earlier release (1,708 complete replay rows and six pointers) no longer resolves. The release has 1,521 SFT rows, 1,714 replay rows (1,506 complete and 208 text-free pointers) and 380 task records, and its `sft600-replay-split.json` lists all 208 pointers.

| File | SHA-256 |
|---|---|
| [README.md](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/README.md) | be8ff6650a941d6ad2b28d5cf3bd368c9340aa0a01e302bb98881404c1681da2 |
| [sft.jsonl](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/sft.jsonl) | a2112b012ab1b2e90aea08bcd8bdb3b139c23d2ba127848d58b8831e3f114c84 |
| [replay.jsonl](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/replay.jsonl) | 055bce538bb25b9a3d5344c96df3ead5fa138d7163fc4fd8d9b72c1ca5d0959d |
| [tasks.jsonl](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/tasks.jsonl) | a1a6b0b6e565006a9b8317a7150dcbcaadb624565654a9d772a81c6a8a200e66 |
| [mmlu-aux-provenance.json](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/mmlu-aux-provenance.json) | ea8b386636301fc279d5377fc1da9f34207f6f1a40524859b05f34c687e51d2b |
| [sft600-replay-split.json](https://huggingface.co/datasets/gudman1/patchproof-sft-v2/blob/53b220e3ef5edfe82b47d0e3aaaf2e38d59fd5bf/sft600-replay-split.json) | bed79c2d5fcf238a97466412d5bf596b06f67ea81f821461ffbd0b6a84b52c69 |

## Loading

The evaluator, overlap checks, mechanical baseline, fix-data builder and GRPO
training wrapper resolve these canonical paths through `datasets.py`. An existing
local canonical file or a downloaded cache file must match its recorded SHA-256;
a mismatch stops the operation. Arbitrary local paths remain valid inputs.

```bash
python -m competition.patchproof.datasets competition/patchproof/data/sealed.jsonl
python competition/patchproof/eval_patchproof.py --model "$MODEL" --role "$ROLE" --seed "$SEED" --dataset competition/patchproof/data/sealed.jsonl --concurrency 32
python competition/patchproof/eval_patchproof.py --model "$MODEL" --role "$ROLE" --full --dataset /path/to/local/tasks.jsonl
```

The resolver uses `hf_hub_download` at the full pinned revision and returns a
verified path in the Hugging Face cache. Private access requires a read token,
and public access works anonymously. Keep cached files intact.
To resolve an already cached file offline, use the resolver's
`--local-files-only` option. Keep the HF cache outside sandbox-readable roots;
the evaluator checks the resolved path before starting any policy work.

Judged generation still creates fresh instances from the seed; the pinned sealed
reference remains required for overlap screening. Missing reference data is an
error, never permission to bypass that check. The model endpoint and tokenizer
have their own requirements described by the evaluator.

Run offline unit tests with `python -m pytest competition/patchproof/tests`.
Tests that assert properties of the full task corpus use local or cached
verified data and explicitly skip when it is unavailable; they do not fetch over
the network. Loader/orchestration tests use mocks or tiny local fixtures.

## Git history

The public squash starts at upstream Halo commit `b33183ca` and excludes the
task files from its history. References to committed task files in `CHANGES-*`,
status and review logs describe private development history. Use the pinned
manifest for the current archive paths.
