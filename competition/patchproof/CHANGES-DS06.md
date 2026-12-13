# DS-06 changed files (PatchProof launcher/GPT-OSS blockers)

> Historical development note. See [the reproduction path](README.md) and [measured evidence](EVIDENCE.md) for the release.

Modified:

- `competition/patchproof/eval_patchproof.py` — `parse_args` now takes optional `argv` and resolves
  `Path` correctly; the eval default points at the committed sealed set (`data/sealed.jsonl`) instead of the
  gitignored `generated/` copy; `--extra` defaults to `[]` (so `parse_args`/`build_eval_command` never hit a
  `None` when the launcher does not pass `--extra`); the `eval_env.py` argv build is extracted into
  `build_eval_command` so it is testable end to end on CPU; `import competition.patchproof.environment` moved
  lazy into `main()` (it only registers the env, and keeping it lazy lets the module import without the Halo image).
- `competition/patchproof/prepare_sft.py` — every kept SFT row now carries a `tools` column with the environment's
  exact tool schemas (OpenAI function form), so `tools_field: tools` renders the same `<tools>` block as GRPO and eval.
- `competition/patchproof/configs/grpo-environmental-gptoss-20b-patchproof-lora-ep1.yaml` — added
  `context_fields: [task]`.
- `competition/patchproof/configs/grpo-environmental-gptoss-20b-patchproof-naive-lora-ep1.yaml` — added
  `context_fields: [task]`.
- `competition/patchproof/tests/test_prepare_sft.py` — asserts the `tools` column and the tool-schema list.
- `competition/patchproof/.gitignore` — added `generated-div/`.
- `competition/patchproof/STATUS.md` — updated (what changed, test results).

Added:

- `competition/patchproof/tool_schemas.py` — the environment's six tool schemas in OpenAI function form
  (`read_file`, `write_file`, `list_files`, `run_code`, `run_tests`, `submit_patch`), the single source of truth
  for the SFT `tools` column; imports nothing from Halo so it stays testable on CPU.
- `competition/patchproof/configs/grpo-environmental-gptoss-20b-patchproof-lora-h200.yaml` — one-H200-trainer GRPO
  variant the launcher accepts: rank-8 attention LoRA (q/k/v/o only, no `lora_modules_to_save`, no
  `merge_expert_lora_on_save`), `attn_implementation: eager`, `reset_sinks: false` (live sinks), single server,
  `context_fields: [task]`. Matches the working `hf_jobs_rl_spike.py` recipe.
- `competition/patchproof/configs/sft-warmstart-gptoss-20b-patchproof-lora-h200.yaml` — one-H200 SFT warm-start with
  the same standard attention-LoRA / eager / live-sinks shape, `tools_field: tools`, on `unsloth/gpt-oss-20b-BF16`.
- `competition/patchproof/tests/test_eval_patchproof.py` — `parse_args` and `build_eval_command` end to end: default
  dataset path, `--extra` remainder capture, flag/env_kwargs forwarding, `--max_turns` omission.
- `competition/patchproof/data/sealed.jsonl` — the committed sealed eval rows (152 rows, 1,147,166 bytes = ~1.1 MiB,
  under the 5 MB cap; copied from `generated/datasets/sealed.jsonl`).

- `competition/patchproof/tests/test_eval_patchproof.py` (post-DS06 fix) — `test_parse_args_defaults_to_committed_sealed_dataset`
  made path-separator independent: compares `Path` objects via `resolve()` instead of string equality, so it passes
  on Windows (where `str(Path(...))` produces backslashes).

Not touched: `competition/patchproof/advisory/`, `competition/patchproof/generated-div/`, the
`competition/submission.yaml`/`SUBMISSION.md` manifests, `halo/`, `scripts/`. No git operations were run; the owner
reviews and commits.
