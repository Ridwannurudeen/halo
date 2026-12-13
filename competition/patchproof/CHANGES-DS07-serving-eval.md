# DS-07 changed files (PatchProof serving / eval / generate / prepare_sft fixes)

> Historical development note. See [the reproduction path](README.md) and [measured evidence](EVIDENCE.md) for the release.

Findings addressed: #14, #16, #17, #18, #19, #21, #31. All edits are stdlib-only (no Halo
imports), so they stay CPU-testable.

Modified:

- `competition/patchproof/serving.py`
  - **#14** — `compose_env` now sets the GPT-OSS parser/chat-template variables when the
    model id contains `gpt-oss`: `VLLM_TOOL_PARSER_PLUGIN=/opt/gpt_oss_text_tool_parser.py`,
    `VLLM_TOOL_PARSER=gpt_oss_text`, `VLLM_REASONING_PARSER_PLUGIN=/opt/gpt_oss_reasoning_parser.py`,
    `VLLM_REASONING_PARSER=openai_gptoss`, and
    `VLLM_CHAT_TEMPLATE=/jinja-templates/gpt-oss/gpt-oss-harmony.jinja`.
  - **#16** — when an `--adapter` is served, `compose_env` appends `--max-lora-rank 64` to the
    vLLM args so the recipe's rank-64 adapter actually loads (vLLM's default cap is lower).
  - **#17** — `build_serve_plan` no longer returns `None` for `served_model` under `--base_url`;
    it returns `args.model`, or `patchproof` when `--adapter` is given, so the eval still knows
    which model to score against.

- `competition/patchproof/eval_patchproof.py`
  - **#18** — `build_eval_command` forwards `--group_by metric` so ExploitFix and PQ are reported
    separately by the eval harness. Added `compute_metrics` (ExploitFix@1 / PQ-Ready@1 as means of
    `episode/exploitfix` / `episode/pq_ready`, bucketed by the metric so they are never mixed) and
    `write_summary`, which writes `summary-seed<seed>-<mode>.json` beside the report (`mode` is
    `patchproof` when `--adapter` is given, else `base`). `main()` calls it after the eval.

- `competition/patchproof/generate.py`
  - **#19** — added `interleave_by_family`, a round-robin per-family ordering, and applied it to the
    sealed split's task and dataset rows (both `build_fresh_sealed_dataset` and `main`) so any
    `--num_examples` prefix is balanced across families instead of one family's variants.
  - **#31** — the dropped-task diagnostics in `validate_all` now report `hidden_on_vulnerable` /
    `hidden_on_fix` statuses (the fields the validator actually populates) plus functional, instead
    of the always-empty `exploits_on_vulnerable` / `exploits_on_fix` keys.

- `competition/patchproof/prepare_sft.py`
  - **#21** — `prepare` now drops any episode whose task split is not `train` and counts it as
    `sealed_leak` in the summary, so a trajectory that reached a sealed/advisory task can never
    become an SFT row (contamination guard). Train-only filtering is by split on the already-loaded
    full index, which is what lets the leak be distinguished from an unknown task.

- Tests updated/added (all `@pytest.mark.cpu`):
  - `competition/patchproof/tests/test_serving.py` — gpt-oss env vars set / omitted for non-gpt-oss, `--max-lora-rank 64`
    with adapter, and `build_serve_plan` served-model name under `--base_url` (model and adapter).
  - `competition/patchproof/tests/test_eval_patchproof.py` — `--group_by metric` forwarding, `compute_metrics` per-metric
    means, `write_summary` seed+mode filename and content.
  - `competition/patchproof/tests/test_prepare_sft.py` — a sealed-task episode is dropped and counted as `sealed_leak`.
  - `competition/patchproof/tests/test_fresh_seed.py` — `interleave_by_family` balances any prefix across families.

Not touched: `competition/patchproof/advisory/`, `competition/patchproof/generated-div/`,
`competition/patchproof/data/`, the `competition/submission.yaml`/`SUBMISSION.md` manifests, `halo/`,
`scripts/`. No git operations were run; the owner reviews and commits.

Test result (WSL CPU, Python 3.12 venv): `pytest competition/patchproof/tests/ -q` →
**72 passed, 1 skipped** (the skipped `test_environment.py` needs the Halo image and is unchanged).
