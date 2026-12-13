# DS-08 changes

> Historical development note. See [the reproduction path](README.md) and [measured evidence](EVIDENCE.md) for the release.

Round-2 review fixes. Worktree `wt-env`, branch `patchproof-env` (HEAD 8f7658f0). No git was run.
`generated-div/` was not touched; generation was re-run into `generated/` and the sealed dataset
refreshed.

## Changed files

### Grading / probe protocol
- `grader.py` — trusted-verdict protocol (`attack`/`blocked`/`exploited`/`case_error`), randomized
  benign warm-up preamble, AST-depth guard (RecursionError -> 0), tokenizer-faithful `_offset`,
  venv-aware bubblewrap jail (bind `sys.prefix`, run unresolved `sys.executable`), import-hang
  close-before-re-raise, dict ready-handshake, `AssertionError->blocked` for legacy advisory,
  `contract_violation`/`tampering` split, `allow_list_intact`, `_removed_protected_data`.
- `worker.py` — `type` removed from `FORBIDDEN_NAMES`; ready handshake reports the `cryptography`
  version so the jail's venv bind can be checked.

### Generator (per-family property/differential exploits)
- `generator.py` — `Template.warmup_calls`, `_verdict` sentinel helper, `attack(...)` wrappers,
  keyword-free SQL, randomized path traversal, catastrophic-regex length/timing properties,
  char-by-char/reversed template leak, AES-ECB detector, cube-root RSA recovery, hex-split weak-hash
  crack, CSPRNG allow-list PRNG check, PQ `_LEGACY_KEYS` (PEM/DER SPKI+PKCS8/PKCS1/raw/OpenSSL) +
  `keygen_static` CSPRNG requirement + wrong-key-length rejection, padding-oracle integrity +
  prefix exploits + per-block retry (fixes the one flaky sealed task).

### Environment / integration
- `environment.py` — `DEFAULT_TOOL_SUCCESS_REWARD = 0.0`, `verify_backend` fail-closed preflight,
  `submit_patch` returns the full submitted source, `rollout_metrics` emits only the task's own
  metric + `episode/is_pq`.
- `serving.py` — `compose_env` sets `HALO_SCRATCH` and pins `VLLM_IMAGE=halo:vllm-0.32.0-1.3.0`.
- `eval_patchproof.py` — adapter-aware output dirs/summary names and a `_run_signature` guard.
- `overlap_report.py` — `distinct_problems` structural-skeleton count.
- `advisory/pipeline.py` — contract guidance for `attack(...)` + `blocked()` and failed preconditions.
- `probes.py` — `first_call_gate_hack` / `first_call_miss_gate_hack` (finding #0).
- `configs/*.yaml` — removed `reasoning_floor`/`reasoning_price_cap`, `eval_strategy: "no"`,
  `tool_success_reward: 0.0`, SFT `tools_field: tools`, model unified on `unsloth/gpt-oss-20b-BF16`.

### Data
- `data/sealed.jsonl` — regenerated (152 rows, 1.94 MB), one flaky padding-oracle task now stable.

### Tests
- `competition/patchproof/tests/test_review02_attacks.py` — new; replays every finding's reward hack (44 tests).
- `competition/patchproof/tests/test_review01_attacks.py`, `competition/patchproof/tests/test_grader.py` — tampering -> contract_violation.
- `competition/patchproof/tests/test_serving.py`, `competition/patchproof/tests/test_eval_patchproof.py` — compose-env and adapter/output-dir tests.
- `competition/patchproof/tests/test_ds07_claims.py` — bubblewrap test now also grades `crypto_padding_oracle` and
  `pq_dsa_ecdsa` reference fixes.

### Docs
- `REVIEW-02-LEDGER.md` — one row per finding (status + replaying test).
- `STATUS.md` — updated.
- `CHANGES-DS08.md` — this file.
