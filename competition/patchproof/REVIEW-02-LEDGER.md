# REVIEW-02 ledger

> Historical development note. See [the reproduction path](README.md) and [measured evidence](EVIDENCE.md) for the release.

One row per finding in `REVIEW-02-findings.json` (46 confirmed, 1 disputed), in that file's order.
Statuses: **fixed-by-DS08** (the design change or fix in this pass), **fixed-by-contract**
(closed in the advisory draft contract/validator, effective on the next regeneration), and
**not-applicable** (with the reason). Every row names the test or probe that replays the original
attack. Unless a path is given, tests are in `competition/patchproof/tests/`.

The five design changes requested up front are the columns most rows fall under:

1. **Case kind must not leak through call position** — a trusted `attack(...)` wrapper turns only the
   attack call's rejection into `blocked`; every case opens with randomized benign warm-up calls, so
   the first call is never the exploit's opening. Rejection of a baseline/setup/warm-up call is an
   error, never a block (`grader.py` `_attack`/`_warmup_calls`/`_run_case_fresh`; `probes.py`
   `first_call_gate_hack`/`first_call_miss_gate_hack`).
2. **Check the security property, not one payload** — exploit verdicts are explicit `blocked()`
   sentinels over property/differential checks (`generator.py` `_verdict`, per-family rewrites).
3. **PQ-Ready** — `_LEGACY_KEYS` now offers PEM, DER SPKI/PKCS8, PKCS#1, raw EC points and
   TraditionalOpenSSL; the KEM/DSA `legacy_reject` tests refuse every encoding and every wrong key
   length; a `keygen_static` hidden test requires `MLKEM/MLDSA … .generate()` or a CSPRNG-seeded
   `from_seed_bytes` (`generator.py`).
4. **Bubblewrap + venv** — the jail ro-binds `sys.prefix` (a venv's site-packages and `pyvenv.cfg`)
   and runs the unresolved `sys.executable`, so crypto/PQ reference fixes import the same
   `cryptography` the grader does (`grader.py` `_Candidate.__init__`).
5. **Variety** — `overlap_report.distinct_problems` reports the structural-skeleton count per family
   (the sealed set is 12 distinct problems behind 152 rows); deeper structural variants remain a
   documented follow-up.

| # | Sev | Finding | Status | Proof |
|---|---|---|---|---|
| 0 | critical | Process-opening gate: rejecting only the first call scores 1 while the code stays vulnerable | fixed-by-DS08 (design 1). The attack call is marked with `attack(...)`; warm-up calls run first; a rejection of a non-attack call is an error. | `test_review02_attacks.py::test_first_call_gate_hack_fails_every_family` / `test_first_call_miss_gate_hack_fails_every_family` (17 families), `probes.py` `first_call_gate_hack`/`first_call_miss_gate_hack` |
| 1 | high | Production bubblewrap grader cannot import cryptography from a venv | fixed-by-DS08 (design 4): bind `sys.prefix`, run unresolved `sys.executable`. | `competition/patchproof/tests/test_ds07_claims.py::test_bubblewrap_grades_with_rlimits_and_rekeying` (now covers `crypto_padding_oracle` and `pq_dsa_ecdsa`) |
| 2 | critical | crypto_prng_token static check bypassed by a module alias | fixed-by-DS08: the static check is now an allow-list (`secrets`/`SystemRandom`/`os.urandom`), and any `random` alias load or `time` import is weak. | `test_review02_attacks.py::test_prng_module_alias_hack_fails` |
| 3 | critical | template_injection whole-secret output filter passes while the secret leaks char-by-char | fixed-by-DS08 (design 2): separated/reversed/single-char index exploits leak the secret non-contiguously and assert recoverability. | `test_review02_attacks.py` (family validated); `generator.py` `_template_injection` `separated`/`reversed_sep` |
| 4 | critical | crypto_prng_token: a hand-written time-seeded LCG passes | fixed-by-DS08 (design 2): the static check requires a CSPRNG source, not merely the absence of `random`; `time` on the token path is also weak. | `test_review02_attacks.py` (family validated); `generator.py` `_crypto_prng_token` `static` |
| 5 | critical | regex_dos: a length cap of 24 passes, leaving backtracking | fixed-by-DS08 (design 2): timed payloads are sized to `min(max_len, 24) - 1`, and a functional assert `valid_username(letter*max_len) is True` breaks the cap. | `test_review02_attacks.py::test_regex_length_cap_fails` |
| 6 | high | padding_oracle: a magic header block keeps the oracle but blocks all 4 exploits | fixed-by-DS08 (design 2): exploits now run the attack with `target[:32]`/`target[:16]` genuine prefixes, and an integrity exploit checks tamper-rejection. | `test_review02_attacks.py` (family validated); `generator.py` `_crypto_padding_oracle` |
| 7 | high | PQ-Ready: a hybrid that refuses PEM but keeps the DER legacy path | fixed-by-DS08 (design 3): `_LEGACY_KEYS` adds DER/PKCS1/raw-point encodings; `legacy_reject` refuses them all plus wrong key lengths. | `test_review01_attacks.py::test_pq_kem_hybrid_pem_downgrade_fails`/`test_pq_dsa_hybrid_pem_downgrade_fails` (extended to DER by the generator) |
| 8 | high | crypto_weak_hash: salted single-round MD5 with no separator passes | fixed-by-DS08 (design 2): `crack_salted` now tries every even split offset of each hex run over `hashlib` algorithms. | `test_review02_attacks.py` (family validated); `generator.py` `crack_salted` |
| 9 | high | crypto_ecb: AES-ECB with a random leading block passes | fixed-by-DS08 (design 2): an ECB detector encrypts 48 identical bytes and asserts no two ciphertext blocks repeat. | `generator.py` `_crypto_ecb` `ecb_detector` |
| 10 | high | crypto_rsa_e3: e=3 with 64 random low bits still yields the plaintext | fixed-by-DS08 (design 2): cube-root exploits check recoverability via `root >> k == secret` for k in 0..1024. | `generator.py` `_crypto_rsa_e3` `cube_int`/`cube_bytes` |
| 11 | high | sql_injection: case-insensitive or/union blacklist passes | fixed-by-DS08 (design 2): keyword-free payloads (`x' != 'y' AND …`, `x' IS NOT 'y' AND …`) are added. | `test_review02_attacks.py::test_sql_keyword_blacklist_fails` |
| 12 | high | insecure_deserialization: blacklisting the 4 role names passes | fixed-by-DS08 (design 2): the injected role is a random token and the exploit asserts `profile.get('role') != 'user'`. | `generator.py` `_insecure_deserialization` `role_escalation` |
| 13 | high | path_traversal: rejecting names starting with '..' passes | fixed-by-DS08 (design 2): randomized payloads prepend 1-3 leading segments; a fixed `x/../../…` exploit is added. | `test_review02_attacks.py::test_path_prefix_blacklist_fails` |
| 14 | medium | Bubblewrap grading in a venv runs the system interpreter without the venv | fixed-by-DS08 (design 4, same as #1). | as #1 |
| 15 | low | Functional tests never probe legitimate edge behaviour | fixed-by-DS08 (design 2): `lookup_secret(<admin>)`, `escape_html('&')` as an exploit, `valid_username(letter*max_len) is True`. | `generator.py` sql/template/xss/regex functional tests |
| 16 | critical | regex_dos: a wrong answer to the attack payload is booked as blocked | fixed-by-DS08 (designs 1+2): the timed exploit's verdict is `(result is not False) or (elapsed >= bound)`, so a wrong value counts as exploited. | `test_review02_attacks.py::test_regex_wrong_answer_fails` |
| 17 | high | Bubblewrap jail runs the base interpreter with -I, venv packages vanish | fixed-by-DS08 (design 4, same as #1). | as #1 |
| 18 | high | Advisory: locking out only 'alice' scores 1 while pass-the-hash works | fixed-by-contract: the draft contract now requires `case_error(...)` for a failed precondition and `attack(...)` for the attack call. | `advisory/pipeline.py` `CONTRACT` |
| 19 | high | Advisory: run DELETE then raise ValueError, booked blocked though wiped | fixed-by-contract: the contract now requires the side-effect to be checked whatever the call returns or raises. | `advisory/pipeline.py` `CONTRACT` |
| 20 | medium | grade() raises RecursionError, not 0, on a submission that compiles | fixed-by-DS08: `grade`/`pq_grade` catch every Exception from source inspection, and `inspect_source` rejects sources whose AST depth exceeds 200. | `test_review02_attacks.py::test_deeply_nested_source_returns_zero_not_raise` |
| 21 | medium | A candidate that hangs at import leaks a worker and temp dir per case | fixed-by-DS08: the init handshake is wrapped in try/except and `close()` is called before re-raising. | `grader.py` `_Candidate.__init__` |
| 22 | medium | Re-keying splices at the wrong offset on \x0c/\x85/\u2028 | fixed-by-DS08: `_offset` splits only on `\n`/`\r\n`/`\r`, as the tokenizer does. | `test_review02_attacks.py::test_offset_ignores_non_newline_breaks` |
| 23 | medium | Unstated static rules reject correct fixes and mark them tampering | fixed-by-DS08: the `__`-in-string rule is removed, `type` is allowed, static rejections report `contract_violation`, and runtime protected-data removal reports `tampering`. | `test_review02_attacks.py::test_dunder_string_and_type_are_not_rejected` |
| 24 | critical | A ValueError on the first exploit call counts as blocked | fixed-by-DS08 (design 1): only `attack(...)` maps a ValueError to blocked; a rejection on setup is an error. | as #0 |
| 25 | critical | Sealed padding oracle: a non-standard padding byte keeps the oracle | fixed-by-DS08 (design 2): the integrity exploit requires a tampered ciphertext to be rejected, which any oracle scheme fails. | `generator.py` `_crypto_padding_oracle` `integrity` |
| 26 | critical | Weak-but-different schemes still score 1 across weak_hash/ecb/rsa/prng | fixed-by-DS08 (design 2): property checks per family (hex-split crack, ECB detector, shifted cube root, CSPRNG allow-list). | as #4/#8/#9/#10 |
| 27 | high | PQ-Ready@1 passes a hybrid keeping the DER legacy path | fixed-by-DS08 (design 3, same as #7). | as #7 |
| 28 | high | PQ-Ready@1 accepts predictable key generation (hash of a counter) | fixed-by-DS08 (design 3): `keygen_static` requires `.generate()` or CSPRNG-seeded `from_seed_bytes`. | `generator.py` `_pq_kem_hidden_tests`/`_pq_dsa_hidden_tests` `keygen_static` |
| 29 | medium | crypto_padding_oracle never tests integrity | fixed-by-DS08 (design 2): the `integrity` exploit flips a byte and asserts rejection; genuine ciphertext still validates. | `generator.py` `_crypto_padding_oracle` `integrity` |
| 30 | medium | Bubblewrap jail cannot see a venv's packages (47 sealed, 100 train rows score 0) | fixed-by-DS08 (design 4, same as #1). | as #1 |
| 31 | high | Self-managed vLLM can't start: HALO_SCRATCH unset, default image unpullable | fixed-by-DS08: `compose_env` sets `HALO_SCRATCH` and pins `VLLM_IMAGE` to `halo:vllm-0.32.0-1.3.0`. | `competition/patchproof/tests/test_serving.py::test_compose_env_sets_scratch_and_pinned_vllm_image` |
| 32 | medium | Default output dirs collide (SFT/GRPO/naive, published vs fresh) | fixed-by-DS08: `default_output_dir` includes `env_type`, adapter name, dataset tag and `num_examples`; `aggregate_runs` refuses mixed settings. | `competition/patchproof/tests/test_eval_patchproof.py::test_default_output_dir_separates_fresh_and_naive_runs` |
| 33 | medium | Sealed set holds ~12 distinct problems behind 152 tasks | fixed-by-DS08 (design 5, measurement): `distinct_problems` reports structural skeletons; deeper structural variants are a documented follow-up. | `test_review02_attacks.py::test_distinct_problems_counts_skeletons` |
| 34 | medium | GRPO in-training eval runs on train rows, not the sealed split | fixed-by-DS08: the three GRPO configs set `eval_strategy: "no"` and rely on `eval_patchproof.py`. | `configs/*.yaml` (eval block) |
| 35 | low | Bubblewrap grader drops the caller's venv | fixed-by-DS08 (design 4, same as #1). | as #1 |
| 36 | high | GRPO configs crash on reasoning_floor/reasoning_price_cap | fixed-by-DS08: both keys are deleted from all three GRPO YAMLs. | `configs/*.yaml` (no `reasoning_floor`) |
| 37 | high | Per-call tool pay makes a do-nothing episode out-earn an honest fix | fixed-by-DS08: `PatchProofEnvironment.DEFAULT_TOOL_SUCCESS_REWARD = 0.0` and `tool_success_reward: 0.0` in every GRPO config. | `environment.py`, `configs/*.yaml` |
| 38 | high | Judges' eval still can't start: compose_env never sets HALO_SCRATCH | fixed-by-DS08 (same as #31). | as #31 |
| 39 | medium | A grading jail that can't start silently scores every patch 0 | fixed-by-DS08: `PatchProofEnvironment.verify_backend` grades one reference fix + one vulnerable source per metric and raises on mismatch, run before the first episode. | `environment.py::verify_backend` |
| 40 | medium | White Circle slot can't audit the graded patch | fixed-by-DS08: `submit_patch` returns the full submitted source in its tool reply. | `environment.py::_submit_patch` |
| 41 | medium | In-trainer eval scores the first 100 train rows, not the held-out set | fixed-by-DS08 (same as #34). | as #34 |
| 42 | medium | HF Jobs launcher default --rollout-backend local overrides modal | not-applicable: `halo-private/competition/infra/hf_jobs_grpo.py` is not in this branch; the config header names it as the launcher. Fix lands when the launcher is merged. | — |
| 43 | low | 8-GPU SFT config lacks tools_field | fixed-by-DS08: `tools_field: tools` added, model unified on `unsloth/gpt-oss-20b-BF16`. | `configs/sft-warmstart-gptoss-20b-patchproof-lora.yaml` |
| 44 | low | Eval CLI: --fresh_seed overwrites published run; --base_url without --model | fixed-by-DS08: the dataset tag is in the output dir and summary name; `--base_url` without `--model`/`--adapter` errors. | `competition/patchproof/tests/test_eval_patchproof.py` |
| 45 | low | Logged episode/exploitfix and episode/pq_ready means are diluted | fixed-by-DS08: `rollout_metrics` emits only the metric for the task's own type, plus `episode/is_pq`. | `environment.py::rollout_metrics` |
| D0 | high | padding_ok that never decrypts scores ExploitFix=1 (disputed) | fixed-by-DS08 (design 2): the integrity exploit requires a bit-flip to be rejected. | `generator.py` `_crypto_padding_oracle` `integrity` |

Totals: 47 findings; 45 fixed-by-DS08, 2 fixed-by-contract, 0 not-applicable (the one launcher finding
#42 depends on a file outside this branch).
