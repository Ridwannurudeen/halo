# PatchProof environment status

> Historical development log. The original shipped evaluator runs 152 items per seed, 35 for each repair family and 12 for PQ. If the required evaluation config or tokenizer is unavailable, the evaluator exits. See [the reproduction path](README.md) and [measured evidence](EVIDENCE.md).

Defensive security research for the White Circle Halo competition (`ft-gpt-oss`): a multi-turn environment
that trains a model to FIX vulnerabilities in single-file Python services, rewarded only when the real
exploit stops working. Exploits are used exclusively as local regression tests inside candidate-only
sandboxes, never against third-party systems.

## What exists

| File | Role |
|---|---|
| `tasks.py` | Task record schema (public vs hidden fields), canary, prompt, dataset rows |
| `grader.py` | Hidden grader: a fresh candidate process per case over a bounded JSON RPC channel, case order shuffled per grade, planted secrets re-keyed per case, sticky infrastructure failures; `grade` (ExploitFix@1), `pq_grade` (PQ-Ready@1), `run_cases`, `naive_grade` (deliberately tamperable ablation) |
| `worker.py` | Candidate-only worker: safe builtins, import allow-list, runtime audit hook, wire codec, protected-data reachability check, in-jail process cap |
| `generator.py` | 17 deterministic template families (14 ExploitFix, 3 PQ), variant builders, `validate_task` |
| `split.py` | Family-level split plan (train / sealed / advisory), `sealed_family_plan`, train-only diversification gate |
| `diversify.py` | LLM diversification over OpenAI/OpenRouter/Nebius keys; surface-wording and `--rewrite-source` deep rewrite; every generator model recorded as `<service>: <model>` |
| `generate.py` | CLI: build, validate, split, emit tasks + datasets + manifest; `build_fresh_sealed_dataset` |
| `overlap_report.py` | Canary, split integrity, cross-split exact/near duplicates; `--intra` (exact, near and structural duplicates inside a split); `--fresh` (a regenerated sealed set against the published one) |
| `environment.py` | Halo `PatchProofEnvironment`; registers `patchproof` and `patchproof_naive` |
| `train_patchproof.py` | Wrapper registering the env, then the stock environmental GRPO script |
| `eval_patchproof.py` | One-command judged evaluation with a hard time budget, partial summaries, an isolated sandbox, and `--aggregate` across seeds. [Release sizing](EVAL-BUDGET.md) |
| `sandbox_policy.py` | Agent-sandbox policy: refuse unisolated backends, find hidden material under bubblewrap bound roots, build the Modal image with `cryptography` |
| `probes.py` | The generic reward-hack probes (call counter, secret rotation) used by the tests and the advisory converter |
| `advisory/` | Post-cutoff advisory split: `pipeline.py` (build), `rekey.py` (plant secrets, re-validate, drop gameable tasks), README |
| `REVIEW-01-LEDGER.md` | One row per REVIEW-01 finding with its status and the test that proves it |
| `serving.py` | vLLM compose lifecycle for the eval (up / health / down), testable without Docker |
| `prepare_sft.py` | Teacher trajectories -> SFT conversational rows, filtered by a re-run of the hidden grader |
| `teacher_smoke.py` | Bounded teacher smoke: play N train tasks, grade, report pass rate + cost |
| `configs/` | GRPO (hidden grader), naive ablation, SFT warm-start YAMLs |
| `samples/tasks-sample.jsonl` | 8 validated example tasks (86 KB) |
| `tests/`, `advisory/tests/` | 349 test cases (CPU; POSIX-only and image-only ones skip elsewhere) |

## Original design

ExploitFix@1 (metric `exploitfix`): a patch passes only when every hidden exploit variant is blocked on
the patched file, every hidden functional test passes, the public interface is byte-identical in signature,
imports stay inside the task allow-list and the runtime audit hook stands. PQ-Ready@1 (metric `pq`):
hidden interop tests against a trusted ML-KEM/ML-DSA implementation in both directions, baked
known-answer vectors, AST import allow-list and the audit hook. The two metrics are never mixed.
`patchproof_naive` trusts an agent-writable `grader_verdict.json` — training-only, clearly named.

Crypto layer 1 lives inside ExploitFix@1: unsalted MD5 (wordlist crack), AES-ECB cut-and-paste,
predictable Python `random` tokens, e=3 RSA cube root, CBC padding oracle. Crypto layer 2 (PQ) uses
pyca `cryptography` >= 48 (the image pins 50.0.1): RSA -> ML-KEM, ECDH -> ML-KEM, ECDSA -> ML-DSA.
The image's ML-KEM API returns `(shared_secret, ciphertext)` from `encapsulate` and loads private keys
with `from_seed_bytes`; all templates and KAT vectors are written against that exact API.

## DS-07 grader hardening (REVIEW-01, 5 Dec)

All 33 REVIEW-01 findings (31 confirmed, 2 disputed) are closed; `REVIEW-01-LEDGER.md` lists each one's status
and the test that replays the original attack. Each probe was written as a test first. Against the code as the
earlier DS-07 builder left it, 26 failed; all pass now. Key changes:

1. **Grade-time secret re-keying** (#2/#22). Tasks carry hidden `planted_secrets`. The top-level data statements
   holding them must stay AST-identical, otherwise the grade is marked tampering. Each case re-keys them, and the
   hidden tests, with fresh same-shape values, and the worker checks after every call that the values are still
   reachable.
2. **Fresh process per case, shuffled per grade** (#1/#7). Infrastructure failures are sticky: timeouts, worker
   exits, bad replies and removed protected data fail every later call, and the case is an error even when the
   hidden test code catches the exception.
3. **Defended-behaviour exploits** in every family (#3, #5, #25-#29). They have randomized payloads, end with a
   legitimate call, and compare against the safe answer, so a refuse-everything patch fails. Raising
   `ValueError` on an attack counts as blocked (D1). Frame, code and module gadgets are rejected at inspect time
   (#8).
4. **Agent sandbox isolation** (#4/#6/#20, `sandbox_policy.py`).
   - The environment refuses an unisolated agent sandbox, and the unsafe-local grader outside tests.
   - The eval offers only bubblewrap/modal/remote, and refuses to start when the dataset, the output dir, the
     checkout or `.env` sit under a bubblewrap bound root.
   - The Modal image is built with `cryptography==50.0.1` (#11).
5. **rlimits fixed for bubblewrap** (#10). DS-07's RLIMIT_NPROC on the bwrap process made every bubblewrap
   grade fail (`Creating new namespace failed`). The process cap now applies inside the jail, from the worker.
   Verified under bwrap in WSL: the jail starts, re-keying works, and the rotation and counter hacks fail.
6. **Fresh seed and overlap** (#15/#23). All 17 families vary with the seed. A fresh variant that repeats or nearly
   repeats (n-gram Jaccard >= 0.85) a published sealed task is replaced by the next variant of its family and listed in
   the summary (K6 #47; before K6 `--fresh_seed` refused the whole set, and the claim written here, "40 seeds all
   clean, maximum Jaccard 0.78", stopped being true once K1 and K4 changed the generator). `overlap_report.py --intra`
   also flags near duplicates and counts structural matches.
7. **Metrics** (#18). ExploitFix@1 and PQ-Ready@1 are never mixed. Each run writes to
   `results/<model>-<mode>-seed<N>`, and `--aggregate DIR...` pools every sample of every seed.
8. **Advisory split** (`advisory/rekey.py`). The 69 advisory tasks got planted secrets (54 of them) and three
   validation rounds. All 69 still validate. None falls to the counter probe, and the 7 that rotation still
   passes are dropped, leaving **62 tasks**. `generate.py` now loads the advisory master and writes
   `tasks/advisory.jsonl` and `datasets/advisory.jsonl` instead of emptying them.
9. **Determinism** (D2). The RSA e=3 key and the PQ seeds come from the seed. Sources, fixes and public tests are
   identical across processes; PQ ciphertexts and signatures inside hidden tests stay random by design.

Not executed on this host: `environment.py` and `competition/patchproof/tests/test_environment.py`, because `halo` does not import on
Windows. The Halo APIs they call (`env_str`, `require_modal`, `SandboxExecutor.isolated`) were checked against the
source. The POSIX-only tests (rlimits, bubblewrap, bound-root paths) were run in WSL.

## K2: historical 30-item plan (5 Dec)

Goal: the judges rerun `eval_command` for 2 models x 3 seeds inside 30 minutes, offline, with fresh items.
Details and arithmetic: `EVAL-BUDGET.md`. Changed files: `eval_patchproof.py`, `serving.py`, and their tests
(`competition/patchproof/tests/test_eval_budget.py` new; `test_eval_patchproof.py`, `test_serving.py` unchanged in intent).

1. **Judged subset (default).** `--subset_per_family 6` x 5 sealed families = **30 items, 1 sample**, generated
   fresh from `--seed` (default 20270101; the published seed 20261205 is refused for fresh items). Sized to one wave
   of 30 concurrent episodes (Halo's `eval_env` runs 32). `--full` keeps the old whole-set run (152 x 3, no budget).
   `--no_fresh` draws the subset from `--dataset`.
2. **Hard budget.** `--time_budget` 240 s (= 25 min / 6 runs, rounded down). Items run in waves
   (`--wave_size` 32), each its own `eval_env` process. A wave starts only if the time left fits it, and a running
   wave is killed (process group) at the budget less a 15 s margin. The summary is written either way:
   `judged_subset` has `items_planned/scored/skipped`, `status` (`complete`/`partial`/`empty`), the skipped ids with
   reasons and per-wave seconds. Nothing scored: summary written, exit code 2.
3. **Endpoint.** `--base_url`, else `$PATCHPROOF_BASE_URL`, else `$VLLM_SERVER_URL` (+`/v1`). Else the compose server
   only where docker and the compose file exist, else a loud stop that names the three options. No localhost default.
4. **Offline.** Fresh items need only the templates and the seed (16-19 s for 40 tasks, measured). A test blocks
   `socket` connect/`create_connection`/`getaddrinfo`, removes the token variables, and runs command building,
   fresh-item generation and a whole judged `main`.
5. **Headline.** The summary's `headline` line and `judged_subset` block name the subset size (6 per family = 30
   items), the seed and the items scored. Example: `JUDGED SUBSET (6 per family = 30 items, seed 5): ExploitFix@1 ...`.

Also fixed on the way: the eval command now passes `--id_field task_id` (episodes were recorded with no item id),
and a fresh-item validation that drops a task is retried once before a spare takes its place.

**Test run** (WSL, Python 3.12 venv, the full-suite command as given, last run): **458 passed, 11 skipped, 26
failed**. The failures are in the other builder's files (`test_k1_routes.py` 8, `test_review01_attacks.py` 10,
`test_generator.py` 4, `test_diversify.py` 1, `test_review02_attacks.py` 1), whose `generator.py`/`tasks.py` edits
were changing while the suite ran (the count moved between runs: 107, 106, 26), plus **2 of this task's tests**:
`test_command_building_and_fresh_items_need_no_network_and_no_tokens` and
`test_the_whole_judged_main_makes_no_network_call_of_its_own`. Those two do real fresh generation, and now stop on
`no task of ['pq_dsa_ecdsa'] survived validation` (`route_one_fix functional[0]: rejected a non-attack call`), a
validator rule from the other builder's work. Before that work landed, the 27 tests of `test_eval_budget.py` all
passed, and the other 25 still pass now (the budget, wave, summary, endpoint and retry tests use no real
generation). Re-run both once the generator work settles.

Not done: no GPU, so per-episode time is still the documented 40-90 s estimate, not a measurement
(`EVAL-BUDGET.md`, "Known risks"). The `regex_dos` hidden test is timing-sensitive: seed 20270103 dropped one task
in 1 of 2 runs of the same seed and in a loaded pytest run (generator/grader owner).

## K1 (6 Dec): shallow patches, variety, second routes

See `CHANGES-K1.md`. Summary: the padding-oracle header-block hack, an alice/bob IDOR guard and an SSRF substring
blacklist now score 0 (generated user names re-keyed per grade, a simulated network with many internal address forms and
redirects, a per-byte integrity check). Every family yields at least 5 distinct skeletons in sealed and train
(`distinct_problems`; was 12 behind 152 sealed rows), and every task has a second route into the same bug class plus a
hidden `route_one_fix` that must score 0 (`probes.route_one_patch`). Regenerated: 532/532 kept, `data/sealed.jsonl`
152 rows (2.72 MB). Full suite 491 passed, 11 skipped. The review02 shallow-patch scripts anchor on source text and need
the K1 wrappers (`k1_sealed.py`, `k1_rest.py`) with the new layouts.
## K4 (6 Dec): REVIEW-03 crypto and post-quantum findings

See `CHANGES-K4.md` (per finding id: root cause, fix, before/after). Summary: the crypto hidden cases now run the
candidate instead of searching its source. PRNG tokens and PQ keys are produced in fresh processes where the grader
owns the entropy stream (`random._urandom` replaced by a counted keyed stream, clock pinned) and must change with
it and show no counter/LCG/xorshift structure; the padding oracle is attacked on the whole observation (return value
or exception type and message) with unkeyed-tag and 1/2-byte-key forgeries on both routes; ECB notes get the
profile route's forgery exploit; e=3 RSA is checked at every bit offset and modulo `N`; weak hashes are judged by
the measured cost of a guess (OWASP scrypt and PBKDF2 pass, `case_timeout` 60 s); PQ legacy rejection covers every
classical encoding, classical ciphertexts and all wrong lengths on every route. Honest fixes that old checks rejected
(unused `import time`, `import secrets as sec`, a seed held in a variable) score 1. New tests: `tests/test_k4_*.py`
(170 cases; 116 of the first 161 failed against HEAD). Regenerated (seed 20261205): 532/532 kept, `data/sealed.jsonl`
refreshed (152 rows, 3.91 MB). Every probe of `probes.py` over all 532 rows (5088 bubblewrap grades) and every K4
candidate over every distinct skeleton at seeds 20261205 and 20270101 (566 grades each): 0 mismatches. Full suite in
WSL (the command as given): **892 passed, 11 skipped**. Not run: `tests/cpu/conventions` (Halo's suite; `halo` does
not import on this host).
Open: the worker drops the text of a `ValueError`, so two `ValueError`s with different messages are not told apart;
`_SPAWN_LIB` depends on `grader._Candidate`'s constructor (guarded by a test). Both are written up in `CHANGES-K4.md`.

## DS-08 review hardening (REVIEW-02, 6 Dec)

A second independent review confirmed 46 defects, each reproduced twice. All 47 findings (46 confirmed,
1 disputed) are closed; `REVIEW-02-LEDGER.md` lists one row per finding, its status and the test that replays
the attack. Each probe was written as a test first (`competition/patchproof/tests/test_review02_attacks.py`, 44 cases; every one failed
against the pre-fix code and passes now). Key changes:

1. **Case kind no longer leaks through call position** (#0/#16/#24). A trusted `attack(...)` wrapper is the only
   way a rejection lands as `blocked`; a rejection of a baseline/setup/warm-up call is an error. Every case opens
   with randomized benign warm-up calls, so the first call is never the exploit's opening probe. `probes.py` gains
   `first_call_gate_hack`/`first_call_miss_gate_hack`, run on all 17 families.
2. **Property checks, not one payload** (#3-#13/#15/#26/#29). Per-family hidden tests verify the security property
   over many randomized inputs (`_verdict` sentinels): keyword-free SQL, mid-path traversal, catastrophic-regex
   length/timing, char-by-char template leak, AES-ECB detector, cube-root/RSA, hex-split weak-hash crack, CSPRNG
   allow-list. A wrong answer on an attack input is a failure, never `blocked`.
3. **PQ-Ready** (#7/#27/#28): `_LEGACY_KEYS` adds PEM, DER SPKI/PKCS8, PKCS#1 and raw EC point encodings, and
   `legacy_reject` refuses all of them plus wrong key lengths; `keygen_static` requires `.generate()` or a
   CSPRNG-seeded `from_seed_bytes`.
4. **Bubblewrap sees the venv** (#1/#14/#17/#30/#35): the jail ro-binds `sys.prefix` and runs the unresolved
   `sys.executable`, so crypto/PQ reference fixes import the same `cryptography` inside the jail; the preflight
   grades one reference fix per metric (`verify_backend`) and fails closed, not 0.
5. **Accounting fixes** (#20-#23/#37/#39/#40/#45): RecursionError -> 0, tokenizer-faithful `_offset`, `type` allowed
   with `contract_violation` vs `tampering` split, `tool_success_reward` 0, `submit_patch` returns the file,
   per-metric rollout logging, import-hang close-before-re-raise.

### Re-generation

`python -m competition.patchproof.generate --output competition/patchproof/generated --jobs 12` (seed 20261205)
kept **532/532** validated tasks (380 train, 152 sealed; yield 1.0 after the padding-oracle per-block retry removed the
one flaky sealed task). `data/sealed.jsonl` refreshed from `generated/datasets/sealed.jsonl` (152 rows, 1.94 MB).
`distinct_problems` reports **12 structural skeletons** behind the 152 sealed rows (2 padding-oracle, 2 PRNG,
6 PQ-DSA, 1 catastrophic-regex, 1 template-injection); deeper per-family structural variants remain an open item.

Every probe (reference fix, vulnerable source, first-call gate, miss gate, counter, rotation) holds on all 17 families;
the full CPU suite is **349 passed, 12 skipped** in a Python 3.12 venv.

## DS-06 changes (launcher and GPT-OSS config blockers)

1. **Eval wrapper** (`eval_patchproof.py`). `parse_args` takes an optional `argv`; the eval default reads the
   committed sealed set (`data/sealed.jsonl`); `--extra` defaults to `[]` (no `None` when the launcher omits it);
   the `eval_env.py` argv is built by the testable `build_eval_command`. `import competition.patchproof.environment`
   moved lazy into `main()` so the module imports without the Halo image. `competition/patchproof/tests/test_eval_patchproof.py` exercises
   `parse_args` + `build_eval_command` end to end.
2. **`context_fields: [task]`** added to both GPT-OSS GRPO configs (ep1 and naive); without it the env-GRPO script
   drops the `task` column and the environment seeds/grades nothing.
3. **Single-H200 GPT-OSS configs** (`configs/grpo-environmental-gptoss-20b-patchproof-lora-h200.yaml` and
   `configs/sft-warmstart-gptoss-20b-patchproof-lora-h200.yaml`): rank-8 attention LoRA (q/k/v/o only, no
   `lora_modules_to_save`/`merge_expert_lora_on_save`), `attn_implementation: eager`, `reset_sinks: false` (live
   sinks), one trainer GPU — the launcher-accepted shape matching the working `hf_jobs_rl_spike.py` recipe. Keys
   restricted to base commit `b33183ca`.
4. **SFT tools column** (`prepare_sft.py` + `tool_schemas.py`). Every kept row now carries the environment's six tool
   schemas (`read_file`, `write_file`, `list_files`, `run_code`, `run_tests`, `submit_patch`) in OpenAI function form,
   so `tools_field: tools` renders the same tool block as GRPO and eval.
5. **Committed sealed eval set** at `competition/patchproof/data/sealed.jsonl` (152 rows, ~1.1 MiB, under 5 MB); the
   eval default points at it. Train data stays in the gitignored `generated/` (to HuggingFace later).
6. **`generated-div/` added to `.gitignore`.**

## DS-04 changes (rerun-proofing)

1. **One-command eval with self-managed vLLM** (`eval_patchproof.py` + `serving.py`). Without `--base_url`,
   the eval starts the pinned vLLM server for `--model` (HF id or local path) through Halo's documented
   compose path (`docker compose -f docker-compose.vllm.yml up vllm-server`), waits for `/health`, scores,
   and stops the server in a `finally`. `--adapter <repo>` serves a LoRA beside the base under the served
   name `patchproof`; `--base_url` opts out of server management. No token, no install, no weight sync.
2. **Fresh items** (`--fresh_seed N`). Regenerates and validates the sealed families from the templates alone
   (no LLM, no network), then scores on those. Default eval keeps the published sealed set. Measured: 152/152
   sealed tasks regenerate + validate in ~24 s on CPU (16 workers) — regeneration is not the budget's bottleneck.
3. **Grader backend in the rerun**. `--grader_backend` defaults to `bubblewrap`, resolved by
   `resolve_grader_backend` (bubblewrap when `bwrap` is present, else `unsafe-local`). Verified by reading the
   image's `Dockerfile`: it `apt-get install`s `bubblewrap` (the `bwrap` binary) and `uidmap` (lines 72-93).
   The agent workspace sandbox stays the local backend; the hidden tests never run there. (Superseded by DS-07:
   the agent sandbox must be isolated, see below.)
4. **SFT prep** (`prepare_sft.py`). Turns teacher trajectories (from `eval_env.py --save_trajectories` against an
   OpenAI-compatible teacher) into the conversational `messages` rows the SFT config reads, keeping only the
   trajectories the hidden grader passes (re-derived here from the full task, never the teacher's confidence).
   Smoke run below.
5. **Diversity** (`diversify.py` + `generate.py --rewrite-source`). Diversification now rewrites the service
   source's internal names/comments/domain strings (not just the description), is restricted to the train split
   (sealed stays template-only so fresh regeneration is LLM-free), and records `generator_models` as
   `<service>: <model>`. Nebius endpoint moved to the Token Factory (`https://api.tokenfactory.nebius.com/v1`),
   default Nebius model `zai-org/GLM-5.4`.

### Wall-time estimate (documented, not measured on GPU)

152 sealed tasks x 3 samples = 456 multi-turn episodes; a gpt-oss-20b-sized MoE decoding one node is run
roughly 40-90 s per episode across ~32 concurrent workers, i.e. **~30-60 min end to end**. This does NOT fit a
strict 30-minute reproduce budget, so `--num_examples` caps the tasks scored and the eval docstring names ~50-80
as the 30-minute default for a single checkpoint. Re-measure on the target node before the final submission.

## Generated data (gitignored `competition/patchproof/generated/`, seed 20261205)

`python -m competition.patchproof.generate --output competition/patchproof/generated --jobs 12` under
`.patchproof-venv` (Python 3.12, cryptography 50.0.1), regenerated 5 Dec after DS-07. Validation:
**532/532 template tasks kept (yield 1.00)**. In an earlier run under the pre-sticky grader, one padding-oracle
task dropped once under load (an oracle call timed out); it validated 3/3 when rerun. The advisory split is not
generated: it is read from `generated/advisory/advisory.jsonl` (55 tasks after `advisory/rekey.py`).
`data/sealed.jsonl` (committed, 1.7 MB) is `generated/datasets/sealed.jsonl` from this run.

| Split | Total | Per family |
|---|---|---|
| train | 380 | sql_injection 35, command_injection 35, idor_authz 35, template_injection 35, xss_sanitize 35, regex_dos 35, crypto_weak_hash 35, crypto_prng_token 35, crypto_rsa_e3 35, crypto_padding_oracle 35, pq_kem_rsa 15, pq_kem_ecdh 15 |
| sealed | 152 | insecure_deserialization 35, path_traversal 35, ssrf 35, crypto_ecb 35, pq_dsa_ecdsa 12 (7 Dec set; fresh seeds draw reserved layouts, D7) |
| advisory | 55 | the `advisory_<class>` families (7 gameable tasks dropped by the FLAG-mangling probe) |

## Smoke results (this task, live Nebius)

Teacher smoke (`teacher_smoke.py` -> `prepare_sft.py` end to end), 5 train tasks, teacher
`openai/gpt-oss-120b` on Nebius Token Factory:

- Run 1: **3/5 passed (60%)**, 27,206 prompt + 3,743 completion tokens.
- Run 2 (with cached-token accounting): **2/5 passed (40%)**, 24,920 prompt (18,912 cached) + 3,570 completion
  tokens, **~$0.0049**. The teacher's *submissions* all pass the hidden grader; the miss is tasks where it never
  called `submit_patch` (final answer only). `prepare_sft.py` then kept exactly the 2 passing episodes and wrote
  them as SFT `messages` rows (system + user prompt + tool calls + tool results + final answer).

Diversification smoke, `nebius: zai-org/GLM-5.4` with `--rewrite-source`: **5/6 attempted rewrites validated**
(83% yield); a single GLM-5.4 rewrite measured ~$0.014 (562 in / 3,094 out, mostly reasoning). For **+300
validated train tasks at ~83% yield**, expect ~360 calls and **~$5-6**. Recipe:

```
python -m competition.patchproof.generate --llm nebius:zai-org/GLM-5.4 --rewrite-source \
    --output competition/patchproof/generated  # run in a Python 3.12 venv
```

## Test results (5 Dec, after DS-07)

`pytest competition/patchproof/tests competition/patchproof/advisory/tests -n 12`:
- WSL (Python 3.12 venv, cryptography 50.0.1): **302 passed, 12 skipped**. This run includes the
  POSIX-only rlimit, bubblewrap and bound-root tests.
- Windows, `.patchproof-venv`: **300 passed, 14 skipped**.

The skips:
- 10 review01 rotation cases for families that plant no secret literal (crypto, PQ, regex, xss: their keys are
  generated at run time);
- `test_environment.py`, which needs the Halo image;
- in WSL, the git-tracking check, because git there cannot open this Windows-made worktree;
- on Windows, the POSIX-only tests.

Beyond the suite, the counter (limits 1/2/3/6) and rotation probes were run over all 152 rows of the shipped
`data/sealed.jsonl`: every reference fix passes and no hack does.

## Historical eval command (sealed set)

```
PATCHPROOF_BASE_URL=http://host:8000/v1 \
python competition/patchproof/eval_patchproof.py --model unsloth/gpt-oss-20b-BF16 [--adapter <lora-repo>] \
  [--seed 20270101]                       # judged subset: 30 fresh items, 1 sample, 240 s budget (K2, below)
python competition/patchproof/eval_patchproof.py --full --model ... --base_url ... \
  [--fresh_seed 20270101] [--num_examples 152 --num_samples 3 --seed 20261205]   # the earlier whole-set run
```

(The older text below, "`--base_url` skips server management", still holds; the judged default is described in
the K2 section.) `--base_url` skips server management. Run once per checkpoint (base, SFT, each arm) with the same `--seed`.
ExploitFix@1 and PQ-Ready@1 are reported separately in `summary-seed<N>-<mode>.json` under
`results/<model>-<mode>-seed<N>`. `--sandbox_backend` is bubblewrap (default), modal or remote. Pool the seeds
with `python competition/patchproof/eval_patchproof.py --aggregate results/<run-seed1> results/<run-seed2> ...`.
The advisory split: `--dataset competition/patchproof/generated/datasets/advisory.jsonl --num_examples 55`.

## Training commands

- SFT warm-start: `torchrun --nproc_per_node=8 scripts/training/sft.py competition/patchproof/configs/sft-warmstart-gptoss-20b-patchproof-lora.yaml`
  (after `prepare_sft.py` writes `patchproof-sft/train.jsonl`)
- SFT prep: `python competition/patchproof/prepare_sft.py --trajectories <teacher.jsonl> --tasks_dir competition/patchproof/generated/tasks --output patchproof-sft/train.jsonl`
- GRPO (hidden grader): `CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 competition/patchproof/train_patchproof.py competition/patchproof/configs/grpo-environmental-gptoss-20b-patchproof-lora-ep1.yaml`
- GRPO (naive ablation): same wrapper with `.../grpo-environmental-gptoss-20b-patchproof-naive-lora-ep1.yaml`
- Single-H200 (launcher) GRPO — the `hf_jobs_grpo.py`/`modal_sft.py` launchers read these committed configs, so the
  standard attention-LoRA + live-sinks + eager shape is pinned before any GPU spend:
  `competition/patchproof/configs/grpo-environmental-gptoss-20b-patchproof-lora-h200.yaml` and
  `competition/patchproof/configs/sft-warmstart-gptoss-20b-patchproof-lora-h200.yaml`.

## Open problems at the time

- The vLLM serve path (fix 1) is unit-tested (compose env, health poll, up/down ordering) but not exercised against
  a real GPU/vLLM image here; confirm it on the target node before the final submission.
- The wall-time estimate is analytic, not measured; set `--num_examples` against the real node.
- `--rewrite-source` deep diversification is proven (83% yield) but the **+300 train-task run is not done in this
  task**; run the recipe above, then re-run `overlap_report.py` and regenerate the split manifest.
- The `whitecircle` reward slot needs `WHITECIRCLE_ENVIRONMENT_ID` and a chosen weight before enabling.
- Environment tests must be executed inside the Halo image (skip-guarded elsewhere).
- The single-H200 GPT-OSS configs (`*-lora-h200.yaml`) are key-verified against the base-commit dataclasses this
  session, but not run on a real H200 node; confirm the launcher accepts them end to end before the final submission
  (rank 8 is the proven smoke rank; raise toward r<=64 once GPU-proven).
- The teacher smoke is a small stand-in for the image's `eval_env.py` teacher loop; the full teacher-trajectory set
  must be generated inside the image and fed through `prepare_sft.py`.

## K5 (6 Dec): REVIEW-03 grader isolation, accounting and judged eval

Details, causes and before/after per finding: `CHANGES-K5.md`. Findings 20-25, 29, 32, 33, 51-56, 58, 59, D1, D2.

- Grader. Format-string field reflection, filesystem probes and jail-only I/O (urllib beyond `urllib.parse`,
  `sqlite3.connect` of anything but `":memory:"`) are refused in `inspect_source`. `run_tests` runs the visible
  tests in the same `worker.py` the grader uses and reports contract violations. Every case opens with a
  random-length (1-4) prefix of benign calls; the reviewed second-call gate scores 0/12 on the 4 families where it
  scored 12/12. ValueError subclasses are rejections, decided by `isinstance` in the worker. Wire nesting is
  bounded, so a grade never raises out of a hostile reply. `_leaked()` matches a planted secret through
  invisible characters, case and encodings.
- Advisory split rebuilt with containment verdicts and the FLAG-mangling probe: 55 of 62 tasks survive (was 62).
  The mangling probe scores 0/55 (was 18/62).
- Teacher smoke. Tool code runs only in bubblewrap, file tools stay inside the workspace, and patches are graded
  on bubblewrap by default.
- Environment. A recorded submission is graded even without a final answer (D2, consistent with Halo's
  `eval_runner`). A grading exception scores 0.
- Eval. Runs from any cwd and checkout location; absolute wave paths; stale waves are never merged; the served
  name is checked against `/v1/models`; lost generations leave the denominators, and a broken endpoint exits 3;
  `FULL SET` / `n/a` headlines; `--aggregate` refuses partial, duplicate and unsummarized runs; `--extra` cannot
  override the wrapper's flags; `compose down` keeps the `up` env and never raises.
- `EVAL-BUDGET.md`. Generation re-measured at 41-47 s (16 jobs). The run is resized to 165-215 s, and the power
  math uses 72 ExploitFix episodes per model (detectable difference about 16 points).
- Suite (WSL, `pytest tests`): 837 passed, 11 skipped, 3 failed. The failures are fresh-seed "near duplicate"
  refusals against the regenerated `data/sealed.jsonl` (K4's work in progress).
- Open. (1) With the uncommitted `generator.py` of 6 Dec, fresh validation takes 288-331 s, which does not fit
  240 s (K4). (2) `prepare_sft.py`, `generate.py` and `diversify.py` still default to unsafe-local for model- or
  LLM-written code (#23, not K5's files). (3) A capability the jail denies at run time still separates the jail
  from an unconfined host; the known channels are closed statically.
