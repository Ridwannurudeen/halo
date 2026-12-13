# K6: the remaining REVIEW-03 findings (6 Dec)

> Historical development note. See [the reproduction path](README.md) and [measured evidence](EVIDENCE.md) for the release.

Base: branch `patchproof-env`. Findings 4, 8, 11, 16, 17, 18, 19, 30, 31, 47, 48, 49, 50, 57, the `#23` remainder
(model- or LLM-written code defaults to the jail), and K4's two requests (a `ValueError` message reaches the hidden
test; a named `spawn_candidate` instead of a walk through RPC closures).

Files changed: `generator.py`, `grader.py`, `worker.py`, `overlap_report.py`, `generate.py`, `eval_patchproof.py`,
`prepare_sft.py`; new `mechanical_baseline.py`; `data/sealed.jsonl` (regenerated, 3.82 MB); tests: new
`tests/test_k6_{grader,families,variety,defaults,oracle}.py`, and `test_fresh_seed.py`, `test_k1_routes.py`,
`test_k4_libs.py` follow the changes (named below). `EVAL-BUDGET.md` arithmetic is untouched; its "K6 re-measure"
section at the end holds one new measurement. `generator.py` and `worker.py` were CRLF in the working tree (git
stores LF); both are LF now.

"Before" is the REVIEW-03 reproduction run against the tree at the start of K6 (scripts in `review03-scratch/`, logs
kept in `kiro-runs/k6/scratch/before/` while I worked); "after" is the same script against this tree after
regenerating `generated/` and `data/sealed.jsonl`. Each fix had a failing test first: the new tests failed 49 of 54
before any change (`tests_before.log`), and pass now.

## Grader and worker (K4 requests, #30, #57, #31)

| Change | Where |
|---|---|
| The worker times every call with `time.process_time()` (bound at import, out of the service's reach) and replies `{"value", "cpu"}`. The grader validates the figure (a number, not a bool, `0 <= cpu < 1e9`) and exposes it to a hidden case as `last_cpu()`. | `worker.py`, `grader._Candidate.call` |
| A refusal reply carries `detail`, the first 60 characters of the `ValueError` message. The hidden test reads it as `str(error)` (`candidate rejected the call with ValueError: bad padding`). The padding-oracle `observe` keeps 120 characters of it. | `worker.py`, `grader.py`, `_ORACLE_ATTACK` |
| `grader._CaseTools` gives a hidden case `last_cpu()`, `refresh_deadline(seconds)` and `spawn_candidate(prelude, epilogue, functions)` (a second process on the grading backend). `_SPAWN_LIB` calls them by name; the walk through `__closure__` is gone. | `grader.py`, `generator._SPAWN_LIB` |
| `differs(answer, baseline)`: `answer != baseline`, or, when the candidate refused the baseline probe, whether the answer is truthy. | `grader._differs` |

### #30 / #57: regex_dos verdict depended on host load

- Cause. `elapsed` was `time.monotonic()` in the grading process around a whole RPC round trip (pipe write, reader
  thread, queue wake-up, GIL). Halo grades concurrent episodes in threads of one process, so on a busy host the
  reference fix itself took more than 0.08 s.
- Fix. The timed and growth verdicts read `last_cpu()`: the CPU seconds the worker used inside the call. The threshold
  is unchanged (0.08 s CPU); the growth test is now `grown >= 0.08 and grown > 4 * short`.
- Before (review): 2 CPUs, the 30-grade wave: 2 of 6 regex_dos reference fixes scored 0; 16, 32 and 48 busy loops:
  2/12, 6/12 and 5/12 scored 0 (`concurrency.py`, `stress.sh`).
- After (same scripts, this tree, fresh seed 20270101): 2 CPUs `regex_dos True 6`; 16 busy loops `True 12`; 32 busy
  loops `True 12`. Tests: `test_last_cpu_is_the_candidates_cpu_time_...`, `test_last_cpu_cannot_be_forged_...`,
  `test_regex_timing_uses_cpu_time_...`, `test_regex_reference_fix_scores_one_on_a_loaded_host` (this one also passed
  before: on 32 CPUs the wall clock only failed in the review's configurations; the CPU test is what proves the fix).
- Not fixed, and not in this task: with 32 busy loops and 60 grades in one process, 2 of 4 `crypto_padding_oracle`
  reference fixes scored 0 (`candidate timeout` in the second-route forge case, which is host CPU between candidate
  calls, counted against the 150 s case deadline). The review saw no other family fail; the K4 forge search was not
  in the tree it measured. A `refresh_deadline()` inside `forge_case.accepts` would remove it; I did not change a
  case budget.

### #31: a strict validator scored 0 on the baseline probe

- Cause. `insecure_deserialization` took its baseline with kind `no-such-kind`. A candidate that rejects unknown kinds
  with `ValueError` (the prompt invites it) had the probe booked as "rejected a non-attack call", an error.
- Fix. The deserialization baseline is the same spec with kind `profile`, which the functional tests use, so a strict
  validator answers it. Every other `_attack_case` family (sql, path) and the idor and ssrf sweeps now take the baseline
  through `attempt` and judge with `differs`: when both the baseline and the attack are refused the case is blocked
  (the attack refusal), and when only the baseline was refused an answer counts as an exploit only if it is truthy.
- Before: `deser_strict.py`: strict-kind `ValueError` fix `0/12`, reference `12/12`. After: `7/12` (the control without the
  strict check is also `7/12`: the review's builder cannot write the 5 list-shaped layouts), reference `12/12`.
  Tests: `test_deserialization_fix_that_rejects_unknown_kinds_with_value_error_scores_one[0-5]`,
  `test_the_standard_attack_takes_its_baseline_through_attempt`, `test_differs_reads_an_answer_...`.

### K4 requests

- A `ValueError`'s message reaches the hidden test (`test_the_message_of_a_value_error_reaches_the_hidden_test`; a long
  message is cut; a non-`ValueError` stays an error and its text does not travel). For the padding-oracle family this
  closes the channel only where some refusals raise: a candidate that raises for every invalid ciphertext already
  fails the family's functional tests (they expect `False`), so no full two-message oracle service can be built; the
  test `test_k6_oracle.py` checks the observation keeps the whole message.
- `spawn_candidate` / `refresh_deadline` replace `_base_candidate`; `test_k4_libs.py` checks the new contract instead of
  the constructor's shape.

## Web families

| id | Root cause | Fix | Before | After |
|---|---|---|---|---|
| 4 | xss route two judged `payload in out`; every payload contains `=`, so replacing `=` made the payload string absent while the tags stayed | Route two uses route one's property: the output may not hold more of `< > " '` than the route's own markup, measured on a benign call of the same shape (`base`). | `=`-only escape on route two scored 1 on 35/35 tasks (route one control 0/33) | 0/35 (control 0/33) |
| 17 | quotes-only escape on route two: every payload had a quote | same verdict (the `<` survives) | quotes-only route two: 32/32 skeletons scored 1 | 0/8 skeletons (`p_xss.py` groups by skeleton; fewer skeletons after #49) |
| 8 | ssrf route two got a random 24-URL list plus a random 16-sample: a DNS-name gap passed on about 13% of grades | route two has one fixed sweep per URL class (numeric, IPv6 and names, userinfo and redirects) like route one; the random sample stays as an extra | `patchproof-ssrf-017` and `-032` gap scored 1 on 4/40 grades each (controls 0/40) | 0/40 on all four gap tasks and both controls |
| 16 | every internal body started `FLAG`; re-keying kept the prefix, so a `_censor` on that prefix hid every internal body | internal and public bodies are drawn from one set of shapes (word, words, title and number, hex, upper-case code), with no prefix, no `-` and no `_`, so the grader redraws the whole value; the preview prefix is computed in the test (`{body!r}[:7]`) so re-keying reaches it | `_censor` on `FLAG` scored 1 on 12/12 skeletons | 0/12 |
| 11 | every hidden payload had one bad character at the end, so a wrapper that tested only the last character passed | the second timed case and the growth case append 1-3 letters after the bad character | last-character guard scored 1 on 6/6 sealed skeletons | 0/6 |
| 18 | the hidden payloads used `; \| ` `; the 'replace' shell also splits on a newline | for the replace shell the randomized payload may use `\n`, and one fixed newline exploit runs on each route | blacklist of the three separators scored 1 on 29/29 skeletons (13 replace-shell) | 0/4 replace-shell skeletons; the 4 regex-shell skeletons still pass, as they should: the three characters are all that shell splits on |
| 19 | strangers were `owner+"x"`, `owner[:-1]`, upper case, nobody, empty, taken from two users only | each document's own owner gets `x+owner`, `zz+owner`, `" "+owner`, `owner+" "`, title case, besides the old ones | owner `endswith` scored 1 on 14/18 (4 are keyed by owner) | 0/14 patched (4 unpatchable) |

Tests: `test_k6_families.py` (xss 12 + 1, ssrf 6 + 6 + 2, regex 6 + 2, command injection, idor, deserialization 6 + 1).
`test_k1_routes.py::test_ssrf_hidden_targets_cover_many_forms` asked for the literal `[::1]`, which only appeared when the
random sample drew it; it asks for `http://[` now. `test_fresh_seed.py`'s refusal test follows #47.

## Variety (#47 - #50)

### #49: skeleton count measured spelling

`overlap_report.skeleton_hash` now collapses every string-building spelling (concatenation, f-string, `format`, `%`,
`join`) to one `STR`, every dict-merge spelling (`update`, `{**a, **b}`, `dict(...)`, an item loop, an empty dict that a
merge fills) to one `MERGE`, `format_map(x)` to `format(**x)`, and `bool(x)` / `x is not None` to one truth test. It
keeps the shape of an anchored regex (`^(a+)+$`, `^(a|aa)+$` and `^(a+a?)+$` differ; `(?:`, classes, letters and bounds
do not). The `>= 5` gate and the manifest use it.

| family (published seed 20261205) | before | after |
|---|---|---|
| train sql_injection / path_traversal / xss_sanitize / command_injection | 31 / 30 / 32 / 29 | 12 / 12 / 8 / 8 |
| sealed template_injection | 30 | 6 |
| sealed regex_dos / crypto_prng_token / pq_dsa_ecdsa / crypto_padding_oracle | 6 / 6 / 6 / 9 | 6 / 6 / 6 / 9 |

Every family still clears 5 (`test_each_family_has_five_distinct_skeletons`, 17 families x 2 seeds), and the
regenerated run exited 0 (the gate raises otherwise). The K1 table in `CHANGES-K1.md` counted spelling; this one does not.
`ti_coarse.py` (review): 30 -> 6.

### #50: fresh items drew published skeletons

- Cause. A seed rotated which index got which layout from one finite pool, and that pool is what `data/sealed.jsonl`
  publishes with its reference fixes: 27 of the 30 judged items had a published skeleton (24-30 over 63 seeds).
- Fix. Each sealed family has reserved layouts that only a fresh seed draws (`_pick(..., reserved=n)`; the published
  seed `generator.PUBLISHED_SEED` = 20261205 never does, so the published set is the same kinds as before):
  - regex_dos: the bug is `(a|aa)+` (overlapping alternatives) or `(a+a?)+` (a body that splits a run in many ways),
    each in the six wrappers, with the attack length measured per kind (23 / 34 / 18 letters).
  - template_injection: no secret in the context; a helper function is, and a template walks to the secrets
    (`{app.__defaults__[0][key]}`); 16 layouts.
  - crypto_prng_token: a hash of the clock, a fixed-seed LCG, or a clock-seeded generator read through `choice`, each
    with a dict state or an issued-token list; the executed entropy check is the exploit (the seed search and state
    recovery read a clock-seeded `randbytes` stream and do not apply).
  - crypto_padding_oracle: the padding error is a raised `ValueError("bad padding")` instead of a return value.
  - pq_dsa_ecdsa: the classical baseline is Ed25519 (PEM or DER keys, three structures) instead of ECDSA.
- All reserved layouts validate (`test_every_reserved_layout_validates`: 12 regex, 16 template, 6 prng, 6 padding
  oracle, 6 DSA; plus the route-one probe), and a spread of seeds (7, 991, 20270113) in
  `kiro-runs/k6/scratch/valmany.log` (deleted with the scratch folder).
- Before: judged seed 20270101 `skeletons already in published sealed: 27 / 30`; 63 seeds: 24 / 27.4 / 30 of 30
  (min / mean / max). After: `0 / 30` for each of 63 seeds (`sweep_dups.py`; measured when only regex, template and prng
  had reserved layouts: 11 / 30 for seed 20270101, 0 afterwards when padding oracle and DSA got theirs).
- Limit. `generator.py` is public, so every layout is readable there; what the reserved layouts change is that no
  published reference fix (`data/sealed.jsonl`) holds the skeleton of a fresh item. A model that memorised the generator
  would still know them. The summary reports the overlap: `judged_subset.fresh.skeleton_overlap`
  (`judged`, `in_published`) and prints it at the start of a fresh run.

### #48: the mechanical baseline

`mechanical_baseline.py` (`python -m competition.patchproof.mechanical_baseline <tasks or dataset jsonl>`) applies the
review's three text substitutions (unroll `(X+)+`; delete `_INTERNAL` from the context lines; seed `SystemRandom`
instead of a clock-seeded generator) to the vulnerable source and grades the result.

| items | regex_dos | template_injection | crypto_prng_token | share |
|---|---|---|---|---|
| published sealed set (data/sealed.jsonl) | 35 / 35 | 35 / 35 | 35 / 35 | 105 / 105 (the 3 families), 105 of 152 sealed rows |
| judged subset, seed 20270101, before | 6 / 6 | 6 / 6 | 6 / 6 | 18 of 24 ExploitFix items |
| judged subset, seed 20270101, after | 0 / 6 | 0 / 6 | 2 / 6 | 2 of 18 substitution items (2 of 24 ExploitFix items) |

The published set is unchanged by design (its kinds are the ones the review attacked); the fresh items are where the
margin is. `crypto_padding_oracle` (6 items) needs real work and has no substitution.

### #47: fresh seeds refused as near duplicates

- Cause. `build_fresh_subset` and `build_fresh_sealed_dataset` raised `ValueError` when any variant had an n-gram
  Jaccard >= 0.85 with a published task, before any validation, and `main` did not catch it. The review found seeds
  6, 25, 41, 55, 60 and 20270113 refused (about 1 in 12).
- Fix. `generate.fresh_sealed_tasks` screens the variants (`overlap_report.screen_fresh`), skips a repeat and takes the
  next variant index of the same family (12 spare indices per family), so a seed always yields the wanted count. The
  skipped ones are returned as `replaced` (task id, family, reason) and kept in `judged_subset.fresh.replaced` in the
  summary. Only a family left with fewer clean variants than it needs raises. `STATUS.md` no longer claims "40 seeds
  all clean, maximum 0.78".
- Before. At the start of K6 the committed `data/sealed.jsonl` was older than the generator: a sweep against it found no
  refusal, and the K5 report had 3 failing seeds against the K4 data. I measured the real exposure against the sealed
  set the K5 generator publishes: `sweep_dups.py 1 60`: 0 refused (so the review's near duplicates were in a state of
  the generator that has since changed); the replacement path is covered by test, not by a live case.
- After: 63 seeds against the regenerated set: 0 refused, 0 replacements needed. Tests:
  `test_a_variant_that_repeats_a_published_task_is_replaced_by_the_next_one`, `..._finds_a_near_duplicate_...`,
  `test_a_family_with_too_few_clean_variants_raises_...`, `test_no_seed_of_a_sweep_is_refused_...` (40 seeds),
  `test_fresh_seed_replaces_a_variant_that_repeats_a_published_task`.

## #23 remainder

`generate.py --backend` defaults to `bubblewrap` and refuses `unsafe-local` together with `--llm`; `prepare_sft.py`'s
`prepare`, `hidden_grader_passes` and `--grader_backend` default to `bubblewrap` and warn on `unsafe-local`;
`diversify.py` runs no code (validation of its output is `generate.py`'s). `build_fresh_*` keep `unsafe-local` as an
argument default and `eval_patchproof.py` passes it for template-only reference fixes (trusted code, no model).
Tests: `test_k6_defaults.py`.

## Regeneration and checks

- `python -m competition.patchproof.generate --output competition/patchproof/generated --jobs 12` (seed 20261205): ran 6 Dec 17:36 (exit 0). The regenerated `sealed.jsonl` equals `data/sealed.jsonl` except the 12 `pq_dsa_ecdsa` rows (random ciphertexts by design), so `data/sealed.jsonl` is kept as committed.
- `data/sealed.jsonl` refreshed from `generated/datasets/sealed.jsonl`: 152 rows, 3.82 MB. The three PQ families embed
  random ciphertexts by design (`det.py`: two builds of the same seed differ only in `pq_*` rows); all other rows are
  byte-identical across builds.
- Every probe of `probes.py` (reference fix, vulnerable source, counter limits 1/2/3/6, secret rotation, first-call
  gate, miss gate, route-one patch) over all train and sealed rows, bubblewrap: 532 rows, 0 problems (each grade in its own process, `grader.grade_in_process`).
- Every finding's reproduction, before and after: the table rows above.
- Fresh build, `build_fresh_subset(20270101, dir, 6, jobs=32, backend="bubblewrap")`: 20.2 s, 30 kept (WSL, 32 CPUs, desktop with other load).
- Full suite in WSL: 940 passed, 1 failed, 12 skipped (34:46). The failure was `test_ds07_claims::test_bubblewrap_grades_with_rlimits_and_rekeying` grading a padding-oracle fix at the default 5 s per case (the family needs up to 150 s); it now uses the task's `case_timeout` and passes.

## Finished by the owner's session (6 Dec, after K6 stopped)

K6 exited before its last checks. Its final edit had dropped two lines of `_pq_dsa_ecdsa` (`if layout >= 6:` and
`algorithm = "Ed25519"`), so `generator.py` did not import; they are restored. `test_k1_routes.py`'s header-block
hack now also patches the raising layout that fresh seeds draw (names vary), and `test_every_reserved_layout_validates`
validates in worker processes (`generate.validate_all`) instead of 12 threads, which convoyed on the GIL.

Grading in its own process. A 30-item judged wave graded in threads of one process (as Halo grades a wave) ran over
10 minutes; one at a time the same grades need about 30 s of grader CPU. With a jailed backend the environment now
grades each submission in its own `python -m competition.patchproof.grader` process, at most one per CPU, killed
10 s past its budget (`grader.grade_in_process`, `competition/patchproof/tests/test_grade_process.py`). The same wave: 17.3 s on 16 CPUs,
30 of 30 reference fixes pass. Details in `EVAL-BUDGET.md`.
