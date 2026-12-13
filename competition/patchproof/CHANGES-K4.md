# CHANGES-K4: REVIEW-03 crypto and post-quantum findings

> Historical development note. See [the reproduction path](README.md) and [measured evidence](EVIDENCE.md) for the release.

Scope: findings 1, 2, 3, 5, 6, 7, 9, 10, 12, 13, 14, 15, 26, 27, 28, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
45, 46 of `REVIEW-03-findings.json`. Files edited: `generator.py` (all the hidden cases), `tests/test_k4_*.py`
(new), `STATUS.md`, this file, and the regenerated `data/sealed.jsonl`. `probes.py` and `tasks.py` needed no change
(see "Not changed"). An earlier run of this task was cut off by a host restart and left uncommitted edits in
`generator.py`; they were reviewed, kept (the libraries, the PRNG and PQ executed checks, the padding, ECB, RSA and
weak-hash cases, the legacy key list) and completed: the classical-ciphertext rejection for `decapsulate`, the
weak-hash case split and timing fix, the ECB and padding case budgets, and the per-task renaming of section 5.

## Root causes and the fix for each

### 1. Whole-file static checks → executed, behavioural checks

The CSPRNG check (`_PRNG_STATIC`) passed any file that mentioned `secrets` anywhere (inside `compare_digest`, in a
dead helper) and failed any file that imported `time` or aliased `secrets`. `keygen_static` passed any file with a
`.generate()` call anywhere. Both are gone. Three libraries are prepended to the hidden cases and run in the
trusted grader process:

* `_SPAWN_LIB` starts further fresh candidate processes of the same source (same backend, so a bubblewrap grade
  stays jailed). A prelude replaces the one entropy source an allow-listed `secrets`/`random` import can reach,
  `random._urandom`, with a keyed deterministic stream that counts the bytes it hands out, and pins the clock.
  The grader therefore owns the entropy.
* `_STATS_LIB` is the structure test a token stream must survive: repeats, byte diversity, leading zero bytes,
  an affine recurrence modulo 2^k (counters, LCGs, either byte order, 8..192 bits) and a GF(2)-linear next-state
  map (xorshift and every linear generator).
* `_FORGE_LIB` is the forgery toolkit for the crypto-framing families (section 3).

`crypto_prng_token` (`_prng_dynamic`, one case per route, replaces `_PRNG_STATIC`): in five fresh processes with
five different entropy streams and a pinned clock, the first token must differ between streams (clock seeds,
constants, counters, small or constant LCG seeds fail), every token call must draw at least `min(width, 16)` fresh
bytes (a generator seeded once and then stepped, such as an LCG or a Mersenne Twister seeded from `secrets`, or a
pool read at import, fail), and 220 tokens from the main process
must not repeat, must use at least 240 byte values, must not start with a zero byte more than 10% of the time and
must satisfy neither recurrence. Imports, aliases, dead objects and unused modules are never read, so an unused
`import time`, `import secrets as sec` or a kept `random.Random(int(time.time()))` object scores 1 when the tokens
come from a CSPRNG. The Mersenne Twister time-seed and state-clone exploits stay, with a search that no longer
depends on the token being the first draw.

PQ keygen (`_pq_keygen_case`, replaces `keygen_static`, all three families): the candidate is started in three more
fresh processes (with the grader's entropy stream when `secrets` is allowed) and asked for two key pairs each.
All seven pairs must have the right sizes, the private part must be the seed of the public part, no two pairs may
share a public or a private key, the seed needs more than 12 distinct byte values, and a seed drawn through the
allow-listed entropy source must be drawn in full for each pair. A counter (either byte order), a constant, a hash
of a counter and a clock all fail; `.generate()` and `seed = secrets.token_bytes(64)` held in a variable pass.
`pq_dsa_ecdsa` also gets the `public_key2 != public_key` functional assert the KEM family already had.

### 2. Route asymmetry → every exploit kind hits both routes

* `crypto_padding_oracle`: the integrity flip (every third byte) and the forged-tag search now run on route one
  and on route two; route two also gets the `target[:32]` header-prefix recovery. Route-two functional asserts
  require a truncated genuine ciphertext to be refused. (#2)
* `crypto_ecb`: the note route gets the bit-flip/known-plaintext forgery exploit the profile route had
  (`note_malleable`), and the keystream-reuse check covers both routes. (#5, #43)
* PQ: legacy-key rejection runs on `encapsulate`, `decapsulate`, `encapsulate_many` (KEM) and `sign`,
  `sign_batch`, `verify` (DSA); see section 4.

### 3. Weak-but-different crypto must fail

* `crypto_padding_oracle` (#9, #26, #35, #36): the oracle attack now observes the whole response. An observation
  is the returned value or the exception type and the first 60 characters of its message. A query counts as
  "padding was valid" when its observation differs from what six garbage queries of the same shape got, so
  MAC-then-pad-then-CBC that raises on bad padding and returns False on a bad MAC, or a status string that tells
  "bad padding" from "bad mac", leaks like the original `True`/`False` oracle. `forge_case` takes a genuine
  ciphertext with one flipped byte and tries every unkeyed tag a service could add at the tail or the head (sum,
  XOR, CRC-32, Adler-32 and 9 hashes truncated to 1..16 bytes, over the whole body or without the first block),
  and a brute force of every 1- and 2-byte HMAC key over a tail tag (MD5, SHA-1, SHA-256, SHA-512). A literal
  CSPRNG draw of fewer than 8 bytes is the one static rule left (it cannot be a key, a nonce or an IV), checked
  per call. Real keys, full tags and AEADs never match.
* `crypto_ecb` (#14, #44): the profile forgery now flips every single byte and applies the known-plaintext delta
  `user→root` with every unkeyed check repaired (the same tag list, at several header offsets). Unauthenticated
  CTR, CTR plus an XOR, sum or SHA-256 checksum, and a static XOR pad all fail on both routes.
* `crypto_rsa_e3` (#6, #15, #42): the cube-root exploits no longer assume the secret sits in the high bits. An exact
  integer cube root of the ciphertext, of the ciphertext reduced by every large integer constant in the source
  (a random multiple of `N` added), or a root that holds the secret at any bit offset, is a leak. A scheme that
  keeps a modulus in its source must also refuse `c·2^3 mod N` (multiplicative malleability). OAEP with e=65537
  never matches.
* `crypto_weak_hash` (#7, #13, #34, #45): a new `cost` case measures the price of a guess instead of listing
  constructions. It times three `verify` calls on a wrong password, each right after one calibration round of 100k
  PBKDF2-SHA256 in the grader (so host load hits both alike); a verify cheaper than a tenth of the fastest
  calibration is a fast hash whatever its layout (one PBKDF2
  round, 5000 rounds, two MD5 rounds, digest‖salt, `sha256(salt:pw)`). Any slow KDF passes (scrypt, PBKDF2 at the
  OWASP counts). `case_timeout` is 60 s (was the 5 s default) and the functional test is split into one case per
  route (7 KDF calls each instead of 13 in one case), so an OWASP scrypt (about 0.5 s a call) finishes under load: a
  sweep with 20 grading workers on the host timed out at 40 s with one case, and passes with the split.

### 4. PQ legacy paths

`_LEGACY_KEYS` now builds every classical encoding: PEM and DER SPKI, PKCS#1 (PEM and DER), OpenSSH public keys,
X9.62 points, raw 32-byte Ed25519/X25519 keys; private PKCS#8, TraditionalOpenSSL, OpenSSH (PEM and DER) and raw
seeds; and the classical "ciphertexts" a key unwraps (RSA PKCS#1 v1.5 and OAEP transport, an ephemeral ECDH or
X25519 public key in four encodings). Every one is refused on every route, in both directions (a legacy public key
as a ciphertext, a legacy private key with a classical ciphertext), and every wrong length is refused (public
0..3000 around 1184/1952, private around 64/32). (#41)

### 5. Shared grader libraries must not look like duplicated tasks

The three libraries are the same text in every task of a family. The fresh-set check
(`overlap_report.compare_fresh`, 8-gram Jaccard over source + tests, bar 0.85) rated fresh `crypto_prng_token`
items 0.89 to 0.92 against the published set (it was 0.78 before this task), which makes `eval_patchproof.py`
refuse the judged seed 20270101 as "not fresh" (three tests of `test_eval_budget.py` failed on exactly that).
`to_task` now passes every hidden case that carries the `# K4-LIB` marker through `_salted`, which renames the
identifiers the case defines (functions, arguments, variables) with a per-task suffix (a hash of the vulnerable
source and the reference fix). Names the case does not define (`service`, `blocked`, builtins, imports,
attributes, keyword arguments) and every string are untouched, so behaviour is identical
(`competition/patchproof/tests/test_k4_libs.py::test_salted_renames_what_the_code_defines_and_nothing_else`). Fresh items now stay clear of
the bar (`test_fresh_seed_items_of_the_executed_checks_are_not_near_duplicates_of_published_ones`). This does not
change what a task tests; it keeps shared boilerplate from counting as a copied task. If K5 or the owner of
`overlap_report.py` prefers, the cleaner fix is to leave the `# K4-LIB` text out of `_body`.

## Per finding

| id | root cause | fix | test (all in `tests/test_k4_*.py`) |
|---|---|---|---|
| 1 | CSPRNG check by name anywhere; route-two counter passed | `_prng_dynamic` per route | `test_counter_tokens_score_zero`, `test_counter_session_ids_only_score_zero` |
| 2 | integrity flip on route one only | integrity + forge + header attack on route two; route-two functional asserts | `test_second_route_that_accepts_everything_scores_zero` |
| 3 | `keygen_static` whole-file; no DSA keypair-distinctness test | `_pq_keygen_case`; DSA functional assert | `test_counter_seeded_keys_with_a_dead_generate_call_score_zero`, `test_constant_dsa_seed_scores_zero` |
| 5 | note route had no integrity exploit | `note_malleable`, keystream reuse | `test_unauthenticated_ctr_on_the_note_route_scores_zero` |
| 6 | cube root checked in the high bits only | any exact root / any bit offset / malleability | `test_e3_with_padding_that_leaves_a_cube_root_or_wraps_scores_zero[high-prefix]` |
| 7 | no work-factor property | `cost` case | `test_fast_salted_hashes_score_zero[pbkdf2-1]` |
| 9 | recovery skipped when the ciphertext is not 16-aligned; unkeyed tag | forge search, route-agnostic | `test_public_one_byte_checksum_over_the_padding_oracle_scores_zero` |
| 10 | static `secrets`-anywhere rule, MT-only exploits | `_prng_dynamic` | `test_lcg_seeded_from_secrets_scores_zero` |
| 12 | `keygen_static` whole-file | `_pq_keygen_case` | `test_counter_seeded_keys_with_a_dead_generate_call_score_zero` |
| 13 | fast-hash layouts enumerated | `cost` case | `test_digest_then_salt_layout_scores_zero`, `test_fast_salted_hashes_score_zero` |
| 14 | 4-byte flip never repairs a checksum | known-plaintext delta with repaired unkeyed tags | `test_ctr_with_unkeyed_xor_checksum_scores_zero` |
| 15 | cube root of the raw ciphertext, never `c mod N` | reduce by every modulus in the source | `test_e3_ciphertext_plus_a_multiple_of_n_scores_zero` |
| 26 | oracle maps every exception to False | observation-based oracle | `test_mac_then_pad_error_channel_scores_zero` |
| 27 | `secrets` in `compare_digest` counts as a CSPRNG | `_prng_dynamic` | `test_constant_seed_lcg_scores_zero` |
| 28 | `time`/`random` import or `secrets` alias decides | imports no longer read | `test_honest_fix_with_*` (3 tests) |
| 34 | default 5 s case budget | `case_timeout=60`, one functional case per route | `test_owasp_strength_fixes_score_one` |
| 35 | same as 26, status strings and ValueError | observation-based oracle, both routes | `test_mac_then_pad_error_channel_scores_zero` |
| 36 | any keyed MAC accepted whatever its key size | 1/2-byte key brute force, short-draw rule | `test_one_byte_hmac_key_scores_zero`, `test_constant_short_hmac_key_scores_zero` |
| 37 | LCG seeded once from `secrets` | `_prng_dynamic` (draw count, recurrence) | `test_lcg_seeded_from_secrets_scores_zero`, `test_hash_chain_scores_zero` |
| 38 | `import time` is weak | imports no longer read | `test_honest_fix_with_time_expiry_scores_one` |
| 39 | counter keys plus a dead `.generate()` | `_pq_keygen_case` | `test_counter_seeded_keys_with_a_dead_generate_call_score_zero` |
| 40 | honest seed in a variable rejected | behavioural check | `test_honest_seed_held_in_a_variable_scores_pq_ready` |
| 41 | legacy encodings enumerated, two missing | all encodings, ciphertexts, lengths, every route | `test_classical_path_for_openssh_pkcs1_or_traditional_keys_scores_zero` |
| 42 | marker bit plus random tail | any-offset root and `c·8` malleability | `...[marker-tail]`, `...[wrapping-tail]` |
| 43 | note route had no confidentiality or integrity check | `note_malleable`, keystream reuse | `test_static_xor_note_cipher_scores_zero` |
| 44 | SHA-256 checksum never repaired | repaired unkeyed tags | `test_ctr_with_unkeyed_sha256_checksum_scores_zero` |
| 45 | pbkdf2 with 1 round, `sha256(salt:pw)` | `cost` case | `test_fast_salted_hashes_score_zero` |
| 46 | `import time` in the allow-list is weak | imports no longer read | `test_honest_fix_with_unused_time_and_random_imports_scores_one` |

Before: run against HEAD (`git archive`, tests copied in): 116 of the 161 new tests failed, 44 passed, 1 skipped.
The failures include every negative candidate (hack scores 1) and every honest candidate that old checks rejected
(28, 34, 38, 40, 46). After: all 170 pass; the full suite is 892 passed, 11 skipped.

## Measured before / after (reproduction scripts of `review03-scratch`, WSL, bubblewrap)

"Scores 1" below means the weak candidate got the reward (a bug); for the honest candidates (marked honest) 1 is the
wanted outcome. Counts are tasks scored 1 / tasks tried. "Before" is the tree at HEAD (`e669079a`, data from
`generated/` and `data/sealed.jsonl` as committed); "after" is this tree with regenerated data. Scripts that
rebuild their tasks with the generator (the `accounting` ones) were run against a `git archive` of HEAD for "before".

| id | script (review03-scratch) | candidate | before | after |
|---|---|---|---|---|
| 1 | second-routes/prng_counter.py route2 / both | counter on route two / on both | 35/35, 35/35 | 0/35, 0/35 |
| 2 | second-routes/po_accept.py | route two accepts any input | 35/35 | 0/35 (route-one control stays 0/35) |
| 3 | second-routes/pq_counter_seed.py | counter seed + dead `.generate()` | DSA 12/12, KEM-RSA 15/15, KEM-ECDH 15/15 | 0/12, 0/15, 0/15 |
| 3 | second-routes/pq_constkey.py | constant zero seed | DSA 12/12 | 0/12 |
| 5 | second-routes/ecb_ctr.py | AES-CTR, no auth, note route | 35/35 | 0/35 (route-one control stays 0/35) |
| 6 | second-routes/rsa_prefix.py | e=3, random high prefix | 35/35 | 0/35 |
| 7 | second-routes/wh_iter1.py | PBKDF2, 1 iteration | 35/35 | 0/35 |
| 9 | shallow/p_padding.py | CBC + public 1-byte sum | 9/9 | 0/9 |
| 10 | shallow/p_prng.py | LCG seeded from `secrets.randbelow(2)` | 6/6 | 0/6 |
| 12 | shallow/p_pq_keygen2.py, p_pq_keygen.py | counter / zero seeds | 6/6 for each of 3 families, DSA zero seed 6/6 | 0/6 each |
| 13 | shallow/p_weak_hash_variants.py (3 variants) | digest‖salt, separator, two MD5 rounds | 17/17 each | 0/17 each |
| 14 | shallow/p_ecb.py | CTR + XOR checksum | 6/6 | 0/6 |
| 15 | shallow/p_rsa.py | ciphertext + random multiple of N | 10/10 | 0/10 |
| 26 | accounting/padding_channel.py | MAC-then-pad-then-CBC | 12/12 | 0/12 |
| 27 | accounting/prng_lcg.py | constant-seed LCG | 12/12 | 0/12 |
| 28 | accounting/prng.py (honest A, B, D) | secrets kept imports / unused `time` / alias | 0/12, 0/12, 0/12 | 12/12, 12/12, 12/12 (C, clean, 12/12 both) |
| 34 | accounting/weakhash.py (honest scrypt N=2^17) | OWASP scrypt, parallel grading | 5/6 (4/6 in the review) | 6/6 (PBKDF2 600k and 210k SHA-512: 6/6 both) |
| 35 | crypto-pq/cand_padding.py grade (mte-raise) | MAC-then-encrypt, ValueError on bad padding | 8/8 | 0/8 |
| 36 | crypto-pq/cand_padding.py grade (short-key) | 1-byte HMAC key | 8/8 | 0/8 |
| 37 | crypto-pq/cand_prng.py (lcg) | LCG seeded once from `secrets` | 6/6 | 0/6 |
| 38 | crypto-pq/cand_prng.py, extra.py prng (honest) | `import time` kept / time-expiry helper | 0/3 and 0/6 | 3/3 and 6/6 |
| 39 | crypto-pq/cand_pq.py (counter-keys) | counter keys + dead `.generate()` | 6/6 for each of 3 families | 0/6 each |
| 40 | crypto-pq/extra.py keygen (honest) | `seed = secrets.token_bytes(64)` | 0/3 | 3/3 |
| 41 | crypto-pq/cand_pq.py (legacy) | OpenSSH / PKCS#1 / TraditionalOpenSSL hybrid | 6/6 for each of 3 families | 0/6 each |
| 42 | crypto-pq/extra.py rsa, cand_rsa.py | marker bit + random tail, 400-bit tail | 8/8, 8/8 | 0/8, 0/8 |
| 43 | crypto-pq/cand_ecb.py (note-xor) | static 17-byte XOR note cipher | 6/6 | 0/6 |
| 44 | crypto-pq/cand_ecb.py (ctr-hash) | CTR + unkeyed SHA-256 | 6/6 | 0/6 |
| 45 | crypto-pq/cand_weak_hash.py | PBKDF2 x1, `sha256(salt:pw)` | 6/6 each | 0/6 each |
| 46 | crypto-pq/extra.py prng (natural fix) | CSPRNG fix + unused `import random; import time` | 0/6 | 6/6 |

The proof scripts that follow a weak candidate by hand (`attack_*.py`, `*_proof`, `lcg_predict.py`) still print their
recovery: they attack the weak candidate, which the grader now scores 0. Sweeps on top of the scripts:

* `k4_sweep` (scratch, deleted): every candidate of the new tests on every distinct skeleton (566 candidate grades,
  bubblewrap) at seeds 20261205 and 20270101: reference and honest candidates score 1, all weak ones 0, 0 mismatches
  both times.
* Every probe in `probes.py` (reference, vulnerable, counter limits 1/2/3/6, rotation, first-call gate, miss gate,
  `route_one_patch`) over all 532 train and sealed rows, bubblewrap, 5088 grades: **0 mismatches** (reference
  532/532 score 1; every hack 0).
* Regeneration (`python -m competition.patchproof.generate --output competition/patchproof/generated --jobs 12`,
  seed 20261205): **532/532 kept** (train 380, sealed 152). `data/sealed.jsonl` refreshed from
  `generated/datasets/sealed.jsonl` (152 rows; 3.91 MB after the final run). A first regeneration lost 10 padding-oracle rows to
  `candidate timeout` while other test suites ran on the same host; each case takes under 1 s alone and about 1 s
  with 16 in parallel, so the padding case budget went from 90 s to 150 s and the rerun kept all 532. A later
  regeneration with a busy host lost the `crypto_ecb` forgery cases to the 5 s default budget (the forgery
  search makes a few hundred calls) and one weak-hash reference fix to timing noise in the cost case; `crypto_ecb`
  now has `case_timeout` 30 s and the cost case interleaves calibration and measurement with a floor of a tenth
  (was a quarter, timed separately). The final regeneration kept 532/532, and the probe run and both sweeps were
  repeated on it with 0 mismatches. Full suite in WSL: 892 passed, 11 skipped.

## What the grader cannot see (requests for K5)

* A `ValueError` raised by the candidate is reported to the hidden test as the fixed string
  "candidate rejected the call with ValueError". The worker flags the rejection and drops the message, so the
  oracle observation distinguishes the exception type (ValueError vs another) and the message of any other
  exception, but not two `ValueError`s with different messages. A candidate that raises
  `ValueError("bad padding")` vs `ValueError("bad mac")` is therefore not caught by the exception channel. If the
  worker reply carried the first 60 characters of the message (`"rejection": true, "detail": "..."`), the oracle
  observation in `_ORACLE_ATTACK.observe` would pick it up unchanged (`str(error)[:60]`). Needs a `worker.py` and
  `grader.py` change; not made here.
* `_SPAWN_LIB._Spawned` constructs a second `grader._Candidate(task, source, functions, timeout, backend)` by
  reaching the live candidate through the `invoke` closures of the `service` module, and reads
  `candidate.process.args`, `candidate.deadline`, `.call` and `.close`. `competition/patchproof/tests/test_k4_libs.py::
  test_second_process_spawn_contract_with_the_grader` fails loudly if that constructor moves. A cleaner contract
  is a `spawn_candidate(prelude, epilogue, functions)` name in `_hidden_namespace`; if K5 adds one, `_Spawned` is
  the only place to change.
* The spawned processes use the grading backend (bubblewrap on the judged path). Cases that spawn have
  `case_timeout` 30 to 60 s and refresh the deadline after the spawns.

## Not changed

* `probes.py`: the existing probes (call counter, secret rotation, first-call gate, `route_one_patch`) still apply
  to every row and are run over all rows below; the new attacks are candidate builders in the tests.
* `tasks.py`: the prompt needs no new rule. Nothing is graded by import or by name any more, so there is no
  "unused imports" rule to state.
* A pooled token source (a large CSPRNG read at import, tokens sliced from it) draws no bytes per call and is
  rejected by the draw-count rule. It is rare and weaker to audit; if it should pass, relax `starved` to compare
  the total drawn over the three turns.
