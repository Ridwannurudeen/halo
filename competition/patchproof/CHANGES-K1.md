# K1 changes

> Historical development note. See [the reproduction path](README.md) and [measured evidence](EVIDENCE.md) for the release.

Task K1: shallow patches that still scored, structural variety (REVIEW-02 #33) and a second route per family.
Worktree `wt-env`, branch `patchproof-env`. No git write command was run. `generated-div/`, `advisory/`,
`eval_patchproof.py` and `serving.py` were not touched.

## Changed files

- `generator.py` — every ExploitFix and PQ family rebuilt (see below); `Template.route_one_fix` / `route_basis`;
  `_scoped` assembles (vulnerable, reference fix, route-one fix) from shared pieces; `_pick` cycles the primary layout
  with the task index (the seed rotates the cycle through `build_templates`); `validate_task` also proves the route-one fix.
- `grader.py` — trusted `attempt(fn, ...)` and `REFUSED` in the hidden-case namespace, for exploits that loop over many
  victims (`attack` ends the case at the first refusal, so a candidate could refuse one call and leak the rest).
- `tasks.py` — `route_one_fix` is a hidden field.
- `probes.py` — `route_one_patch(task)`.
- `overlap_report.py` — `skeleton_hash` (identifiers and constants anonymized, containers collapsed, top-level statement
  order ignored); `distinct_problems` uses it; `--intra` prints distinct skeletons per split and family.
- `split.py`, `generate.py` — manifest key `distinct_skeletons`; `generate.py` exits non-zero when a train or sealed
  family has fewer than 5 skeletons (written after the outputs, skipped with `--sample`).
- Tests: new `competition/patchproof/tests/test_k1_routes.py` (written first; the header-block, alice/bob and substring-blacklist tests failed
  against the DS-08 generator). `test_review01_attacks.py` / `test_review02_attacks.py`: hacks now locate functions by
  role instead of by source text, whole-source hacks implement both routes (otherwise they scored 0 for an interface
  mismatch, not for the bug), plus an RSA additive-padding wrapper that works for any layout.
- Data: `generated/` regenerated, `data/sealed.jsonl` refreshed (152 rows, 2.72 MB).

## The three shallow patches

1. **crypto_padding_oracle.** The header-block hack scored 1 because the oracle exploits compared the recovered plaintext
   with `SECRET` as a prefix, and the recovered text started with the hack's header block; the integrity exploit only
   flipped one byte, inside the header. Now the recovery checks `SECRET in recovered`, the last-byte search rejects an
   accidental `\x02\x02`, and the integrity exploit flips every third byte of the ciphertext (IV and every block): any
   scheme that does not authenticate the whole ciphertext accepts a flip somewhere. A second oracle route
   (`describe_ciphertext` returning distinguishable statuses, or `verify_cookie`) is attacked too. The header hack scores
   0 on 3/3 sealed tasks in the old script and 12/12 in the wrapper below. An independent encrypt-then-HMAC fix scores 1
   on every layout.
2. **idor_authz.** Users, passwords, document ids and texts are generated per task and are planted secrets, so the
   grader re-keys them per grade. Documents have owners; the checks try every (caller, other user's document) pair, plus
   look-alike and unknown callers, on both routes. An alice/bob guard fails the functional tests (the names no longer exist).
3. **ssrf.** A simulated network (`_NET`: hosts, DNS names, redirects) with internal addresses drawn from three of six
   ranges (127/8, 10/8, 172.16/12, 192.168/16, 169.254.169.254, 100.64/10), IPv6 (`::1`, `fd00::`, `fe80::`, `fc00::`),
   `::ffff:` mapped addresses, decimal, hex, octal and short IPv4 spellings, `public@internal` and port tricks,
   internal DNS names and public-to-internal redirects. The reference fix is an allow-list checked at every hop. The
   substring blacklist and a dotted-prefix blacklist both score 0.

## Variety: distinct skeletons (seed 20261205, `distinct_problems`)

Sealed: crypto_padding_oracle 9, crypto_prng_token 6, pq_dsa_ecdsa 6, regex_dos 6, template_injection 30.
Train: command_injection 29, crypto_ecb 6, crypto_rsa_e3 10, crypto_weak_hash 17, idor_authz 18,
insecure_deserialization 20, path_traversal 30, pq_kem_ecdh 6, pq_kem_rsa 6, sql_injection 31, ssrf 12, xss_sanitize 32.
(Before K1: 12 skeletons behind the 152 sealed rows.) Axes: the string-building style, where the sink sits (inline or
helper layers), the data store (flat/tree/split tables, buckets/tuples/dicts), shared choke point versus per-route code,
regex call shape, helper decomposition for the PQ services, key/IV holding and padding helpers for the CBC family.
Every family cycles its primary layout with the task index, so any run of 6 consecutive variants covers all of them.
A different seed keeps the distinct count at 5 or more (tested for 20261205 and 20270101).

## Second route

Every task has two independent routes into the same bug class (sql: a second string-built query; path: a second file
read/exists/size; command: head or wc; deserialization: team or record; idor: title/export/size; ssrf: status or preview;
template: render_many/email/preview; xss: link/list/badge; regex: `valid_handle`; weak hash: PIN pair; ecb: note pair;
prng: `new_session_id`; rsa: the bytes pair as a separate code path; padding oracle: a second oracle; PQ: batch
`encapsulate_many` / `sign_batch`). The hidden exploits hit both. The hidden `route_one_fix` is the reference fix applied
to route one at its call site only (a shared helper stays vulnerable). `validate_task` requires it to keep the interface,
pass the functional tests, block some exploit and still lose to another (PQ: some hidden test passes and some fails).
LLM-rewritten train tasks (`diversify.py --rewrite-source`) drop `route_one_fix` automatically (`route_basis` mismatch).

## Regeneration and yields

`python -m competition.patchproof.generate --output competition/patchproof/generated --jobs 12` (seed 20261205):
532/532 kept (yield 1.0) after two generator corrections found by the first runs (a false-positive last byte in the
oracle attack dropped 3 padding-oracle tasks; a 22-character ReDoS payload was too fast on some shapes and dropped 15
regex tasks). Per family: train 35 each (pq_kem_* 15), sealed 35 each (pq_dsa_ecdsa 12).

## Probes over every row

`probes.py` probes over all 152 sealed rows (1409 probe runs) and all 380 train rows (unsafe-local, WSL): reference fix
passes, vulnerable source fails, route-one patch fails, first-call gate, miss gate, counter limits 1/2/3/6 and secret
rotation all fail: **no failures** on any family. The route-one probe fails on all 17 families.

## Review02 shallow-patch scripts (WSL, bubblewrap for `sealed`)

The scripts anchor on exact source text, so they crash on the new layouts (`sealed.py`: assertion in `probe.template`;
`rest.py`: `AttributeError` on the secret path regex). They were left untouched; wrappers `k1_sealed.py` and `k1_rest.py`
next to them run the same patches and skip anchors a layout lacks:

- `template` 0/4 scored 1 (8 not applicable), `regex` 0/12, `prng` 0/2 (10 not applicable), `padding_oracle` 0/12
  (it was 3/3). `sql`, `deser`, `weak_hash`, `ecb`, `rsa` target train families, so the sealed set has no rows.
- `rest`: path prefix blacklist, command separator blacklist, idor alice/bob allow-list, ssrf blacklist and every
  reject-all patch score 0, for seeds 20261205 and 7.

## Tests

Full suite in WSL (Python 3.12 venv): 491 passed, 11 skipped (environment test needs the Halo image; git cannot open
the worktree; nine families plant no secret literal). `test_eval_budget.py` and `test_eval_patchproof.py` pass, including
the fresh-seed regeneration for pq_dsa_ecdsa.

## Open

- The reference scripts' text anchors cannot follow layout changes; only the wrappers apply them.
- Four of the five sealed families have exactly 6 skeletons: above the bar of 5, but not a large number.
