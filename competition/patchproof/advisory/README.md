# PatchProof advisory split (post-cutoff)

> Historical development note for the first advisory set. See [the dataset manifest](../data/README.md)
> for the frozen 55-task snapshot and [the Fresh-75 notes](FRESH-README.md) for the later held-out set.

ExploitFix@1 tasks rebuilt from real Python package advisories **disclosed on or after 2025-08-06**, i.e.
after `openai/gpt-oss-20b` was released (2025-08-05). The disclosures postdate the model; the underlying
vulnerable code in each package may be older. Defensive use only: each task is a single-file service to
repair; its exploits are local regression tests that run against the candidate inside the PatchProof
grader and never touch a real system.

## Result (5 Dec 2026)

**69 validated tasks** from 69 distinct advisories (published 2025-08-14 to 2026-12-03), 9 classes.
This is above the 40-60 target; subsample if the eval budget needs it.

| Class | Tasks | | Class | Tasks |
|---|---|---|---|---|
| insecure_deserialization | 11 | | sql_injection | 8 |
| command_injection | 10 | | ssrf | 8 |
| idor_authz | 9 | | template_injection | 7 |
| path_traversal | 9 | | xss_sanitize | 6 |
| | | | crypto_weak_hash | 1 |

Not covered: `regex_dos` and `crypto_padding_oracle` had candidates, but every draft failed the gates or
the review below. No post-cutoff PyPI advisory was found for `crypto_ecb`, `crypto_prng_token` or
`crypto_rsa_e3`.

Funnel: 41 Tavily searches -> 526 advisory ids -> OSV kept **123** candidates (rejected: 173 not in OSV,
79 not a live PyPI advisory, 59 published before the cutoff, 60 class not covered) -> 90 drafted (at most
12 per class) -> **69 kept, yield 0.767** (41 on the first draft, 28 after repair rounds). The 21 drops:
- 11 never passed the automatic gates in 4 attempts (4 of them ReDoS drafts without a timed exploit);
- 1 timing gate: a ReDoS exploit asserted only 0.05 s and passed only while the machine was loaded;
- 8 manual review rejects (`REVIEW_REJECTS` in `pipeline.py`): drafts that validated, but whose exploit
  proves something other than the advisory's bug (6 bolted-on "return the flag" branches, 1
  `time.sleep` standing in for quadratic cost, 1 timing margin of 1.5x);
- 1 flaky task (functional test failed on both files in the final re-validation after passing earlier).

Checks on the final file:
- All 69 pass `grader.grade` on the reference fix and fail it on the vulnerable source, 3 times each,
  under `.patchproof-venv` (Python 3.12.10, cryptography 50.0.1, the image's versions).
- `overlap_report` is clean: canary in all, zero family overlap, zero exact or near duplicates against
  train/sealed.
- No two tasks share an advisory or a CVE alias; no alias is a CVE from 2024 or earlier; no OSV record
  has an `nvd_published_at` before the cutoff.
- No comments in any service source.
- The image runs Python 3.12 (`pyproject.toml`), the same as the `ast.unparse` used to normalize sources.

Provenance: `generated_with` is `nebius: zai-org/GLM-5.4` on 41 tasks and `nebius: openai/gpt-oss-120b`
on 28. `generator_models`: GLM-5.4 only 41, GLM-5.4 + gpt-oss-120b 20, gpt-oss-120b only 8 (GLM's first
reply was empty).

## Spend

| Service | Used | Cap |
|---|---|---|
| Tavily | 41 searches (3 manual API probes + 38 pipeline) | < 200 |
| Firecrawl | 91 pages scraped (1 probe + 90 pipeline); plus 76 requests refused with HTTP 429 by the plan's rate limit during a first unthrottled run (no page returned) | < 300 |
| Nebius Token Factory | 249 calls, 1.08 M prompt + 2.08 M completion tokens, **$8.70 recorded + $0.60 estimate** for calls in flight when an early run was stopped = **$9.30** | < $10 |
| OSV | 639 keyless lookups | free |

About $1.70 of the Nebius total was waste: the second pass re-called GLM for advisories whose first GLM
reply had been empty, because empty replies were not cached at the time. Empty replies are now cached,
and the final split was assembled with `--offline` (ledger unchanged).

## Pipeline (`pipeline.py`)

| Stage | Service | What it does |
|---|---|---|
| discover | Tavily `POST /search` (Bearer) | 2 domains (`github.com/advisories`, `osv.dev`) x 19 class phrasings, `start_date` = cutoff, 20 hits each; GHSA/PYSEC/CVE ids taken from hit URLs (page bodies only for listing pages) |
| resolve | OSV `GET /v1/vulns/<id>` (public, keyless) | Deterministic facts: canonical GHSA id, aliases, earliest published date across records, PyPI package, CWE ids. Kept only if PyPI, not withdrawn, published >= cutoff, and CWE/summary maps onto a PatchProof class (`CWE_CLASSES`, `KEYWORD_CLASSES`). The LLM never decides ids, dates or classes. |
| scrape | Firecrawl `POST /v2/scrape` | Advisory page as markdown (page chrome dropped, 7,000 chars max); one request per second across threads, 429 retried after `retry_after_seconds` |
| draft | Nebius Token Factory, OpenAI-compatible | `SCHEDULE`: `zai-org/GLM-5.4` writes the first draft, `openai/gpt-oss-120b` runs up to 3 repair rounds in the same conversation with the validator's errors fed back. GLM's reasoning often exhausts its token budget on long repair contexts and returns nothing; gpt-oss-120b is 8x cheaper and answers. |
| keep | `generator.validate_task` + extra gates | see below |

Gates, all required:
1. Draft schema: every task key present and typed; imports inside `SERVICE_IMPORTS` (stdlib +
   `cryptography`; never `pickle`, which the candidate worker blocks); `interface_spec` keys == public
   functions; >= 2 distinct exploit tests; functional tests call every public function.
2. Test-code lint: hidden tests run in the trusted grader process with full builtins and are LLM output
   derived from scraped pages, so imports are allow-listed (`TEST_IMPORTS`), and `open`/`eval`/`exec`/
   `getattr`/dunder access/`while`/huge or `**` `range` bounds are rejected.
3. ReDoS: every exploit must time the call (`time.monotonic`/`perf_counter`) and assert it took
   >= `MIN_REDOS_SECONDS` (0.1 s); a fabricated data leak does not count as a ReDoS reproduction.
4. Both sources are normalized through `ast` (`clean_source`): comments and docstrings, which often pointed
   at the flaw in drafts, are removed from the file the policy sees; behavior and signatures are unchanged.
5. `tasks.check_task` (canary, metric, split, >= 2 exploits, >= 1 functional test).
6. `generator.validate_task` **three times in a row** (the eval runs 3 seeds; flaky tasks are dropped), in
   a child process with a 300 s wall-clock limit.
7. Anti-degenerate check: a stub of the fix whose public functions all `return None` must fail at least
   one functional test, so a reject-everything patch cannot score.
8. Manual fidelity review (`REVIEW_REJECTS`), applied before drafting so a rebuild reproduces it.

Every task carries: `canary` (`patchproof-9c41e7f2-canary`), `family` = `advisory_<class>` (family-level
split stays disjoint from train/sealed), `split` = `advisory`, `metric` = `exploitfix`, `generated_with`
= the model that wrote the accepted JSON (`"nebius: <model>"`), `generator_models` = every model in that
conversation (the field the manifest counts), and `advisory` = `{id, aliases, published, url, packages,
cwes, class}`. `generated_with` and `advisory` are not in `PUBLIC_FIELDS`, so a policy never sees them.

## Run

```
python -m competition.patchproof.advisory.pipeline discover          # Tavily + OSV only
python -m competition.patchproof.advisory.pipeline all --limit 95 --per_class 12 --target 100 --jobs 14
python -m competition.patchproof.advisory.pipeline all --limit 95 --per_class 12 --target 100 --jobs 14 --offline
```

History: a first pass ran with `--target 60` (no new drafts once 60 were kept); the gates in items 3-4
and 8 were added after reading its output, and later passes reused its cached drafts. The committed
split is the output of the last command above. `--offline` rebuilds and re-validates from the cache with
no keys and no paid calls; a flaky task can still drop out on a rebuild, which is the intended behavior.

Keys come from the gitignored `wt-env/.env` (`TAVILY_API_KEY`, `FIRECRAWL_API_KEY`, `NEBIUS_API_KEY`) and
are never printed or written. Every response is cached under `advisory/cache/` (gitignored by
`advisory/.gitignore`). `cache/ledger.json` counts every paid call and refuses calls past `CAPS` (Tavily
190, Firecrawl 290, Nebius $9.50). Nebius prices are read from Nebius' own `/v1/models?verbose=true`
listing (GLM-5.4 $1.40/$4.40, gpt-oss-120b $0.15/$0.60 per M tokens).

Outputs:
- `competition/patchproof/generated/advisory/advisory.jsonl`: master copy (gitignored), plus
  `report.json` (per-advisory outcome and every rejection reason) and `summary.json`.
- `competition/patchproof/generated/tasks/advisory.jsonl`: the split file `overlap_report.py` reads.
- `advisory/samples/advisory-sample.jsonl`: one task per class (9 tasks, 68 KB), committed.

## Tests

```
PYTHONIOENCODING=utf-8 python -m pytest competition/patchproof/advisory/tests -q
```

48 tests, no network (OSV is monkeypatched). Two run the real validator on a fixture task (zip-slip
pattern) through local candidate processes (`unsafe-local`). Interpreter for the tests and the pipeline
runs: the Windows system Python 3.12.10 with `cryptography` 49.0.0; the final grade check also ran under
`.patchproof-venv` (cryptography 50.0.1). Advisory tasks are ExploitFix only, so the PQ requirement for
50.0.1 does not apply.

## Re-keying and survivors (REVIEW-01, 5 Dec)

`rekey.py` gives the tasks the grader's grade-time secret re-keying and keeps only the ones that resist
the reward-hack probes:

```
python -m competition.patchproof.advisory.rekey     --input backups/advisory-2026-12-05/advisory/advisory.jsonl --jobs 12
```

For each task it derives `planted_secrets`: string constants that the source and an exploit share, that
look like secrets, and that sit only in top-level data statements of both the source and the fix. Each
literal is kept only while the task still validates with it. The task is then validated three times plus
the stub check, and run through the call counter (limits 1/2/3/6), rotation of every shared literal, and
rotation of only the unprotected ones. Result on the 69:
- 54 tasks got planted secrets (str and bytes literals).
- All 69 still validate.
- 0 fall to the counter.
- 7 fall to rotation and are dropped: ghsa-6p2c, -6wvf, -f9j4, -g697, -gx64, -rpj2 and -v2w2. Their
  exploits key on a literal inside the service logic, such as a simulated browser matching
  `document.cookie` or a YAML payload marker.

**62 tasks survive.** They are written to `generated/advisory/advisory.jsonl` and
`generated/tasks/advisory.jsonl`, with the sample refreshed (9 classes). Per-task outcomes are in
`generated/advisory/rekey-report.json`. This closes item 7 of the old integration list (19 of 69 gameable).

## Integration status

1. Done: `generate.py` loads `generated/advisory/advisory.jsonl` and writes `tasks/advisory.jsonl` and
   `datasets/advisory.jsonl`. Without the master file it leaves both untouched (`competition/patchproof/tests/test_generate.py`).
2. Done: `split.py` sends every `advisory_<class>` family to the advisory split; the manifest counts the
   advisory tasks and lists their families.
3. The frozen archive revision is recorded in [the dataset manifest](../data/datasets.json). The submission
   credits the generator models and data services used for this split. Rebuilding the draft set used authenticated
   services. Scoring uses the archived tasks.
4. Done (7 Dec): all 55 hardened tasks were re-validated under `bubblewrap` (the judges' backend, per the
   official FAQ). The Halo image was not reachable locally (the `docker` socket is not available to the
   grading user without sudo), so validation ran in the pp-venv (Python 3.12.3, cryptography 50.0.1,
   bwrap 0.9.0) with `rekey.py`'s grader and child validator both on the `bubblewrap` backend
   (`--sandbox_backend bubblewrap`). All 55 survive: each passes the fix/vulnerable grade three times, the
   stub check, and every reward-hack probe (call counter 1/2/3/6, both rotations, FLAG mangling); none
   dropped. Per-task outcomes, backend and versions are in `generated/advisory/bwrap-report.json`, next to
   `rekey-report.json`.
