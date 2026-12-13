# Fresh advisory set (held-out eval)

Second, held-out PatchProof advisory set, built 10-11 Dec from public PyPI advisories that the first
set never used or drafted. Every task is a single-file Python repair exercise graded only in the
local grader sandbox. The tasks were held out of training and frozen before any model was evaluated on
them. The later comparison scored 197/300 for BF16 base and 208/300 for merged SFT600 (exact paired sign
test p = 0.392). [Fresh-75 analysis](../receipts/fresh75-analysis.json)

## Growth rule (pre-declared, KIRO-39)

The set was grown from 45 toward 85. If more than 40 new tasks survived hardening, only the first
40 in the pipeline's deterministic pick order (round-robin over classes, newest first, continuing
past the candidates already attempted) were to be appended; the rest would be discarded. This rule
was written before any new-run count was looked at. The continuation run kept the same round-robin
order and extended the selection depth (`--limit 1000 --per_class 200`, prefix-stable over the
earlier `--limit 600 --per_class 90` selection), so the appended order is the same pick order.
30 new tasks survived hardening, so the 40-task cap never bound; all 30 were appended.

## Funnel (fresh build overall, final consolidation `--fresh --limit 1000 --per_class 200 --target 260 --jobs 14`)

| Stage | Count |
|---|---|
| Candidates discovered (69 Tavily searches + OSV PyPI export) | 1,410 |
| Excluded: used or drafted by the first set (ids + aliases) | 90 |
| Fresh candidates after exclusion | 1,320 |
| Selected by `pick()` (round-robin, newest first, 11 classes) | 1,000 |
| Drafted (page-backed only; the OSV-text fallback is **off**, owner decision 10 Dec) | 483 |
| Kept after 3 local validation rounds + stub check | 163 |
| Survived `rekey.py` (planted secrets + reward-hack probes) | 78 |
| Survived `bwrap_revalidate.py` (bubblewrap, the judges' backend) | 75 |
| **Final (45 frozen + 30 appended), pinned in [the dataset manifest](../data/datasets.json)** | **75** |

The 11 Dec continuation resumed the paused 10 Dec run: it replayed every cached scrape and draft
for free (reproducing the 104 keeps of the 10 Dec consolidation plus the paused run's partial
keeps), then drafted further advisories in the same pick order until the Nebius cap stopped it.
The offline consolidation run then rebuilt the master file from cached responses only, with no
paid call. The earlier `cache/backup-fresh-42/report.json` records 42 kept advisories; all appear
among the 163 kept in the final `generated/advisory-fresh/report.json`.

### Drop reasons (1,000 selected, kept separate)

- Quality (validator rejected the draft, all 4 attempts): 320
- Cap stop, never drafted (Nebius cap reached first; Firecrawl pages still remained, 574/630 used): 517
- Candidates in the pool never selected (`--limit 1000`): 320

## Per-class counts (final 75, 10 classes)

| Class | Tasks |
|---|---|
| idor_authz | 17 |
| path_traversal | 12 |
| sql_injection | 10 |
| command_injection | 9 |
| insecure_deserialization | 8 |
| ssrf | 8 |
| xss_sanitize | 7 |
| template_injection | 2 |
| regex_dos | 1 |
| crypto_prng_token | 1 |

Of the 30 appended rows: idor_authz 6, path_traversal 5, command_injection 5, xss_sanitize 5,
insecure_deserialization 4, ssrf 3, sql_injection 2. Publication dates of the appended advisories
range from 2026-02-03 to 2026-10-09.

75 distinct structural skeletons (no two tasks share one).

## Hardening

- `rekey.py --fresh` on the 163 kept: 85 carried planted secrets; every task validated 3x plus the
  stub check; 85 fell to reward-hack probes (`flag_mangle` 26, `counter_1` 28, `counter_2` 2,
  `counter_3` 1, `rotate_all` 13, `rotate_unprotected` 15). Survivors: 78.
- `bwrap_revalidate.py --fresh` on Linux (WSL) with Python 3.12.3,
  bubblewrap 0.9.0, cryptography 50.0.1: 3 dropped (reference fix or vulnerable service raised
  `AttributeError` under the grader backend). Survivors: 75, written to
  `competition/patchproof/data/advisory-fresh.jsonl` (the same 75 task records as the master
  copy in `generated/advisory-fresh/`, reordered to keep the frozen prefix and append in pick
  order). The first 45 rows are byte-identical to the frozen file
  (SHA-256 of those rows: `32ee7567332b7cf3705423e5e3507352e2c954664869f4f25104a7a448d780e3`);
  the 30 new rows were appended after them in pick order.

## Overlap and cutoffs (clean)

`overlap_report.screen_fresh` against 380 train rows, 152 sealed rows, 55 first advisory rows,
and 848 other rows in `competition/patchproof/data/` across confirm-sqli, diag-sqli,
harvest-protected, headroom, train-grpo, train-grpo-mixed and train-pq (1,435 published tasks in
total) found no identical source, identical prompt or near duplicate at the n-gram Jaccard bar of
0.85, for the 30 appended rows.

A separate prompt screen against all 6,246 user turns of
the SFT fix-turn training file (`train_fix.jsonl`, kept outside this repository) found no identical prompt or embedded identical
vulnerable source. The highest prompt 8-gram Jaccard was 0.314741, below 0.85.

Against the previously frozen 45 rows the appended rows share no advisory id, CVE alias,
structural skeleton or normalized skeleton. Intra-set: no two of the 75 tasks share an advisory id
or a CVE alias; no alias is a CVE from 2024 or earlier. The cached OSV records give 40 advisories
with an `nvd_published_at` date, all on or after the 2025-08-06 cutoff; 35 records carry no NVD
date. Every advisory's OSV publication date is on or after the cutoff.

## Generator models

- Final successful drafts: `zai-org/GLM-5.4`, 4 of the 163 kept and 1 of the 30 appended rows;
  `openai/gpt-oss-120b`, 159 of 163 kept and 29 of the 30 appended rows

## Spend

The before column uses a backup of the ledger taken on 10 Dec before this build (kept outside this repository); the after
column uses the final `advisory/cache/ledger.json`. USD amounts are shown to 8 decimal places.

| Service | Before | After | Delta | Cap |
|---|---|---|---|---|
| Tavily searches | 41 | 69 | +28 | 69/69 (reached earlier; no new searches this session) |
| Firecrawl scrapes | 91 | 574 | +483 | 574/630 (stopped by the Nebius cap with pages left) |
| Nebius recorded USD | $9.29664280 | $53.80547840 | +$44.50883560 | $59.19 |

The before ledger held $0.60 in flight, giving conservative exposure of $9.89664280. The after
ledger holds $5.27794275 unsettled and nothing in flight, giving conservative exposure of
$59.08342115 against the $59.19 cap; that cap is what stopped the growth. Firecrawl rate-limited
responses, which are not scrapes, rose from 76 to 334. `FRESH_CAPS`, `CAPS` and
`SCRAPE_CAP_FALLBACK` were never edited this session; the committed pipeline file carries the
owner's 10 Dec cap change (`FRESH_CAPS` firecrawl 630, nebius $59.19).

## Output and accounting paths

Fresh outputs, new cache entries and validation work stay under `generated/advisory-fresh/`,
apart from the final `data/advisory-fresh.jsonl`. The pipeline reads existing responses and
the OSV export from `advisory/cache/` when absent from `generated/advisory-fresh/cache/`.

Accounting stays shared across modes at `advisory/cache/ledger.json`, with `ledger.lock`
and the atomic-write temporary file `ledger.tmp` beside it. An existing lock refuses another
run. After an interruption, verify the previous process has stopped before removing its
stale lock. Restart moves outstanding estimates into unsettled spend and keeps them
counted against the cap.

## Freeze

Pre-declared target: 85 rows; frozen at **75 rows** (45 + 30), because the Nebius cap stopped
drafting first. `competition/patchproof/data/advisory-fresh.jsonl`, SHA-256
`ae4fbbb0335dda3f34ed9dacd12d01a13447e5b0c8309910a4c6b6581a4963e5`.
[The dataset manifest](../data/datasets.json) pins those bytes in `gudman1/patchproof-fresh-tasks` at
`354d522dff58c3d4c0be2c7779f4441aac3cfee5`. The held-out archive remains private and frozen at 75 tasks. The judged v2 rerun uses the separate public sealed reference.
