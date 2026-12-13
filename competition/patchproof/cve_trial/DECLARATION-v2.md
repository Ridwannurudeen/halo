# PatchProof real-world CVE trial v2: declaration

**Status: exploratory, planning phase.** This file is written and committed before any model call in this
trial. Later changes are listed under "Amendments" with the reason and the commit, and none is made after a
model call unless it says so. Phase 1 (this file) is CPU-only: no model call, no Modal GPU session, no
`run.py` invocation. The run itself is a separate, later phase.

## Question

Same as trial 1: on real, already-fixed, publicly disclosed vulnerabilities in popular pure-Python packages,
how often does each model write a one-file patch that blocks the exploit and keeps the package's own tests
passing? Trial 2 adds new CVEs restricted to the model's trained families, a 40-turn budget, and a harness
that dispatches tool calls through Halo's own code so a bad call reads exactly as it would in a judged episode.

| Arm | Model | Revision |
|---|---|---|
| base | `unsloth/gpt-oss-20b-BF16` | `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` |
| tuned | `gudman1/patchproof-gptoss20b-sft600-merged` | `3efb2bd29265f4ad6fa6a1e0579c102397f5aa20` |

This is defensive research. Every vulnerability below is already fixed and publicly disclosed. Exploits run only
as local tests inside network-blocked Modal sandboxes against the vulnerable package itself.

## 1. Harness parity

Tool calls in this harness are parsed, admitted, refused and worded by Halo's own code
(`halo.environments.tools.definitions`, imported directly by `agent.py`), not reimplemented. The exact code path:

- Unknown tool: `NativeToolRegistry.unknown_tool_message` — `halo/environments/tools/definitions.py:226`, text
  `"Error: Unknown tool '{name}'. Available tools: {sorted names}"`.
- Unknown argument: `NativeTool.bind` — `halo/environments/tools/definitions.py:143`, text
  `"{tool}: unknown argument {names}; its arguments are {declared}"`.
- Everything else a bad call can trigger (missing required argument, wrong scalar type, a tool with no
  parameters) comes from the same `bind` method, also read directly off Halo's code, not re-derived.

**Unit test.** `tests/test_cve_trial.py::test_bad_calls_read_as_the_environment_words_them` calls the harness
with five bad calls (unknown argument, missing argument, wrong type, unknown tool, unparseable JSON arguments)
and asserts the harness's message equals Halo's own message for the same call. A second test,
`test_the_harness_reproduces_the_environments_messages`, replays a 34-call scripted script (`checks/parity.CORE`)
through both the harness and a real `PatchProofEnvironment` run inside a Modal CPU sandbox built from the
evaluator image (`checks/parity.py`, `checks/parity-golden.json` holds the environment's own output), and
asserts every message after the system/task turn matches exactly (`checks/parity.first_difference`). The
recorded result (`checks/parity-result.json`, produced before any model call in this phase, Linux Modal
sandbox): zero differences on the `core` script, and the live limits read off the environment all match this
harness's constants (`max_turns: 40, max_tool_calls_per_turn: 5, max_observation_chars: 16384,
max_length_cutoff_recoveries: 2, carry_reasoning: false, code_timeout: 30, tools_schema_equals_harness: true`).
A second script, `exec`, checks `run_code`'s observation formatting (stdout/stderr truncation, signal causes,
timeout wording) the same way; `checks/parity.py`'s `main` runs both and both must still show zero differences
before any model call in the run phase (see "Run plan").

**Every other difference from the training environment**, declared and each one fixed or justified:

| Difference | Fixed, or kept and why |
|---|---|
| Tool names and schemas | Unchanged. `agent.Tools(workspace, cve).registry.to_openai_tools()` equals `tool_schemas.PATCHPROOF_TOOL_SCHEMAS` byte for byte (`test_tool_schemas_are_the_training_schemas`), the same six: `read_file, write_file, list_files, run_code, run_tests, submit_patch`. |
| Turn mechanics (max tool calls per turn, turn-budget narrowing of `max_tokens`/`thinking_token_budget`, length-cut recovery nudges, stop token, observation cap) | Unchanged, read off Halo's own modules (`halo.environments.episodes.messages`, `.reasoning_effort`, `halo.inference.response`) and covered by the parity tests above plus trial 1's own turn-mechanics tests (`test_only_the_first_five_calls_of_a_turn_run_or_are_shown`, `test_turn_caps_narrow_as_the_episode_budget_runs_down`, `test_a_turn_that_spends_its_whole_cap_is_a_length_cut`, `test_a_context_overflow_ends_the_episode`). |
| Turn budget | Changed: 40, not 20 (see "2. Turn budget" below). This is a declared, deliberate difference from the training contract's 20, justified by trial 1's own turn-use data, not an accident. |
| Workspace | Changed: a checkout of a real package instead of one `service.py`, with `.git` removed. `run_code` and `run_tests` use the same sandbox mechanics (`sandbox.Workspace`, a Modal sandbox with `timeout`/KILL semantics matching `halo/environments/sandbox/languages.py`), only the files inside differ. Declared and kept: real packages are the point of the trial. |
| System and task prompts | Changed from the synthetic grader's prompt: "service" becomes "package", the workspace sentence names a checkout with one target file, the service-code-rules paragraph is removed (real packages legitimately use classes and `open`, which the synthetic grader's static checks forbid), and the reject-input sentence allows the package's own exception type as well as `ValueError`. Declared and kept, same as trial 1; exact text is `agent.SYSTEM_PROMPT` and `agent.task_prompt`. |
| `run_tests` | Runs the package's own pytest command (per-CVE, see "3. CVE set"), not the PatchProof worker's grading harness. Declared and kept: there is no synthetic grader for a real package. |
| Grader | The exploit PoC plus the package's baseline and regression tests (see "5. Pass rules"), not the synthetic grader. Declared and kept, same reason. |
| Unknown-tool-argument wording (trial 1's harness deviation) | Fixed in this harness. Trial 1's own harness reimplemented tool binding and worded an unknown argument as Python's bare `TypeError` text, which does not list the valid arguments; Halo's own environment lists them. This harness now imports Halo's `NativeToolRegistry`/`NativeTool` directly (see above), so the wording is identical by construction, not by a second hand-written copy that could drift again. |

## 2. Turn budget

**40 turns for both arms.** Justified from trial 1's own turn-use data (`results.json`, `runs/`):

| Arm | Attempts | Ended at `max_turns` (20) | Ended by `final_answer` | Other |
|---|---:|---:|---:|---:|
| base | 32 | 10 | 21 | 1 (`unrecovered_empty`) |
| tuned | 32 | 16 | 16 | 0 |

Half the tuned model's attempts and a third of the base model's ran out of the 20-turn budget before reaching a
final answer, on tasks structurally like trial 2's (one-file real-package repair, read/test/write/submit). A
turn-starved attempt cannot be distinguished from a genuinely failed repair, which would bias both arms toward
undercounting passes, more so for whichever arm uses turns less efficiently. Doubling the budget to 40 gives
room to finish without changing anything else about the task. 40 is not picked to guarantee a particular
outcome: both arms get the same budget, so if turn starvation was not the limiting factor the counts will not
move much, and if it was, both arms benefit, not just one.

**Token and wall-time caps**, unchanged from the frozen eval contract and already wired into `agent.py`
(`MAX_TURNS = 40`, committed before this declaration): temperature 1.0, top_p 1.0, top_k off (-1), min_p 0,
repetition penalty 1.0, 12,288 tokens per turn with an 8,192 reasoning cap (`thinking_token_budget`), stop token
`<|call|>`, 128,000 completion tokens per episode, two unproductive-turn recoveries, 16,384-character observation
cap, `code_timeout` 30s. Per-session wall time is capped by `--max-usd` (see "7. Budget"), not by a separate
clock: a session stops once its GPU function's Modal timeout (computed from the cap and the ceiling hourly rate)
is reached, so a turn budget that is too generous cannot overrun the dollar cap, only end some attempts early
and report them as unfinished within the matched comparison, the same safeguard trial 1 used.

## 3. CVE set

**Replication set.** Trial 1's 8 gated CVEs (`cves.json`, task ids `cve-trial-02` through `cve-trial-10` less
`cve-trial-07`; `cve-trial-01` and `cve-trial-07` were dropped at step 0 and never gated). Unchanged files,
unchanged gate outcomes.

**New CVEs: 5 gated, not 10 to 14.** This falls short of the brief's 10-to-14 target and is reported here
rather than papered over. What happened and why, in order:

1. **Selection rule, fixed before any gating.** Two new funnel runs (`funnel.py`, extended to accept
   `--families`, `--min-stars`, `--published-since`, `--max-per-class`), both restricted to the 10 PatchProof
   classes the model trained on (`EXPLOITFIX_CLASSES` in `competition/patchproof/generator.py`, read via
   `split.py`'s `split_for_family`, excluding `insecure_deserialization`, `path_traversal`, `ssrf` — the three
   sealed "unseen" classes — and `crypto_ecb`, the held-out class; the PQ classes are a side set and excluded
   here too since trial 1 and 2 are both about the `exploitfix` metric): `command_injection,
   crypto_padding_oracle, crypto_prng_token, crypto_rsa_e3, crypto_weak_hash, idor_authz, regex_dos,
   sql_injection, template_injection, xss_sanitize`.
   - `funnel-v2-main.json`: advisories published 2025-08-06 (the day after trial 1's cutoff) through
     2026-12-13 (today), `--skip cves.json` so trial 1's CVEs and fix commits cannot recur, `min_stars=100`
     (lowered from trial 1's 1,000 so enough post-cutoff, trained-family advisories survive at all —
     trial-1-style classes are rarer post-cutoff than across the full population), `max_per_class=4`,
     `copyleft_last` so permissive-licensed survivors are preferred and copyleft ones are held in a reserve
     list instead of displacing them. 8 survivors.
   - `funnel-v2-pre.json`: the same classes and stars, advisories published 2024-06-01 through 2025-08-05 (before
     the base model's release), also skipping trial 1's CVEs. This stratum exists because the post-cutoff
     population alone was too thin to reach 10 to 14 after the gate (see below); every CVE drawn from it carries
     `"stratum": "pre-release"` in its task file (already present on `cve-v2-14`) and the weaker "post-release"
     non-leakage argument described below. 2 survivors.
   - **Selection order**: `published_at` descending within each run, main run's survivors first, then the pre
     run's; permissive licence before copyleft reserve within each run. This order is fixed now, before any
     further gating, so a later session resumes it rather than re-deciding it.
   - **Backfill rule**: when a permissive-licensed survivor fails the gate, the next one in the fixed order
     enters, same as trial 1; when the permissive pool in a run is exhausted, its own copyleft reserve enters
     next, in the same published-date order, before moving to the next run's pool. This is why the gated set
     below already includes two reserve entries (`cve-v2-10`, RestrictedPython, pulled from the main run's
     reserve; `cve-v2-12`, OctoPrint, also from the main run's reserve) and one pre-run survivor
     (`cve-v2-14`): the permissive survivors of both runs (10 total) were not enough once the gate and the
     one-file-fix and pure-Python criteria (already applied inside `evaluate`, same as trial 1) thinned them.
2. **Gated, 5 of 5 attempted so far, all passing**, no CVE has yet failed the gate in this trial:

   | Task | Advisory | CVE | Package | Class | Licence | Published | Gate | Baseline tests | Regression tests |
   |---|---|---|---|---|---|---|---|---:|---:|
   | cve-v2-01 | GHSA-wjmf-p669-5m5p | CVE-2026-55520 | Protego | regex_dos | BSD-3-Clause | 2026-08-28 | pass | 4346 | 1 |
   | cve-v2-05 | GHSA-w7rv-gfp4-j9j3 | CVE-2026-34231 | slippers | xss_sanitize | MIT | 2026-03-30 | pass | 30 | 1 |
   | cve-v2-10 | GHSA-hp3v-5vw7-fx9w | CVE-2026-76825 | RestrictedPython | template_injection | ZPL-2.1 | 2026-09-17 | pass | 287 | 7 |
   | cve-v2-12 | GHSA-49mj-x8jp-qvfc | CVE-2025-58180 | OctoPrint | command_injection | AGPL-3.0 (copyleft) | 2025-09-09 | pass | 27 | 3 |
   | cve-v2-14 | GHSA-339r-cjv9-x78g | CVE-2024-11958 | llama-index-retrievers-duckdb-retriever | sql_injection | MIT | 2025-03-20 (pre-release stratum) | pass | 1 | 1 |

   `cve-v2-14`'s exploit needed a non-obvious SQL-injection PoC: the retriever's BM25 query pastes the user's
   query string into one f-string argument of a `match_bm25(...)` call that is itself one item of a 3-column
   `SELECT`, with a fixed `FROM/WHERE/ORDER BY/LIMIT` clause always following on later lines. A trailing `--` or
   unterminated `/* */` comment cannot swallow that fixed tail because it spans several lines and a block
   comment I open inside the query can only close inside the query too (nothing I write can reach forward past
   where the retriever's own code resumes). The working PoC instead closes its own string and the `match_bm25(`
   call, appends a `UNION SELECT ('0'||'` to its payload, and lets the retriever's own trailing `'` and `)`
   close that expression; the retriever's own later text (`AS score, node_id, text FROM documents WHERE ... LIMIT
   N`) then parses as that same UNION branch's column alias and its own FROM/WHERE/LIMIT, with no comment and no
   dependence on the exact whitespace of the template. This is recorded in `exploits/cve-v2-14.py`'s own
   comments so the technique is auditable, not just the result.
3. **Why not 10 to 14.** Several funnel survivors were attempted and set aside rather than forced through:
   - `nicegui` (GHSA-72qc-wxch-74mg): its fix touches two non-test files (`nicegui/functions/style.py` and
     `nicegui/templates/index.html`), so it fails trial 1's own one-file-fix criterion; it should not have
     survived the funnel and is excluded here as a funnel miss, not a gate drop. (The funnel's `single_file_fix`
     check only inspects Python files; an HTML template changed alongside the source file does not trip it. This
     is a funnel precision gap, noted for a later fix, not exploited to keep a convenient CVE.)
   - `dask/distributed`, `whoogle-search`, `openwisp-ipam`, `dosage`, `gradio`, `pgadmin4`: all cleanly pass the
     one-file-fix and pure-Python criteria, but each needs meaningfully more harness work than the five above to
     gate honestly: a full Tornado request-handler context (`distributed`), a Flask application context plus a
     judgement call on whether the advisory's true mechanism is the funnel's assigned class `command_injection`
     or actually insecure deserialization, a sealed, untrained class (`whoogle-search`), the `openwisp-users`
     multi-tenant Django fixture stack (`openwisp-ipam`), pre-recorded network fixtures added by the fix commit
     itself plus the project's scraper pipeline (`dosage`), or a large Flask/SQL-template application
     (`pgadmin4`, already skipped by trial 1 for the same reason — it was trial 1's rank 15 and ranks past 10
     never entered trial 1's gate). None was dropped because it looked like it would fail; each was set aside
     before spending sandbox time on it, so no gate attempt or reason is hidden.
   - **Decision:** stop at 5 new CVEs for this planning session rather than rush a fragile PoC (the cve-v2-14
     SQL injection alone took substantial iteration to get right, see above) or gate a CVE whose class
     assignment is contestable. The next session should gate `dask/distributed` first (closest to ready: one
     clean escape fix, testable with a direct HTTP call to the handler, no browser or heavy fixture stack), then
     decide the rest case by case against this same bar. The pre-registered analysis below (section 6) does not
     assume a specific CVE count; it states its rule in terms of "the new trained-family CVEs gated before any
     model call", whatever that count turns out to be when the run phase starts.

**Contamination checks**, run on 13 Dec 2026 before any model call (`checks/contamination.py`, unchanged from
trial 1, already loads `cves-v2/*.json` through `gate.load_cves`): searched the tuned model's SFT rows
(`train_fix.jsonl`, `replay.jsonl`, `replay_v2.jsonl`) and the training task files at `7a6a6534^` for each new
CVE's distinctive source lines, fix-added lines, and function/class names.

| Task | Fix commit date | Vulnerable long lines found | Fix-added long lines found | Function or class names found |
|---|---|---:|---:|---|
| cve-v2-01 | 2026-06-25 | 0 of 16 | 0 of 7 | only `__init__` |
| cve-v2-05 | 2026-03-30 | 0 of 66 | 0 of 2 | only `__init__`, `render` |
| cve-v2-10 | 2026-07-10 | 0 of 72 | 0 of 5 | only `Wrapper`, `__init__`, `handler` |
| cve-v2-12 | 2025-09-02 | 0 of 116 | 0 of 7 | only `sanitize_filename` (generic) |
| cve-v2-14 | 2024-11-29 | 0 of 42 | 0 of 4 | only `__init__` |

Zero overlap for every new CVE, with the same positive control as trial 1 (12 of 12 sampled training rows found
by the same matcher). This is the evidence against leakage through fine-tuning; it is a text-overlap check and
does not rule out paraphrased exposure.

**Fix-commit dates against the base model's release (2025-08-05)**: `cve-v2-01`, `05`, `10` postdate it (so does
`12`'s advisory publication, though its fix commit, 2025-09-02, is only four weeks after release — a short
margin, noted). `cve-v2-14`'s fix commit is 2024-11-29, nine months before the base model's release: the
post-release date argument that supports the other four CVEs (and all of trial 1's) does not apply to it. Its
only leakage evidence is the content check above (applicable to the tuned model's training data, not to the
base model's pretraining, which this trial cannot inspect). This is a real, stated limitation of including a
pre-release-stratum CVE: if the base model happens to already know this exact fix from pretraining, that would
inflate the base arm's apparent pass rate on `cve-v2-14` specifically, the opposite direction from a result that
would flatter the tuned model. The CVE stays in the set with this caveat rather than being dropped, because (a)
the risk, if real, works against the hypothesis the trial is testing, not for it, and (b) a single CVE's
transcripts are inspected individually in the writeup (see "Analysis"), so an unusually fast or unusually
accurate base-arm pass on `cve-v2-14` specifically would be visible and reported, not averaged away silently.

**Fresh-75 and public advisory set.** Same procedure as trial 1 (DECLARATION.md "Selection", point 3): the
comparison runs in memory against `advisory-fresh.jsonl` and `advisory.jsonl`; no excluded ID, package or count
is written anywhere in this trial's files. The five new CVEs are drawn from the same GitHub Advisory Database
population trial 1 used, under the same exclusion rule.

**Licences.** One of five new CVEs is copyleft (`cve-v2-12`, OctoPrint, AGPL-3.0, pulled from the main funnel
run's copyleft reserve because the permissive survivors of both runs were exhausted by the gate and the
earlier criteria, as described above); it is marked `"copyleft": true` in its task file and in the table above,
matching trial 1's own `cve-trial` set convention (none of trial 1's gated CVEs were copyleft, but the funnel's
`copyleft_last`/reserve machinery is unchanged from trial 1 and is exercised here for the first time in this
trial line). The other four are permissively licensed (BSD-3-Clause, MIT, MIT, ZPL-2.1).

## 4. Attempts

4 attempts per arm per CVE, paired by CVE and seed, same as trial 1. Same decoding as trial 1: temperature 1.0,
top_p 1.0, reasoning cap 8,192. With the replication set (8 CVEs) and 5 new CVEs gated so far, that is 13 CVEs ×
4 attempts × 2 arms = 104 attempts if the run starts today; more CVEs gated in a later session raise this count
proportionally, within the same per-arm dollar cap (see "7. Budget").

## 5. Pass rules

Unchanged from trial 1 (`grade.py`, not touched in this trial): primary is exploit blocked, every baseline test
passes and strict additionally needs every regression test to pass. The final-workspace fallback grading (an
episode that ends without a `submit_patch` call is graded on the target file as the workspace holds it) applies
to both arms, read directly off `run.py`'s own grading call, not reimplemented for this trial.

## 6. Pre-registered analysis

**Unit of analysis.** One CVE is the unit for the primary comparison, not one attempt: attempts from the same
CVE are not independent (they share the sandboxed package, the PoC, the baseline and regression sets, and
often the same failure mode), so treating 4 attempts as 4 independent trials would overstate precision. The
primary measure per CVE per arm is the **pass count out of 4 attempts** (0 to 4).

**Primary analysis: tuned vs base on the new trained-family CVEs, pooled over however many are gated when the
run starts (5 as of this declaration, listed in "3. CVE set").** For each CVE, compute `tuned_pass_count −
base_pass_count` (an integer from −4 to +4). Under the null hypothesis that the arms are exchangeable, the sign
of each CVE's difference is equally likely positive or negative (ties, a difference of 0, are dropped from the
sign test and reported separately, following the usual exact sign test convention). Run the exact two-sided
sign test on the non-tied differences (binomial with p=0.5), the same test family trial 1 declared it would use
for a paired, CVE-clustered comparison with a handful of CVEs, where a normal approximation is not reliable.
This is chosen now, before any run: a sign test needs no assumption about the size of a difference, only its
direction, which suits a 0-to-4 count with few CVEs and no claim about effect size beyond direction.

- **"Tuned better"**: the sign test's two-sided p-value is below 0.10 (loosened from the conventional 0.05
  because the CVE count is small enough that 0.05 is very hard to reach honestly; stated in advance precisely so
  it cannot be adjusted after seeing the data) AND more CVEs favor tuned than favor base.
- **"Base better"**: the mirror image, p < 0.10 AND more CVEs favor base.
- **"No difference"**: p ≥ 0.10, or the non-tied CVE count is too small for the test to reach p < 0.10 even at
  the most extreme possible split (with 5 CVEs, for example, a sign test can reach at most p ≈ 0.0625 only if
  all 5 favor one arm with no ties; anything less extreme is "no difference" by construction, not by a
  post-hoc softening).
- **No optional stopping.** The CVE set for this analysis is fixed by the selection and backfill rule in section
  3 before the run starts; no CVE is added or dropped after seeing any attempt's outcome, and the test is run
  once on the final set, not repeatedly as CVEs trickle in.

**Secondary analyses**, all on the replication set (trial 1's 8 CVEs) and the full pooled set (replication + new
CVEs), reported as plain counts and proportions, no significance test (same reasoning trial 1 gave: with 8 to 13
CVEs total, a secondary test on an already-secondary question would multiply the chances of a flattering
reading without adding real evidence):

- Strict passes (primary AND every regression test) per arm, per CVE and pooled.
- Submission rate: the fraction of attempts that call `submit_patch` before the episode ends, per arm.
- CVEs with at least one primary pass, per arm, on the new set and on the pooled set.
- Turn and token use, per arm, to check whether the wider 40-turn budget actually removed turn starvation as a
  confound (compare against trial 1's table in section 2) rather than assuming it did.
- Per-repository breakdown (as trial 1 did), since `virtualenv` and `mistune` each contribute 2 of the
  replication set's 8 CVEs, and `OctoPrint`/`RestrictedPython`/`llama_index` each contribute exactly one new CVE
  so no repository dominates the new set.

## 7. Budget

**At most USD 15 total, hard stop, with a per-arm GPU cap of USD 4.5 (not trial 1's USD 5).**

Trial 1's actual total was USD 4.84 against an 8-CVE, 20-turn, 32-attempts-per-arm run (RESULTS.md "Cost"):
USD 0.97 and 1.04 for the two H200 sessions (well under their USD 5 caps, because 20-turn episodes rarely used
anywhere near the full session timeout) plus USD 2.63 for CPU sandboxes (the funnel smoke test, 2×2 gate runs
per CVE, the preflight, every episode's `run_code`/`run_tests` calls, and every attempt's fresh-sandbox
grading) plus USD 0.19 for one failed H200 start.

Trial 2 scales two things: the CVE count (8 to roughly 13, 1.6×) and the turn budget (20 to 40, 2×, which raises
both the number of tool calls an attempt can make and, for the GPU session, the wall time per attempt). The GPU
side is already hard-capped by `--max-usd` regardless of how this scales, so it cannot overrun its own cap; the
real estimate needed is for the CPU sandboxes, which are not capped by the same mechanism.

- **CPU sandbox estimate.** Splitting trial 1's USD 2.63 actual conservatively into a part that scales with CVE
  count alone (gate runs, the preflight, per-attempt grading) and a part that scales with turns × attempts
  (every episode's own `run_code`/`run_tests` calls): 0.5 × 2.63 × (13/8) + 0.5 × 2.63 × (40/20) × (1) ≈ 1.07 +
  2.63 ≈ **about USD 3.70 to 4.00** (the attempt count per arm is unchanged at 4, so the attempts factor is 1,
  not an added multiplier; the calculation above intentionally keeps a generous margin over this by using the
  turns ratio alone for the turn-scaling half). Budgeted at **USD 6** to leave headroom.
- **GPU estimate.** Two H200 sessions at USD 4.5 each, hard stop, for USD 9 total. Trial 1's actual GPU spend
  (about USD 1 per arm at 20 turns) suggests 40-turn sessions will likely cost on the order of USD 2 per arm in
  practice, well under the USD 4.5 cap; the cap is set high enough to avoid cutting a session short for budget
  reasons alone, while still leaving the CPU side its USD 6.
- **Total projected: USD 15 (6 CPU + 9 GPU), at the hard stop.** This leaves no margin for a second failed
  start, unlike trial 1's projection; if a failed start happens, the hard stop at USD 15 ends the session, which
  is the intended behavior (fail safe, not fail by silently exceeding budget). Actual spend will be reported
  in RESULTS-v2.md from `modal billing report`, the same way trial 1 reported it, including any CPU sandboxes
  left running and later found and terminated.

## 8. Self red-team

*Selection bias.*
- Lowering `min_stars` from trial 1's 1,000 to 100 for the post-cutoff window (to get any survivors at all in
  the trained-family, post-cutoff population) trades trial 1's "popular package" framing for a wider one.
  Mitigated by reporting the actual star count achieved (`cve-v2-12`'s repo and the others; none are obscure —
  OctoPrint, RestrictedPython and llama_index are all well-known projects) and by stating the change plainly
  here rather than silently reusing trial 1's number while changing its meaning.
- The "pre" funnel stratum (advisories published before the base model's release) was added only because the
  post-cutoff, trained-family population was too thin; this is explained in section 3 rather than left implicit,
  and `cve-v2-14`'s pre-release caveat is carried into the contamination discussion, not just the funnel output.
- `nicegui` was excluded as a funnel miss (a two-file fix the funnel's single-file check does not catch because
  the second file is not Python) rather than as a gate failure; this is recorded as a known gap in the funnel's
  own one-file-fix check, not quietly worked around by picking a different CVE and staying silent about why
  nicegui was skipped.
- Six further candidates were set aside for harness-complexity reasons, not because they looked likely to fail;
  each reason is named in section 3 so a reader (or a later session) can judge whether "too much harness work"
  was a reasonable bar or a convenient one.
- The new CVE count (5) is short of the 10-to-14 the brief asked for. Mitigated by not padding the primary
  analysis's apparent power: the pre-registered rule in section 6 explicitly computes, for the actual count, the
  most extreme p-value a sign test can reach, and states that anything short of that extreme is "no difference"
  by construction. A small CVE count cannot manufacture a "tuned better" verdict; it can only make "no
  difference" more likely, which is the conservative direction.

*Leakage.* Carried over from trial 1 with one addition: the fix-commit-date check now has one exception
(`cve-v2-14`, pre-release stratum) and that exception is named, not folded into an aggregate "all dates check
out" claim. The text-overlap contamination check ran on all 5 new CVEs with the same matcher and the same
positive control as trial 1, and found zero overlap for every one.

*Fairness.*
- Both arms get the harness-parity fixes in section 1, the same 40-turn budget, the same decoding, the same CVE
  order and seeds, and the same grading. The only serving difference is model ID and revision, same as trial 1.
- The wider turn budget could in principle help one arm more than the other if one arm's failures were mostly
  turn-starvation and the other's were mostly genuine repair failures. This is exactly the comparison the
  secondary "turn and token use" analysis (section 6) is for: if the base arm's pass rate jumps disproportionately
  with more turns while the tuned arm's does not, that is itself a reportable finding, not a result to be
  smoothed over.
- The harness-wording fix (section 1) removes a difference that, per trial 1's own numbers, affected the base
  arm's error messages far more often than the tuned arm's (145 of 154 vs 17 of 44 tool errors). Fixing it could
  only help the base arm's apparent performance relative to trial 1, which is the opposite of a bias that would
  flatter the tuned model; it is fixed because it is a real harness bug, not because of which direction it cuts.

*Analysis flexibility.*
- The sign test, its threshold (p < 0.10), the tie-handling rule, and the exact definitions of "tuned better",
  "no difference" and "base better" are fixed in section 6 before any model call, including the small-sample
  degenerate case (section 6's bullet on the most extreme reachable p-value). No analysis choice here depends on
  the eventual CVE count exceeding 5; the rule is written to still be meaningful at exactly 5.
- Secondary analyses are declared as descriptive, not tested, so there is no later temptation to dress up a
  secondary count as if it had been tested.

*Anything else.*
- The funnel's `--families` restriction is new code in this trial (not present in trial 1's `funnel.py`) and is
  exercised for the first time here; `funnel-v2-main.json` and `funnel-v2-pre.json` record its exact criteria
  (including `families` and `min_stars`) so a rerun can be checked against them.
- Gate outcomes for the five new CVEs are 5 for 5 so far; this declaration does not assume any future CVE will
  also pass, and section 3's backfill rule already specifies what happens when one does not.

## 9. Run plan

Exact commands, run from the worktree root on branch `cve-trial`, with `PYTHONUTF8=1 PYTHONIOENCODING=utf-8` on
Windows:

1. **Unit tests** (must pass before anything else): `python -m pytest competition/patchproof/cve_trial/tests -q`.
   22 tests pass as of this declaration's commit.
2. **Parity test** (must show zero differences before any model call in the run phase, rerun if any file under
   `checks/`, `agent.py`, or `halo/environments/` changes after this declaration):
   `python -m competition.patchproof.cve_trial.checks.parity`. Zero differences recorded as of this declaration.
3. **Contamination check** (must show zero source-line overlap for every CVE about to be run, or the run does
   not start for that CVE): `python -m competition.patchproof.cve_trial.checks.contamination`. Zero overlap for
   all 13 CVEs (8 replication + 5 new) as of this declaration.
4. **If more new CVEs are added in a later session**: extend the funnel runs with the same `--families`
   restriction and `--skip` arguments already used (`funnel-v2-main.json`'s and `funnel-v2-pre.json`'s own
   `criteria` blocks record the exact flags), gate each candidate
   (`python -m competition.patchproof.cve_trial.gate cve-v2-<NN>`), and rerun the contamination check before any
   model call touches the enlarged set.
5. **CPU preflight** (must pass for every gated CVE, replication and new, before any model call): extend
   `checks/preflight.py`'s CVE list to include the `cve-v2-*` tasks (it currently only checks `cves.json`'s
   entries) and rerun it; every upstream fix must pass primary and strict grading and every vulnerable file must
   fail (exploited).
6. **The run itself** (out of scope for this phase): `python -m competition.patchproof.cve_trial.run --arm base
   --attempts 4 --max-usd 4.5` and the same for `--arm tuned`, against the CVE set load_cves() returns at that
   time (trial 1's 8 plus every `cves-v2/*.json` entry that has passed the gate).
7. **Report**: extend `report.py` (or write a v2-specific report script) to run the section 6 sign test on the
   new-CVE set alongside trial 1's existing pooled/strict/submission-rate summaries, and write `RESULTS-v2.md`.

## Amendments

None yet; this is the first version of this file. Any change made after this commit, and especially after any
model call, will be listed here with its reason and commit hash, following trial 1's own convention.
