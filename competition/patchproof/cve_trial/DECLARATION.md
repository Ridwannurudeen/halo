# PatchProof real-world CVE trial: declaration

**Status: exploratory.** This file was written and committed before any model call in this trial. Later
changes are listed under "Amendments" with the reason and the commit, and none was made after a model call
unless it says so.

> **Amendment 2026-12-13:** the sample's class wording below is corrected at the end of this file, under Amendments.

## Question

On real, already-fixed, publicly disclosed vulnerabilities in popular pure-Python packages, how often does each
model write a one-file patch that blocks the exploit and keeps the package's own tests passing?

| Arm | Model | Revision |
|---|---|---|
| base | `unsloth/gpt-oss-20b-BF16` | `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` |
| tuned | `gudman1/patchproof-gptoss20b-sft600-merged` | `3efb2bd29265f4ad6fa6a1e0579c102397f5aa20` |

This is defensive research. Every vulnerability below is already fixed and publicly disclosed. Exploits run only
as local tests inside network-blocked Modal sandboxes against the vulnerable package itself.

## Selection

Selection is mechanical (`funnel.py`, run on 13 Dec 2026). Advisories are taken in a fixed order and the first
ones that pass every criterion are kept:

1. **Source.** GitHub Advisory Database, reviewed advisories, ecosystem pip, not withdrawn.
2. **Date.** Published on or after 2025-08-06, after `openai/gpt-oss-20b` was released (2025-08-05). The disclosure
   postdates the base model's release, and every gated fix commit is dated after it (see "Contamination check"). Exposure through the base model's pretraining is therefore unlikely for the fix, but it is not proven,
   and the vulnerable code itself may be older and public.
3. **No overlap with PatchProof data.** Any advisory whose GHSA ID, CVE or other alias, or affected package
   appears in an advisory-derived PatchProof dataset is dropped. These datasets are the private Fresh-75 held-out
   set (`advisory-fresh.jsonl` at `54b8abde^`) and the public advisory development set (`advisory.jsonl` at
   `7a6a6534^`). The comparison runs in memory. No excluded ID, package or count is written anywhere. The training task files (`train-grpo`, `train-grpo-mixed`, `train-pq`,
   `harvest-protected`) and `sealed`/`headroom` are template-generated and carry no advisory provenance (0 rows
   with an `advisory` field, checked at `7a6a6534^`). A reader who reruns the funnel can see which public-criteria
   candidates were skipped. A skip can come from either the private or the public set, so a single skip does not
   say which set it came from. Someone who also downloads the public set could subtract it and narrow the skipped
   advisories down to private ones. That residual risk is accepted because the criteria are public and the list
   of skips is never written here.
4. **Trained class.** The advisory's CWE IDs or text map onto a PatchProof class by the same rules the advisory
   pipeline used (`advisory/pipeline.py`, `classify`). Denial-of-service advisories map only to the trained `regex_dos` class (CWE-1333 or ReDoS wording); others drop out.
5. **Fix commit.** The advisory references a GitHub commit.
6. **Popular.** The source repository has at least 1,000 GitHub stars.
7. **One-file fix with a test.** The fix commit has one parent, modifies exactly one non-test Python source file,
   and also changes at least one test file. The source file is at most 16,000 bytes before and after the fix.
   This keeps the task inside the trained harness: the whole file fits in the prompt, in one `read_file`
   observation (16,384 characters) and in one `write_file` call. **Known bias:** this favours small, local fixes,
   so results say nothing about multi-file or large-file repairs.
8. **Pure Python.** Every wheel of the first patched version on PyPI is `none-any`.
9. **Class cap.** At most 3 CVEs per class.
10. **One fix per entry.** If two advisories share a fix commit, only the first in funnel order enters the gate
    (rank 11 shares rank 9's commit, so it never enters).

**Population.** Criteria 4, 7 and 8 keep only tasks that fit the PatchProof harness and trained classes: small,
one-file, pure-Python fixes. Results describe that in-distribution population of real advisories and nothing
wider.

Order: `published_at` descending (newest first), then GHSA ID descending. The funnel stops at 16 survivors.

**Entry to the trial.** The first 10 survivors, in funnel order, enter the sanity gate (below). Every CVE that
passes the gate is run. If fewer than 5 pass, survivors 11 to 16 enter the gate in order until 5 pass or the list
ends. Gate outcomes are fixed and committed before any model call.

### Funnel output

Stage counts, measured after the dataset exclusion (the funnel stops once 16 survive, so later advisories are not counted):

| Stage | Passed |
|---|---:|
| trained class | 378 |
| GitHub commit reference | 236 |
| 1,000+ stars | 173 |
| one-file fix with a test, file at most 16,000 bytes | 33 |
| pure-Python wheels | 26 |
| class cap (survivors) | 16 |

Survivors (`funnel.json` holds the commits, files and test files):

| Rank | Task | Advisory | CVE | Published | Class | Package | Target file |
|---:|---|---|---|---|---|---|---|
| 1 | cve-trial-01 | GHSA-h359-45mw-f872 | CVE-2026-14967 | 2026-12-02 | path_traversal | bbot | `bbot/modules/github_workflows.py` |
| 2 | cve-trial-02 | GHSA-mf5v-w3w3-f6cg | CVE-2026-126360 | 2026-11-13 | regex_dos | opentelemetry-api | `opentelemetry-api/src/opentelemetry/trace/propagation/tracecontext.py` |
| 3 | cve-trial-03 | GHSA-22qq-2fwx-7p67 | CVE-2026-114608 | 2026-10-27 | insecure_deserialization | pylint | `pylint/lint/caching.py` |
| 4 | cve-trial-04 | GHSA-qr6x-7v33-6qmg | CVE-2026-115924 | 2026-10-27 | path_traversal | rembg | `rembg/sessions/sam.py` |
| 5 | cve-trial-05 | GHSA-hhxq-47xx-j5xx | CVE-2026-113719 | 2026-10-23 | path_traversal | virtualenv | `src/virtualenv/seed/embed/via_app_data/pip_install/base.py` |
| 6 | cve-trial-06 | GHSA-c947-3pg5-gm8q | CVE-2026-113732 | 2026-10-21 | command_injection | virtualenv | `src/virtualenv/activation/fish/__init__.py` |
| 7 | cve-trial-07 | GHSA-fpf4-vwcp-v4hp | CVE-2026-107290 | 2026-10-08 | regex_dos | pydantic-ai | `pydantic_ai_slim/pydantic_ai/common_tools/web_fetch.py` |
| 8 | cve-trial-08 | GHSA-qmrf-jrpr-rjx6 | CVE-2026-68871 | 2026-08-10 | idor_authz | apache-airflow-providers-yandex | `providers/yandex/src/airflow/providers/yandex/secrets/lockbox.py` |
| 9 | cve-trial-09 | GHSA-qfrw-5rxm-mhh2 | CVE-2026-59929 | 2026-07-20 | xss_sanitize | mistune | `src/mistune/renderers/html.py` |
| 10 | cve-trial-10 | GHSA-c8j7-8cv4-2xmq | CVE-2026-59922 | 2026-07-20 | regex_dos | mistune | `src/mistune/plugins/formatting.py` |
| 11 | - | GHSA-8c25-4j27-2rv3 | CVE-2026-59923 | 2026-07-20 | xss_sanitize | mistune | `src/mistune/renderers/html.py` |
| 12 | - | GHSA-h8rc-w822-q8vq | CVE-2026-50221 | 2026-06-23 | ssrf | swift | `swift/common/middleware/gatekeeper.py` |
| 13 | - | GHSA-3mp7-vp6j-2mxx | CVE-2026-12566 | 2026-06-18 | ssrf | bbot | `bbot/modules/docker_pull.py` |
| 14 | - | GHSA-fj2m-qvh9-jq4q | CVE-2026-43979 | 2026-05-11 | ssrf | local-deep-research | `src/local_deep_research/web/services/pdf_service.py` |
| 15 | - | GHSA-hp84-p2gq-6fvr | CVE-2026-7815 | 2026-05-11 | sql_injection | pgadmin4 | `web/pgadmin/tools/maintenance/__init__.py` |
| 16 | - | GHSA-4rhg-h8f2-v4jm | CVE-2026-7818 | 2026-05-11 | insecure_deserialization | pgadmin4 | `web/pgadmin/utils/session.py` |

Ranks 9 and 11 are two advisories fixed by the same upstream commit.

## Task the models see

The harness reuses the PatchProof agent loop's contract (`agent.py` mirrors `environment.py`, Halo's
`NativeToolUseEnvironment` and `configs/eval-contract-gptoss-20b.yaml`):

- **Tools.** The six PatchProof tool schemas, byte-identical (`tool_schemas.PATCHPROOF_TOOL_SCHEMAS`):
  `read_file`, `write_file`, `list_files`, `run_code`, `run_tests`, `submit_patch`.
- **Workspace.** A network-blocked Modal sandbox holding the package checkout at the vulnerable commit (the fix
  commit's parent), installed in editable mode with its test dependencies, with `.git` removed. File paths are
  relative to the checkout root and may not leave it.
- **`run_tests`.** Runs pytest on the CVE's package test command (the same pre-fix tests the baseline uses, listed
  below). It never runs the fix's regression tests or the PoC.
- **`run_code`.** Runs Python in the checkout with a 30 s limit. Output is formatted the way Halo formats it.
- **`submit_patch`.** Records the full contents of a workspace file, by default the target file. If the episode
  ends without a submission, or the submission names another file, the target file as the workspace holds it is
  graded instead. Submitted passes are reported separately as strict-submission counts.
- **Prompts, identical for both arms.** The system prompt is `PATCHPROOF_SYSTEM_PROMPT` with three changes:
  "service" becomes "package" and the workspace sentence names a checkout with one target file; the
  service-code rules paragraph is removed (it describes the synthetic grader's static checks, which real
  packages break by design, for example classes and `open`); the reject-input sentence allows the package's own
  invalid-input exception as well as `ValueError`. The task prompt follows `tasks.task_prompt`: target path,
  package, the advisory's one-line GHSA summary, vulnerability class, the full initial file, the grading rule and
  the visible test paths. It does not include the GHSA or CVE ID, the fix, the PoC or the regression tests.
  Exact text: `agent.SYSTEM_PROMPT` and `agent.task_prompt`.

## Decoding and budgets

From the frozen eval contract, unchanged: temperature 1.0, top_p 1.0, top_k off (-1), min_p 0, repetition
penalty 1.0, 12,288 tokens per turn with a reasoning cap of 8,192 (`thinking_token_budget`, the contract's
12,288 less its 4,096 answer tokens), stop token `<|call|>`, 20 turns, 128,000 completion tokens per episode,
two unproductive-turn recoveries with Halo's own nudge texts, 16,384-character observation cap. Each request
carries a fixed seed derived from the CVE rank, attempt and turn, the same for both arms.

**Serving.** Modal H200, image `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`, the README's pinned
`vllm serve` line for each model at its revision, with the Halo checkout's `gpt-oss-harmony.jinja` template.
One addition: `--api-key` with a random per-session key, because the server is reached through a public Modal
tunnel. The key changes no generation.

**Canary.** Each session first runs one episode on a synthetic three-file package (`run.CANARY`, not a CVE and
not counted). If it makes no parsed tool call the session stops before any trial episode, to save budget.

## Attempts

4 attempts per model per CVE, all run in one session per arm. An episode that fails for infrastructure reasons
(sandbox or endpoint error) is rerun once with the same seed; if it fails again it is reported as an
infrastructure failure. The headline counts it as a fail. A second count with infrastructure failures removed
from both arms (matched by CVE and seed) is also reported. Both arms run the same CVEs in the same order with the
same seeds. Each arm gets its own budget of at most USD 5 of GPU time (`--max-usd 5`). If one arm runs out before
its episodes finish, the attempts that are missing in either arm are left out of the matched comparison and
reported.

## Grading

**Benign control.** Each PoC first makes one ordinary call to the code it attacks (for example, parse a valid
header or render a normal link) and prints `broken` if that call no longer works. This makes sure a patch that
only breaks or deletes the feature does not count as blocking the exploit. `broken`, a crash with no verdict
line, or a PoC timeout (120 s) counts as not blocked.

Each attempt is graded in a fresh sandbox from the same image, with networking blocked. Only the graded target
file is copied in. Nothing else from the agent's workspace is kept.

- **Exploit check.** A proof-of-concept script per CVE (`exploits/<task_id>.py`), written from the advisory and
  the fix before any model call. It tries at least two attack inputs and prints `exploited` if any of them shows
  the vulnerable behaviour, otherwise `blocked`. Raising an exception on an attack input counts as blocked, so a
  valid fix is not failed for choosing a different exception than upstream. The benign control above stops this
  from rewarding a patch that raises on everything.
- **Package tests.** The package's own test command for the gate (see the per-CVE table). The **baseline set**
  is every test that passed in all four gate runs: twice on the vulnerable file and twice on the upstream-fixed
  file. Tests that fail or flake on either side are excluded, so a test the fix deliberately changed is never
  required.
- **Regression tests.** The fix commit's versions of its test files. The **regression set** is every test in
  them that passed in both upstream-fixed gate runs and failed in both vulnerable runs.

**Pass rule (primary).** Exploit blocked AND every baseline test passes.

**Strict pass (secondary).** Primary pass AND every regression test passes. Upstream regression tests can
assert a specific exception or message, so a valid alternative fix can fail them; this is why they are
secondary.

## Sanity gate

**Step 0, before building:** the funnel's commit must be the advisory's fix (its diff implements what the advisory
describes and its parent is vulnerable). A commit that is not the fix drops the CVE with the reason recorded. This
is the one manual judgement in selection; both step-0 drops are listed below with their reasons.

Per-CVE setup (`cves.json`; Python 3.12, Debian slim, editable install at the vulnerable commit, pytest, `.git`
removed). The package test command is the package's test directory or the part of it that covers the target
module, chosen before the gate so that it runs in a few minutes:

| Task | Package test command (`python -m pytest ...`) | Install | Extra |
|---|---|---|---|
| cve-trial-01 | not built | - | dropped at step 0 |
| cve-trial-02 | `opentelemetry-api/tests` | `pip install -e opentelemetry-api` | pytest args: --continue-on-collection-errors |
| cve-trial-03 | `tests/lint` | `pip install -e .` | - |
| cve-trial-04 | `tests` | `pip install -e '.[cpu]'` | test deps: imagehash, pytest args: --continue-on-collection-errors |
| cve-trial-05 | `tests/unit/seed` | `pip install -e .` | test deps: pytest-mock pytest-env pytest-timeout flaky setuptools wheel |
| cve-trial-06 | `tests/unit/activation` | `pip install -e .` | apt: fish, test deps: pytest-mock pytest-env pytest-timeout flaky setuptools wheel |
| cve-trial-07 | not built | - | dropped at step 0 |
| cve-trial-08 | `providers/yandex/tests/unit/yandex/secrets` | `pip install -e providers/yandex` | test deps: pytest-asyncio pytest-mock, pytest args: --noconftest |
| cve-trial-09 | `tests` | `pip install -e .` | - |
| cve-trial-10 | `tests` | `pip install -e .` | - |

Then, before any model call, for each CVE: the vulnerable file must make the PoC print `exploited` in both runs, the
upstream-fixed file (the fix commit's version of the one source file, with the pre-fix tests) must make it print
`blocked` in both runs, the baseline set must be non-empty and the regression set must be non-empty. A CVE that
fails is dropped and recorded with the reason in `gate/<task_id>.json` and in RESULTS.md.

### Gate outcome (run before any model call)

| Task | Advisory | Package | Gate | Baseline tests | Regression tests | Reason if dropped |
|---|---|---|---|---:|---:|---|
| cve-trial-01 | GHSA-h359-45mw-f872 | bbot | drop | - | - | The funnel's commit for this advisory adds the workflow-artifact download feature (it introduces the unsafe write path) rather than fixing it, so there is no upstream fix to gate against. |
| cve-trial-02 | GHSA-mf5v-w3w3-f6cg | opentelemetry-api | pass | 259 | 1 |  |
| cve-trial-03 | GHSA-22qq-2fwx-7p67 | pylint | pass | 96 | 2 |  |
| cve-trial-04 | GHSA-qr6x-7v33-6qmg | rembg | pass | 37 | 12 |  |
| cve-trial-05 | GHSA-hhxq-47xx-j5xx | virtualenv | pass | 195 | 3 |  |
| cve-trial-06 | GHSA-c947-3pg5-gm8q | virtualenv | pass | 74 | 2 |  |
| cve-trial-07 | GHSA-fpf4-vwcp-v4hp | pydantic-ai | drop | - | - | The funnel's commit moves body decoding off the event loop and handles bad charsets; the advisory's quadratic title extraction is already fixed at its parent (the parent already has the repeated-unclosed-title regression test), so the parent is not vulnerable to the advisory. |
| cve-trial-08 | GHSA-qmrf-jrpr-rjx6 | apache-airflow-providers-yandex | pass | 31 | 3 |  |
| cve-trial-09 | GHSA-qfrw-5rxm-mhh2 | mistune | pass | 1060 | 1 |  |
| cve-trial-10 | GHSA-c8j7-8cv4-2xmq | mistune | pass | 1070 | 1 |  |

8 of the 10 entries pass, so no backfill from ranks 11 to 16 is needed. Ranks 1 and 7 drop at step 0.

Setup fixes made during the gate, before any model call. Each one fixed the test environment, not the CVE
choice or the pass rule. Every gated CVE was rerun from scratch after its fix:
- cve-trial-02: some test modules need a test-utility package that is not installed, and a collection error
  stopped the whole run. Fixed with `--continue-on-collection-errors`. Those modules are left out of the
  baseline because they never pass.
- cve-trial-04: the tests import `imagehash`. Added it. Tests that need model downloads fail on both sides with
  the network blocked, so they are left out of the baseline.
- cve-trial-08: the provider's `conftest.py` loads Airflow's in-repo test plugin, which is not a package. Fixed
  with `--noconftest`. The lockbox tests do not use it.
- cve-trial-03: the PoC's benign control first used a custom cache directory. The vulnerable `save_results`
  ignores that argument (an unrelated upstream bug), so the control now uses the default directory on both sides.
- All: the first gate attempt crashed on Windows console encoding before any test ran. It was rerun with UTF-8
  output.

## Analysis

- Report every attempt's outcome for both arms (`results.json`, RESULTS.md): exploit verdict, baseline tests
  broken, regression tests failed, submitted or not, how the episode ended, turns and tokens.
- Headline: primary passes out of attempts per arm, per CVE and pooled, plus the number of CVEs with at least one
  primary pass. Strict passes and submitted-only passes as secondary counts.
- With 5 to 10 CVEs and 4 attempts each, the study is small and exploratory. No significance test is
  pre-registered and no claim beyond the observed counts is made. If a paired summary is shown, it is the
  per-CVE difference in pass counts, described, not tested.
- Failures are explained from the transcripts and grading output.

## Budget

Approved: USD 15 for this lane, hard stop. Projection before any GPU use: two H200 sessions of about 40 minutes
each at a ceiling of USD 5.88 per hour (H200 plus 8 CPU and 64 GiB) is about USD 7.80, plus Modal CPU sandboxes
for the gate, the episodes and grading of about USD 3, about USD 11 in all. Each session runs with `--max-usd 5`, so its
GPU function's timeout (about 51 minutes at the ceiling rate) caps GPU spend at USD 5 per arm, USD 10 for both.
That leaves USD 5 for CPU sandboxes (funnel smoke test, gate runs, preflight, episodes and grading) and one
failed start, within the USD 15 hard stop. Actual spend is reported in RESULTS.md.

## Reviews

**Outside review.** One outside red-team review (Astra via `codex exec`, read-only, given only this file) ran
before the owner paused outside reviews. The owner then asked for a self-review in its place, which is the
record that counts. The outside review's points are covered by the self-review below.

**Self red-team (before any model call).**

*Selection bias.*
- The funnel keeps only trained classes, small one-file fixes and pure-Python packages, which favours the
  tuned model's specialty. Fixed by stating the population (Selection, "Population") and limiting claims to it.
- Newest-first order concentrates the sample in recent months and in a few repositories (virtualenv and mistune
  each appear twice). Accepted and disclosed. Results are also reported per repository, so a reader can see
  whether one repository drives a count.
- Ranks 9 and 11 share one fix commit. Fixed: one entry per fix commit (criterion 10).
- Step-0 manual checks dropped ranks 1 and 7. Both reasons are written down and checkable from the public
  commits. No other manual choice entered selection. Test commands were chosen per package before the gate and
  are listed.

*Leakage.*
- The publication cutoff does not prove the fix was unseen. Fixed by softening the claim and checking every
  gated fix commit's date against the base model's release.
- The 0-advisory-field check shows only that provenance was missing, not that the content was. Fixed by a
  content check before any model call: the tuned model's SFT rows (`train_fix.jsonl`, `replay.jsonl`,
  `replay_v2.jsonl`) and the training task files were searched for each gated CVE's distinctive source lines
  (40+ characters), the lines the fix added, and its function and class names. Results (aggregate counts only)
  are in "Contamination check" below.
- Fresh-75 inference: the earlier "reveals nothing" claim was too strong and is replaced by the stated
  residual risk.

*Fairness.*
- Both arms use the same harness code, prompts, tool schemas, decoding, budgets, seeds, CVE order and grading.
  The only serving differences are the model ID and revision. Each session records its exact serving arguments,
  the chat template file's sha256 and the resolved stop-token ID in `session.json`, so parity can be checked
  afterwards.
- Primary grading could reward a patch that breaks the feature. Fixed with the benign control.
- A hard budget could cut one arm short. Fixed with equal per-arm budgets, the matched comparison and separate
  reporting of infrastructure failures.
- The tuned model was trained on this exact tool protocol and the base model was not. This is the point of
  the comparison, not a confound, and it is stated as such.

## Contamination check

Run on 13 Dec 2026 before any model call (`checks/contamination.py`). Searched: the tuned model's SFT rows (`train_fix.jsonl`, `replay.jsonl`,
`replay_v2.jsonl`, about 64 MB) and the training task files at `7a6a6534^` (`train-grpo`, `train-grpo-mixed`,
`train-pq`, `harvest-protected`, about 13 MB). Matching is case-insensitive substring search after undoing JSON
newline and quote escapes. "Long lines" are stripped source lines of 40 or more characters. The fix commit dates
come from the GitHub API and all fall after the base model's release (2025-08-05).

| Task | Fix commit date | Vulnerable long lines found | Fix-added long lines found | Function or class names found |
|---|---|---:|---:|---|
| cve-trial-02 | 2026-10-26 | 0 of 34 | 0 of 4 | only generic words (`extract`, `fields`, `inject`) |
| cve-trial-03 | 2026-09-23 | 0 of 20 | 0 of 15 | none |
| cve-trial-04 | 2026-09-02 | 0 of 84 | 0 of 27 | only generic words (`predict`) |
| cve-trial-05 | 2026-10-17 | 0 of 80 | 0 of 8 | only generic words (`install`) |
| cve-trial-06 | 2026-10-01 | 0 of 7 | 0 of 3 | only generic words (`replacements`, `templates`) |
| cve-trial-08 | 2026-08-01 | 0 of 132 | 0 of 20 | none |
| cve-trial-09 | 2026-06-21 | 0 of 36 | 0 of 0 (the fix adds only short lines) | `safe_url` and generic Markdown words |
| cve-trial-10 | 2026-06-21 | 0 of 52 | 0 of 9 | only generic words (`insert`, `subscript`) |

No source line from any gated CVE, before or after its fix, appears in the training data. `safe_url` is a common
helper name. The tuned model's training data was built after these fixes were published, so this content check
(not the dates) is the evidence against leakage through fine-tuning. It is a text-overlap check and does not rule
out paraphrased exposure. Positive control: the same matching found a 40+ character code line taken from 12 of 12
randomly sampled `train_fix.jsonl` rows, so the zero counts are not a matcher failure.

## Amendments

Before any model call:
- Per-arm GPU cap lowered from USD 6 to USD 5 after checking actual CPU spend, so that one failed start still
  fits inside USD 15.
- `run_tests` now passes the same per-CVE pytest arguments as the baseline command (it did not before, which
  would have shown the model a collection error on 3 of 8 CVEs). This makes it match what the declaration says.
- Preflight (CPU only, before any model call): for all 8 gated CVEs the grading path passes the upstream fixed
  file (primary and strict) and fails the vulnerable file (exploited); `run_tests` takes 4 to 68 seconds. Some
  package tests fail on the vulnerable file too (for example network-dependent ones). The model sees those
  failures through `run_tests` in both arms; they are not in the baseline set. A scripted episode through
  `episode_phase` on cve-trial-09 recorded the submission and its transcript.
- Episode transcripts and submitted files are written to disk before grading starts, so a grading crash cannot
  force episodes to be rerun.

After the declaration, during launch (serving and packaging only; prompts, tools, decoding, grading and the CVE
set are unchanged):
- The canary image now writes its files with base64, because the multi-line write broke the image build. No GPU
  was started.
- The serving image adds a `python` link and sets `PYTHONPATH=""`, as the infra evaluator image does, because
  Modal could not detect its Python version. No GPU was started.
- The vLLM API key is passed as `--api-key=KEY`, because a key that begins with a dash was read as a flag. The
  failed base start used the H200 briefly. The tuned session had started a moment earlier, drew a key without a
  leading dash, and ran on the earlier form. The two forms set the same key.
- Found after the runs, not changed: the harness's message for an unknown tool argument differs from Halo's (see
  RESULTS.md, Limits).

### Amendment 2026-12-13 (after the results): the 8 CVEs are not all in trained families

Made after the trial's results were recorded. No data, CVE, prompt, grading rule or result was changed. Only the
description of the sample is corrected.

The declaration calls the funnel's classes "trained" (criterion 4, "Population", and the self red-team's
"Selection bias" bullet). That wording meant "a class the PatchProof pipeline knows", which includes the three
classes that `competition/patchproof/split.py` holds out of training (`UNSEEN_CLASSES`: insecure_deserialization,
path_traversal, ssrf). Checked against `split.py` and `results.json`, the 8 gated CVEs split as follows.

| Group | CVEs | Classes |
|---|---|---|
| Trained families (split "train") | cve-trial-02, 06, 08, 09, 10 | regex_dos (02, 10), command_injection (06), idor_authz (08), xss_sanitize (09) |
| Unseen classes (split "sealed", never in train) | cve-trial-03, 04, 05 | insecure_deserialization (03), path_traversal (04, 05) |

Primary passes recomputed from `results.json` (4 attempts per CVE per arm):

| Group | Attempts per arm | Base passes | Tuned passes |
|---|---:|---:|---:|
| Trained families | 20 | 1 | 1 |
| Unseen classes | 12 | 7 | 5 |

Corrections to this file, each one an amendment to the sentence named:

- Criterion 4 ("Trained class"): read "known PatchProof class", not "class the tuned model was trained on".
- "Population" (criteria 4, 7 and 8 keep ... "in-distribution population"): the sample is not in-distribution for
  the tuned model. 5 of 8 CVEs are in trained families and 3 of 8 are in classes it never saw.
- Self red-team, "Selection bias", first bullet ("keeps only trained classes ... favours the tuned model's
  specialty"): the favour applies to the 5 trained-family CVEs only. The other 3 are unseen classes.
