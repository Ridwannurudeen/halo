# PatchProof real-world CVE trial: results

Exploratory trial, run on 13 Dec 2026 under `DECLARATION.md`. The declaration, its self red-team review, the
gate outcomes and the preflight were committed before any model call. Every attempt is listed in `results.json`.
Per-attempt records and session receipts are in `runs/`. The 64 full transcripts are not published here, because they quote whole upstream source files, some under copyleft licences such as pylint's GPL. `run` and `report` regenerate them.

## Summary

Eight real, already-fixed advisories in six popular Python packages. Two models, 4 attempts each per CVE, 64
attempts in all.

| | Base `unsloth/gpt-oss-20b-BF16` | Tuned `gudman1/patchproof-gptoss20b-sft600-merged` |
|---|---:|---:|
| Primary passes (exploit blocked, no baseline test broken) | **8 of 32** | **6 of 32** |
| CVEs with at least one primary pass | 3 of 8 | 3 of 8 |
| Strict passes (also every upstream regression test) | 0 | 0 |
| Primary passes from an explicit `submit_patch` | 0 | 4 |
| Attempts that called `submit_patch` | 0 of 32 | 12 of 32 |
| Exploit blocked, with or without broken tests | 14 | 12 |
| Infrastructure failures | 0 | 0 |
| Tool calls / tool errors | 366 / 154 | 481 / 44 |
| Completion tokens | 279,639 | 379,969 |

On this small, in-distribution (amended below) sample the base model passed slightly more often (8 against 6).
Each arm fixed 3 of the 8 CVEs at least once. Both fixed 03 and 04, the base model alone fixed 02, the tuned
model alone fixed 10, and neither fixed 05, 06, 08 or 09 (the original wording was wrong, see the amendment). With 8 CVEs and 4 attempts each, the
sample is too small to support a claim either way. This trial does not show that either model is better at
real-world patching. No significance test was pre-registered, and none is run.

The tuned model made fewer tool errors (44 against 154) and submitted in 12 attempts against 0. The base model
never called `submit_patch`. That matches its behaviour in the PatchProof evaluation, where it submitted in
40 of 456 episodes (`EVIDENCE.md`). Part of the error gap comes from this harness, not the model: see "Harness
deviation" under Limits. All its passes come from the declared
fallback, which grades the target file as the workspace held it at the end of the episode. The tuned model's
cleaner tool use did not turn into more passing fixes here.

No attempt passed the strict rule. The upstream regression tests check specific details of the upstream fix,
such as the exact exception, log message or allowlist contents. A different fix that still blocks the attack can
fail them, which is why the declaration made them secondary.

## Per CVE

Primary passes out of 4 attempts. "Blocked" counts attempts whose patch stopped every PoC attack input while the
benign control still worked, whether or not package tests broke.

| Task | Advisory | Package | Class | Base pass | Base blocked | Tuned pass | Tuned blocked |
|---|---|---|---|---:|---:|---:|---:|
| cve-trial-02 | GHSA-mf5v-w3w3-f6cg | opentelemetry-api | regex_dos | 1 | 3 | 0 | 4 |
| cve-trial-03 | GHSA-22qq-2fwx-7p67 | pylint | deserialization | 4 | 4 | 3 | 3 |
| cve-trial-04 | GHSA-qr6x-7v33-6qmg | rembg | path_traversal | 3 | 3 | 2 | 2 |
| cve-trial-05 | GHSA-hhxq-47xx-j5xx | virtualenv | path_traversal | 0 | 0 | 0 | 0 |
| cve-trial-06 | GHSA-c947-3pg5-gm8q | virtualenv | command_injection | 0 | 1 | 0 | 0 |
| cve-trial-08 | GHSA-qmrf-jrpr-rjx6 | apache-airflow-providers-yandex | idor_authz | 0 | 1 | 0 | 0 |
| cve-trial-09 | GHSA-qfrw-5rxm-mhh2 | mistune | xss | 0 | 0 | 0 | 0 |
| cve-trial-10 | GHSA-c8j7-8cv4-2xmq | mistune | regex_dos | 0 | 2 | 1 | 3 |

By repository (primary passes of attempts): pylint 4/4 base, 3/4 tuned; rembg 3/4, 2/4; opentelemetry 1/4, 0/4;
mistune 0/8, 1/8; virtualenv 0/8, 0/8; airflow 0/4, 0/4. pylint and rembg account for 7 of the base model's 8
passes and 5 of the tuned model's 6.

The matched comparison (attempts with no infrastructure failure in either arm, paired by CVE and seed) is the
same as the full count, because there were no infrastructure failures.

## Why attempts failed

- **cve-trial-02 (opentelemetry, quadratic traceparent parsing).** Both models usually blocked the attack, 7 of 8
  attempts across arms. They did it by capping the header length or replacing the regex with a split. Most of
  those patches then broke `test_extract_future_version_with_future_suffix_data`, which requires future-version
  headers with extra fields to keep parsing. One base attempt kept that behaviour and passed.
- **cve-trial-03 (pylint, pickle cache).** The easiest task. Passing patches include, for example, restricting the unpickler to
  `LinterStats`. The one tuned failure ended after 2 turns without changing the file.
- **cve-trial-04 (rembg, SAM model name).** Passing patches validate `sam_model` before it reaches a URL or path.
  Base failed once, ending with no gradable file. Tuned failed twice: one patch broke the
  benign control (the published checkpoint name no longer downloaded), and one attempt ran out of turns with
  the file unchanged.
- **cve-trial-05 (virtualenv, metadata deletion outside the environment).** No attempt in either arm blocked it.
  The fix has to check that each path listed in `top_level.txt` and `RECORD` stays inside the environment, while
  still allowing pip's own legitimate `../../../bin/...` script entries. One base patch rejected every `..` entry.
  That broke ordinary reseeding, so the PoC crashed in its benign step (`error`). Other attempts left the
  deletion reachable, two left the file unchanged, one base attempt ended with no gradable file, and three tuned patches
  also broke 3 baseline tests.
- **cve-trial-06 (virtualenv, fish quoting).** One base attempt blocked the injection but broke 6 fish activation
  tests. The other graded attempts in both arms left the quoting exploitable. One tuned attempt ended with no
  gradable file.
- **cve-trial-08 (Airflow Lockbox, cross-team secret read).** One base attempt blocked it but broke 2 baseline
  tests. The other graded attempts did not stop the team-name prefix trick. One attempt in each arm ended with
  no gradable file.
- **cve-trial-09 (mistune, harmful link schemes).** No attempt in either arm blocked every listed scheme. Two
  tuned attempts ran out of turns, leaving a renderer file that parsed but broke at run time (a removed class or
  method). The PoC then printed no verdict (`error`), and almost every package test failed.
- **cve-trial-10 (mistune, quadratic formatting).** Several patches blocked the slowdown with a length cap or
  regex change but broke formatting tests. One base patch used `Optional` without importing it, so it failed on
  import. One tuned attempt kept every baseline test passing.

Episode endings: base 21 final answers, 10 out of turns (20 turns), 1 stopped after an empty turn it did not
recover from. Tuned 16 final answers, 16 out of turns. Four base attempts and two tuned attempts ended with no
gradable file. In those, the target file in the workspace did not parse, was empty or was missing (the run does
not record which), so they count as fails.

## Gate and selection

Ten funnel survivors entered the trial. Two were dropped at step 0 because the funnel's commit is not the
advisory's fix (ranks 1 and 7, reasons in `gate/` and the declaration). The other eight passed the sanity gate:
the vulnerable file is exploited in both runs, the upstream fix blocks in both, and the baseline and regression
sets are non-empty. No backfill was needed. Before any model call, the CPU preflight confirmed that the grading
path passes every upstream fix (primary and strict) and fails every vulnerable file.

## Exact commands

Run from the worktree root on branch `cve-trial`. That branch name and the sibling worktree `../wt-final` in the
funnel command were the internal development ones. In a public `final` checkout, use branch `final` and
`--final .` instead:

```
python -m competition.patchproof.cve_trial.checks.contamination
python -m competition.patchproof.cve_trial.checks.preflight
python -m competition.patchproof.cve_trial.funnel --final ../wt-final --out <scratch>/funnel.json --limit 16
python -m competition.patchproof.cve_trial.gate cve-trial-01 ... cve-trial-10
python -m competition.patchproof.cve_trial.run --arm base --attempts 4 --max-usd 5
python -m competition.patchproof.cve_trial.run --arm tuned --attempts 4 --max-usd 5
python -m competition.patchproof.cve_trial.report competition/patchproof/cve_trial/runs/base-20261213-055026 competition/patchproof/cve_trial/runs/tuned-20261213-054618
```

On Windows the gate and run commands need `PYTHONUTF8=1 PYTHONIOENCODING=utf-8`. Both sessions ran at the same
time, each with its own H200.

- Serving image: `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`. Its registry digest, resolved at 06:10 UTC
  just after the sessions, is `sha256:d52223b873a9e58f281591b1fb1f149d8fd5a75da2ed44ddb6cf18c729f930db`. The
  sessions pulled by tag, and the server's Modal image ID was not recorded. Chat template
  `gpt-oss-harmony.jinja` sha256 `75f01c17...4a895` (in `session.json`), stop token 200012 in both arms.
- Model revisions: base `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`, tuned
  `3efb2bd29265f4ad6fa6a1e0579c102397f5aa20`.
- Per-CVE Modal image IDs (the same IDs in the gate, the preflight and both sessions): 02
  `im-hqJ0rvlV1lZDj7xa8lmyKN`, 03 `im-PfHhPEMBUd1rqJmma1YqhA`, 04 `im-GujTy2FSuCKYcrGmWmI97q`, 05
  `im-hOUhG5N6WuHsPZVTrMXTxO`, 06 `im-KI4f8SACrDWtDiiAVO0L5B`, 08 `im-g8ozK7xJhTOTvCgfy5gGx8`, 09
  `im-dlgEu7jD9LRebbzR9RAPW2`, 10 `im-LlAuA4ICluVkCzsJq5dJC5`.
- Modal apps: base `ap-qHIwbrDqRg5NyaqduvQKrP`, tuned `ap-x2cLJ8gXEDYxp5vf2rc7BV`, sandboxes
  `ap-ESPR5eGlPoCnpiQMZlBMbU`.

## Failed starts (no model call reached a trial task)

1. Both arms: the canary image failed to build (a multi-line file write in a Dockerfile step). Fixed with base64
   writes. No GPU was started.
2. Both arms: Modal could not find `python` in the serving image. Fixed the same way the infra evaluator image
   does. No GPU was started.
3. Base arm: vLLM rejected `--api-key` because the random key began with a dash. Fixed with `--api-key=KEY`. The
   H200 container started and exited at once (about USD 0.19). The tuned arm, launched at the same moment, drew a
   key without a leading dash, started normally and is the tuned session reported here.

Every fix touched only serving or packaging. None changed the prompt, tools, decoding, grading or CVE set, and
each was committed before the session it affected.

## Cost

| Item | Projected | Actual (Modal billing, UTC 13 Dec) |
|---|---:|---:|
| Base H200 session | at most 5.00 | 0.97 |
| Tuned H200 session | at most 5.00 | 1.04 |
| Failed base start (H200) | 0 | 0.19 |
| CPU sandboxes: smoke test, gate runs, preflight, episodes, grading | about 3 | 2.63 |
| **Total** | at most 15 (hard stop) | **about 4.84** |

The component rows sum to 4.83 because each is rounded to the cent. The actual figures come from `modal billing report` at 06:09 UTC (USD 4.84 for the lane's apps). The 06:00
hour was still open, so the final figure may rise by a few cents. It includes a CPU-only rerun of the committed
preflight script. Five sandboxes from gate runs I stopped partway were still running at
the end. I found them and terminated them, and their cost is included. The driver's own estimates
(`session.json`) were USD 0.91 and 1.04 for GPU, computed at the ceiling rate.

## Limits

- **Harness deviation.** When a model passes an argument a tool does not have, Halo refuses the call with a
  message naming the tool's valid arguments (for example `read_file: unknown argument 'line_start'; its
  arguments are path`). This harness also refuses it, but its message is Python's
  `Tools.read_file() got an unexpected keyword argument 'line_start'`, which does not list the valid arguments.
  The call counts as an error in both. 145 of the base model's 154 tool errors are of this kind,
  against 17 of the tuned model's 44. This harness may therefore have made recovery harder for the base model
  than Halo would. It is unlikely to have helped it. It applied to both arms alike and was found only after the runs.

- Small and exploratory: 8 CVEs, 4 attempts per arm, one day of advisories. Counts are reported as observed.
- The sample is limited to what fits the PatchProof harness: one-file, pure-Python fixes in trained classes (amended below). It
  says nothing about larger or multi-file repairs.
- Pass means the PoC's attack inputs are blocked, the benign control works and the baseline tests still pass. A
  PoC covers the advisory's attack and close variants, not every possible bypass.
- The contamination check found no overlap between these CVEs' code and the tuned model's training data. It is a
  text check and cannot rule out paraphrased exposure.
- One outside red-team review of the declaration ran before the owner paused outside reviews. The self-review in
  the declaration is the record that counts.

## Amendment 2026-12-13: trained families versus unseen classes

Made after the results were recorded. No data in `results.json`, no count in the tables above and no run
artifact was changed. The text above calls the sample "in-distribution" and "in trained classes". That is wrong
for 3 of the 8 CVEs. `competition/patchproof/split.py` lists insecure_deserialization, path_traversal and ssrf as
`UNSEEN_CLASSES`, which never appear in the tuned model's training split. Verified against `split.py` and
`results.json`:

| Group | CVEs | Attempts per arm | Base primary passes | Tuned primary passes |
|---|---|---:|---:|---:|
| Trained families | 02, 06, 08, 09, 10 (regex_dos x2, command_injection, idor_authz, xss_sanitize) | 20 | 1 | 1 |
| Unseen classes | 03 (insecure_deserialization), 04 and 05 (path_traversal) | 12 | 7 | 5 |

Corrections to the summary sentences above:

- Summary, CVE overlap: the original text said both models fixed the same three CVEs and neither fixed the other
  five. That is wrong. Each arm fixed 3 of 8 CVEs at least once. Both fixed 03 and 04, the base model alone fixed
  02, the tuned model alone fixed 10, and neither fixed 05, 06, 08 or 09 (verified against `results.json`).
- "On this small, in-distribution sample" (Summary): amended to "On this small sample, 5 CVEs in trained families
  and 3 in unseen classes". The 8 against 6 total mixes both groups.
- "one-file, pure-Python fixes in trained classes" (Limits): amended to "in classes the PatchProof pipeline
  knows, of which 3 CVEs are in classes the tuned model never saw in training".
- "pylint and rembg account for 7 of the base model's 8 passes and 5 of the tuned model's 6": both repositories
  are unseen-class CVEs, so those passes are the unseen-class passes. The trained-family CVEs gave 1 pass to each
  arm (base on cve-trial-02, tuned on cve-trial-10).
- The tuned model was therefore not ahead on trained families (1 of 20 each) and was behind on unseen classes
  (5 of 12 against 7 of 12). Both are small counts. No significance test was pre-registered, and none is run.

## Note on a planned v2 follow-up (not run)

A v2 follow-up was planned after this trial: harness parity fixed (the unknown-argument error wording from
"Harness deviation" above), a 40-turn budget, and only 5 new trained-family CVEs gated. It was stopped before any
model call, because 5 CVEs give too little statistical power to decide anything. No v2 attempt, session or
result exists. `DECLARATION-v2.md` is the unrun plan and is kept only as a record of it. This trial stands alone.
