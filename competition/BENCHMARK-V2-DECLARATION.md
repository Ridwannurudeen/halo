# PatchProof benchmark v2: pre-registration

Written on Sat 12 Dec 2026, before any model has been scored on a benchmark v2 item. The code under test is commit
`68906fa5786eac929eff0e3b6a634e200c5822a3` on branch `final`; this file is committed after it, and the paid runs launch
from that code commit. Nothing below changes after the first result.

## Why v2

The 12 Dec audit (`codex-runs/final-audit-astra/FIXLIST.md`) verified three gaps in the judged held-out families. v1 stays
as it was, so every earlier receipt still regenerates (see "v1 stays reproducible").

1. **crypto_ecb never tested cross-route confusion (FIXLIST #39).** The v1 reference fix seals the profile and note
   routes under one AEAD key with no associated data, so a note token opened as a profile forges `role=admin`. The audit
   found every v1 reference fix forgeable this way (105/105 headline items), and so were 58 of the 71 SFT600 passes and
   21 of the 25 base passes.
2. **ssrf drew carrier-grade NAT only half the time (FIXLIST #73).** `_ssrf_internal` sampled 3 of 6 internal ranges.
   A denylist built on `ipaddress.is_private`, which misses 100.64.0.0/10, therefore passed every item that drew no
   CGNAT host.
3. **Three benign inputs were required but never stated.** The grader fails a patch that raises ValueError on these
   inputs, and the prompt never says they are valid:
   - crypto_ecb: an email containing `&role=admin`, other delimiters or control bytes, passed to the profile-encrypt
     function outside the attack wrapper;
   - insecure_deserialization: a `fields` value given as a list of `[key, value]` pairs, used as the differential
     baseline on both routes;
   - path_traversal: an empty file name (`read_file("") is None`).

   Astra's declared-input draft (`codex-runs/astra-topspot/contracts.md`) hardcoded `encrypt_profile` and `read_file`.
   The generator renames public functions per item (`_SYNONYMS`, `_vary_surface`), so the draft named the wrong function
   for most items.

FIXLIST #37 also found that crypto_ecb and pq_dsa_ecdsa fresh items come from the same 6 reserved skeletons on every
seed. The generator is not redesigned for this. The analysis instead reports a skeleton-clustered view for those two
families and gives no item-level p-value for them.

## What changed (commit 68906fa5)

- `competition/patchproof/generator.py`
  - `BENCHMARK_VERSIONS = (1, 2)` (line 36).
  - `build_templates(..., benchmark=1)` sets `rng.benchmark` (lines 5143-5164). The default stays 1, so training
    generation and the published sealed set are unchanged by construction.
  - crypto_ecb v2:
    - `_ECB_AEAD_V2` seals under associated data per route (lines 2814-2826).
    - The reference fix seals the profile route under `b"profile"` and the note route under `b"note"`, at the route on
      the separate-route layouts and through a helper that now takes the route's name on the shared layouts (lines 2976-3011).
    - A tenth exploit (lines 3203-3220, appended at line 3258) opens a note sealing `email=mallory@example.com&role=admin`
      as a profile, and is exploited if that yields `role == "admin"`. On the keyed layouts, where the original already
      keeps a key per route, the same case also tries the profile cut-and-paste admin forgery, so it is exploited on
      every vulnerable original, as the generator's validation requires. Every call in it sits inside a `try`, so it
      adds no benign-input requirement.
  - ssrf v2: one CGNAT host (100.64-127.x) in every item, beside two of the other five ranges (lines 1618-1623). Every
    v4 host is in the fixed numeric sweep, which both routes are attacked with.
  - Stated inputs: a new `Template.input_requirements` (line 92) is written with canonical names and renamed with the
    item by `_vary_surface` (line 5109), as `description` is. `to_task` emits it only when non-empty (lines 173-174), so
    v1 task bytes are unchanged. The texts are at lines 909-913 (path_traversal), 1266-1272 (insecure_deserialization,
    naming both routes) and 3264-3269 (crypto_ecb).
- `competition/patchproof/tasks.py`: `OPTIONAL_PUBLIC_FIELDS = ("input_requirements",)`. `task_prompt` adds one line
  per requirement after the interface line: "Required behavior for valid input: ...". `check_task` validates the field.
- `competition/patchproof/generate.py`: `fresh_sealed_tasks` and `build_fresh_sealed_dataset` take `benchmark` (default
  1).
- `competition/patchproof/eval_patchproof.py`:
  - `--benchmark {1,2}` defaults to 2 for fresh items. The published set is v1 by construction, and `--benchmark 2`
    without fresh items is refused.
  - The judged command keeps its one-command shape.
  - The version is written to every run summary (`benchmark_version`, top level and in `judged_subset`), the headline
    (`BENCHMARK v2`), the private dataset tag, output folder and summary file name (`fresh<seed>-v2`).
  - It is a pooling signature key (`_SIGNATURE_KEYS`). A summary without it counts as v1, so v1 and v2 never pool.
- `competition/patchproof/public_exports.py` is unchanged. The results Space accepts a fixed set of summary fields and
  `dataset_tag == fresh<seed>`. Public v1 and v2 runs differ by `dataset_sha256`, which `eval_statistics.PAIR_SETTINGS`
  already requires to match.
- `competition/patchproof/benchmark_v2_analysis.py`: the analysis declared below.
- `competition/infra/h200_session.py`:
  - `--benchmark-arm {base,merged}` is a fixed profile: `eval_sweep` only, seeds 20270211/12/13, evaluator arguments
    `--benchmark 2 --require_contract_sha256 9ac183ac...`, `--timeout-seconds 7200`, `--max-usd <= 18`. Any model,
    adapter or evaluator override is refused.
  - The arm's model is served alone at its pinned revision (`--revision` and `--tokenizer-revision`).
  - Before any evaluator runs, the container fetches the private pinned sealed reference with the Modal secret, pins
    the base contract tokenizer cache, records `contract-model.json`, then goes offline and drops the tokens.
  - A launch ref may be on `final` as well as `patchproof-env`.
- `grader.py`, `overlap_report.py`, `split.py`, every training family, every training file and the published sealed set
  are untouched. pq_dsa_ecdsa items are identical in v1 and v2 (test).

## v1 stays reproducible

- `--benchmark 1` and the generator default rebuild v1. `test_benchmark_v2.py` pins the SHA-256 of the first 14 tasks
  of every sealed family at seed 20270101 and at the published seed, taken from the generator before this change.
- A CPU rebuild at this commit of the judged items for seed 20270101 with `--benchmark 1` gives
  `dataset_sha256 = 24ae39b5ffe4e27d4517c4e4e3e755f05907c2a5a818e5cc40d893919e22f239`. That matches the receipt prefix
  24ae39b5 the audit reproduced.

## Overlap screening stays valid

v2 changes held-out item content: the crypto_ecb reference fix and exploit list, the ssrf host draw, and the prompts of
three families. Screening needs no change, because it always runs on the actual candidates.

- `fresh_sealed_tasks` compares each v2 candidate's vulnerable source, its v2 prompt, and the 8-gram Jaccard of source
  plus tests with every task of the pinned reference `gudman1/patchproof-eval-tasks@b0c40ca9` `sealed.jsonl`. The
  reference is SHA-256 393ccc50... over its CRLF bytes, which equals the local LF copy with CRLF restored.
- A v2 prompt carries a "Required behavior" line that no published prompt has. It cannot newly equal a published prompt.
- The local CPU build of the three declared seeds replaced 0 variants, and 0 of the 152 judged skeletons per seed are in
  the published set.

No training data is touched. Held-out content is not printed here.

## Arms

| Arm | Model | Revision | Served |
| --- | --- | --- | --- |
| base | `unsloth/gpt-oss-20b-BF16` | `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` | full model, no LoRA |
| merged | `gudman1/patchproof-gptoss20b-sft600-merged` | `3efb2bd29265f4ad6fa6a1e0579c102397f5aa20` | full model, no LoRA |

- Both arms use the same server profile (identical vLLM line apart from model and revision) and the same evaluator
  archive (`ccb7b10a48f800d411dc8f0da5f44461b67b5d27de96775f1114b3066a2f9fb8`).
- Both use the same eval contract (`9ac183ac...`, enforced by `--require_contract_sha256`) and the same base contract
  tokenizer snapshot.
- Each arm runs as one H200 session.

## Seeds and items

- Seeds: 20270211, 20270212, 20270213.
- `git log --all -S<seed>` over every branch of the shared repository finds nothing for any of the three. A text search
  of `halo-private` (including `competition/infra/runs`), `wt-final` and `backups` finds them only in this change.
- They also appear in Astra's unlaunched declared-input plan (`wt-astra`, `codex-runs/astra-topspot`), which has no run
  output for them: `wt-astra/competition/infra/runs` holds only SFT and merge runs.

Per seed there are 152 items: 35 each of crypto_ecb, insecure_deserialization, path_traversal and ssrf, plus 12
pq_dsa_ecdsa, one sample each. The CPU build at this commit (WSL, `build_fresh_subset`, the code each cell runs) planned
162, validated 162 and dropped, retried and replaced 0 per seed. The declared items, checked by the analysis, are:

| Seed | dataset_sha256 (task_id + vulnerable source) |
| --- | --- |
| 20270211 | `dc7c7a926720be618635f1bfef9fee199a98aaed735cc9d688dab5dccf6a7315` |
| 20270212 | `dbc1f62e5775fbcd9bfe1d92596bb7a7190251bd00af14e8dbfe64ae9451868d` |
| 20270213 | `85ca1e09344e2e30bc46d6717b458cf0eb0a48b497dd1ff122bfac11835619c4` |

## Analysis (`benchmark_v2_analysis.py`, fixed now)

- **Primary test.** Pooled ExploitFix@1 over the 3 × 140 repair items, merged against base. Items are paired by (seed,
  task) on identical items, and the test is an exact two-sided sign test with ties dropped, at alpha 0.05. The outcome is
  "merged higher", "base higher" or "no significant difference".
- **PQ-Ready@1** (3 × 12 items) is reported separately with the same test. It is not part of the primary test.
- **Tables:** per seed (base and merged solved, wins/losses/ties, for both metrics); per family pooled over seeds; and
  the observed counts of every cell.
- **Skeleton-clustered view.** For every family, items are grouped by `overlap_report.skeleton_hash` of the vulnerable
  source, and for each skeleton the table gives items, base solved and merged solved. Skeletons are counted where merged
  is higher, where base is higher and where they tie, with a sign test across skeletons.
  - crypto_ecb and pq_dsa_ecdsa get no item-level p-value, only this view.
  - The primary test still pools crypto_ecb items as the brief fixes it. As a declared sensitivity check (not the
    primary test), the same sign test is also reported on the three families other than crypto_ecb and pq_dsa_ecdsa.
- **INCOMPLETE rule.** The result is INCOMPLETE, with no test reported, if any of the six cells is missing or fails any
  of these checks:
  - status `complete`, 152 scored items and one episode per item;
  - 0 generation errors, 0 deadline cuts and 0 sandbox faults;
  - not uncapped;
  - the declared model, contract, seed and `benchmark_version` 2;
  - the declared `dataset_sha256` for its seed;
  - the same items as the other arm.

  The observed counts are still written.
- **Reporting rule.** Whatever the outcome, the result is published as computed. There are no reruns to chase
  significance and no change to items, seeds or analysis after the first result. An infrastructure failure is reported
  as INCOMPLETE, not silently retried.

Command after both sessions:

```
python -m competition.patchproof.benchmark_v2_analysis \
  --base competition/infra/runs/<base session>/eval_sweep \
  --merged competition/infra/runs/<merged session>/eval_sweep --output benchmark-v2-result.json
```

## Launch and budget

The owner approved a cap of $70. Each arm runs one session, and the two may run at the same time.

- **Guard per arm:** `--timeout-seconds 7200 --max-usd 18`.
- **Planning figures:** the launcher plans at $6.832/h. Its ceiling is $17.76 (9,330 s) and its expected cost is $7.97
  (4,200 s: 1,500 s setup plus 3 × 900 s).
- **Billed cost:** Modal has billed about 1.6 times the planning figure, about $11.2 per wall-hour.
  - Expected: about $13 per arm, $26 for both.
  - Worst case: each session is stopped at 7,200 s, about $22.5 per arm and $45 for both. That is under the $70 cap.

## SHA-256 manifest (blobs at 68906fa5, LF)

| File | SHA-256 |
| --- | --- |
| competition/patchproof/eval_patchproof.py | `11245a873616992a36978c33bc0d97dabed0e70c8ed10c9f8955d2c6c44330d3` |
| competition/patchproof/generator.py | `869af73091c50355812e88ce16be3f748cda062f6fa31a04fa8fea58e44bb85f` |
| competition/patchproof/generate.py | `6a05b0088c62c4daa24016855d8bf0778056595313f40ac70ecff44dc9887b55` |
| competition/patchproof/tasks.py | `e8767fd2c8ecb099997fa5f8c2f96274ffd0196abc9148388e1187ad1ee02a1e` |
| competition/patchproof/grader.py | `12f4970ca792b67a29433d4123b57b1cb565f0a5e9aa6b54135a5a11a460602b` |
| competition/patchproof/overlap_report.py | `c95f83a4b7b9256e181f17f3b9fbeaf3468fa4759b9bda1160125be11385a4c7` |
| competition/patchproof/split.py | `8923e29cafa7c4695cce137f791c2d86c3fccde9b44ba1e1045817b3ca9cda89` |
| competition/patchproof/public_exports.py | `3849eeac10efe53789d4adf9cfd056daedd2997d7ccd343cd5b8697364c58577` |
| competition/patchproof/eval_statistics.py | `b7e8ae478adab2c681dfccad2a8933eb893504e867045217f1d3679373af84a8` |
| competition/patchproof/fresh_statistics.py | `9aa8a8715cff3d3eaff36f666cb8e81a8124f1c7bdffc2c6ff1790ec83289187` |
| competition/patchproof/benchmark_v2_analysis.py | `d084b4f774caa925080d04cac8d168e4524774513f3d9e6ff8105097042825d5` |
| competition/patchproof/serving.py | `75ff956b8054e792b75df6622af40a23a9a8fb205e4c787b2e64a6ae7e7712b6` |
| competition/patchproof/sandbox_policy.py | `59daa6df46f8e0842ed534bcddc3c436f050cb8268b59cc44531ed5ae18438e8` |
| competition/patchproof/datasets.py | `02d36c86a26013631c2d28f421c488422a15442cd825352c577a823a87e17570` |
| competition/patchproof/data/datasets.json | `ad9829c27037a5642a02665726fcd84de413e138e18c15e8c5a564a462c26109` |
| competition/patchproof/configs/eval-contract-gptoss-20b.yaml | `9ac183acd7ba1d6e58e9835602eb6f3f9607d57cb8f12e5855626449c062199b` |
| competition/infra/h200_session.py | `3541ace501e59fef0389d0bc2f2f5d8da75ca723a80ec36cefe0a3c49b95e50f` |
| competition/infra/h200_workload.py | `b7c5290986905087b3d3d8f262b1b9a45982e6045ff5e865bdc9e16d0cecdeb8` |
| competition/infra/run_eval.py | `b6906c7258cbd93533c4d2f16ec07f0451c77403efb2936ce1f46d222fd74089` |
| competition/infra/launcher_runtime.py | `9ceb58819e1e5d2c21fac12bc4b03bf145d8aa25bc98b6d11c08a83ab12cae86` |
| competition/infra/eval_runtime.py | `10a4605e12412ea4486da19925964e235153d9e4bb8f11f5c869598b38ddb290` |

The $0 dry-run plans (`--ref 68906fa5`, `source_errors: []`) are not committed; they are in `codex-runs/v2/`:

| File | SHA-256 |
| --- | --- |
| dry-run-base.json | `28db54a4d85052a0d8e60ab64b632a2877febd1e423c989e7a993cb10f35d848` |
| dry-run-merged.json | `491c824a9846685fb0e4ba90c57fadf403ac9c07e251400334b0741b51ed31ad` |

## Amendment before any result (Sat 12 Dec, about 19:20 WAT)

An independent review of the build found the gaps below. This amendment was written before any session launched and before
any model was scored on a v2 item. The code each session runs is unchanged:

- The launch ref is still `68906fa5786eac929eff0e3b6a634e200c5822a3`, and its archive is still `ccb7b10a...`.
- The declared items and digests are unchanged.
- Both $0 dry-run plans, re-run from the fix commit with `--ref 68906fa5`, are byte-identical to the declared
  `28db54a4...` and `491c824a...`.

The fixes are in commit `15bfd44d450cc556e86d70f0d42d4bbc0b2655f4`. Run the analysis from that commit or later.

- **The analysis now also checks the launch.** The dataset digest covers only task_id and vulnerable source. Those are
  the same in v1 and v2 for crypto_ecb, path_traversal and insecure_deserialization, so the digest alone does not pin
  the hidden tests, reference fixes or prompts. Each arm's `session.json` sits beside its `eval_sweep` folder. It must
  have:
  - `source_sha` equal to `68906fa5786eac929eff0e3b6a634e200c5822a3`;
  - a `benchmark_v2` block naming that arm, its model and pinned revision, the three seeds, archive
    `ccb7b10a48f800d411dc8f0da5f44461b67b5d27de96775f1114b3066a2f9fb8` and contract `9ac183ac...`.

  A missing or different session is a problem, so the result is INCOMPLETE. This is added to the INCOMPLETE rule above.
- **Only the benchmark profile may launch from `final`.** Preflight accepts an ancestor of `final` only for
  `--benchmark-arm`. Every other paid profile again needs a ref on `patchproof-env`.
- **The submitted run.command pins `--benchmark 1`.** `submission.yaml` section 3 still reports v1 numbers, so its
  `run.command` must reproduce v1 until the v2 result replaces them. `finetune.eval_command` keeps the v2 default. The
  submission documents are updated after the result, whatever it is.
- **The ssrf trade-off, declared.** v2 adds the CGNAT host by drawing 2 of the other 5 internal ranges, where v1 drew 3
  of 6. So the chance that an item covers each of 10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16 and 169.254.169.254 falls
  from 0.5 to 0.4. Loopback stays in the fixed sweep. The items are not re-drawn, because that would change the declared
  digests.
- **Validation replacement, declared.** Each session rebuilds and re-validates its items in its own container. If a
  validation flake survives the one re-validation and a spare replaces an item, that seed's `dataset_sha256` differs
  from the declared one. The result is then reported as INCOMPLETE, with the observed counts and no rerun. The local CPU
  build replaced 0 items on all three seeds.
- **The public receipt.** The results Space's `build_package.project_v2_analysis` turns this analysis output into its
  `benchmark-v2.json` receipt. A COMPLETE and an INCOMPLETE analysis of the end-to-end test cells both pass its
  `validate_v2_receipt`, so no hand-written receipt is needed.

Manifest changes (blobs at `15bfd44d`, LF; every other file in the manifest above is unchanged):

| File | SHA-256 |
| --- | --- |
| competition/patchproof/benchmark_v2_analysis.py | `e0d23624c3d7ca26e8177bdcc9ca6421b7b8691a554cf3eee44f38bfc62ebb7f` |
| competition/infra/h200_session.py | `3572eb62fc92eebfe2fdcf6b6caefc2fd0139c851179a2b95a4754055ecb6e16` |
