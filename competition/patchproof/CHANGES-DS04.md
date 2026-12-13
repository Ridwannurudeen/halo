# DS-04 changed files (PatchProof rerun fixes)

> Historical development note. See [the reproduction path](README.md) and [measured evidence](EVIDENCE.md) for the release.

Modified:

- `competition/patchproof/eval_patchproof.py` — self-managed vLLM server (--model/--adapter/--base_url),
  `--fresh_seed N`, grader-backend auto-resolution, wall-time estimate in the docstring.
- `competition/patchproof/grader.py` — added `resolve_grader_backend` (bubblewrap when `bwrap` present, else unsafe-local).
- `competition/patchproof/split.py` — added `sealed_family_plan`; diversification now applies to train families only.
- `competition/patchproof/generate.py` — added `build_fresh_sealed_dataset`; `--rewrite-source` flag; sealed_family_plan import.
- `competition/patchproof/diversify.py` — Nebius Token Factory endpoint, default nebius model `zai-org/GLM-5.4`,
  deep source rewrite (`rewrite_source`), robust JSON extraction (`_pick_json`).
- `competition/patchproof/tests/test_grader.py` — added `resolve_grader_backend` test.
- `competition/patchproof/STATUS.md` — updated (what changed, counts, smoke pass rate + cost, open problems).

Added:

- `competition/patchproof/serving.py` — vLLM compose lifecycle (env, /health poll, up/down), pure stdlib.
- `competition/patchproof/prepare_sft.py` — teacher trajectories -> SFT conversational rows, hidden-grader filtered.
- `competition/patchproof/teacher_smoke.py` — bounded teacher smoke (play, grade, pass rate + cost).
- `competition/patchproof/tests/test_serving.py` — compose env, served-model plan, /health poll, up/down commands.
- `competition/patchproof/tests/test_fresh_seed.py` — sealed plan, fresh-seed determinism/LLM-freedom, train-only diversification.
- `competition/patchproof/tests/test_prepare_sft.py` — task-id extraction, reasoning strip, hidden-grader filter.
- `competition/patchproof/tests/test_diversify.py` — JSON extraction, behavior-preserving rewrite, malformed-reply fallback.
- `competition/patchproof/CHANGES-DS04.md` — this file.

Not touched: `halo/`, `scripts/`, the `competition/submission.yaml`/`SUBMISSION.md` manifests, and the configs in
`competition/patchproof/configs/`. No git operations were run; the owner reviews and commits.
