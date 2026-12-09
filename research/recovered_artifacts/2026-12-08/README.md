# Recovered LLM and mushroom-body artifacts

Recovered on 2026-12-08 from unreachable Git objects in the CYRUS repository. No existing source file was overwritten. The Git blob IDs and SHA-256 checksums are recorded in `manifest.json`.

## LLM heuristic run

- Recovered script: `sources/tools_llm_heuristic.py` (original blob `98bb58f8346e1f0e224127daf8560b27701a3a7a`).
- Recovered pipeline note: `sources/llm_pipeline_README.md`.
- Full raw request log: `llm/runs_all.jsonl` (25 rows, including backend-unavailable attempts, prompts, model names, statuses, and raw responses).
- Convenient per-game prompt and latest non-backend-unavailable response: `llm/prompts/` and `llm/responses/`.
- Aggregated candidate summary: `llm/summary.json`.
- Summary lists model `qwen3.5:4b`. It reports 1 generated candidate(s) and 8 invalid-code results across 9 games. The recorded run log contains 25 rows because it preserves retries and unavailable-backend attempts.
- The local pipeline's default is qwen3.5:4b; the actual archived evaluation rows also name qwen3.5:4b. This ties the 1-of-9 heuristic evaluation to 4B, not the later interactive 9B use.

## Mushroom-body evaluation

- Recovered source: `sources/tools_mb_predictor.py` (original blob `83676ae2145902b4497a94bb8e71cef696c1e666`).
- Recovered aggregate output: `mushroom_body/results.json`; report: `mushroom_body/README.md`; per-game table reconstructed from the result JSON: `mushroom_body/per_game.csv`.
- Configuration in source/results: seed 20261124, 4000 units, 6 connections per unit, 200 active units, learning rate 0.05. Minimum judgeability: 20 actions and 5 examples per class.
- The output supports 7 wins of 14 judgeable games against last-signature and 5 of 14 against online logistic regression, using strictly higher balanced accuracy.
- Original source traces remain at `research/system2/2026-11-07/paired/flag_off/20261107T182317Z`. The per-action `action_records.jsonl` mentioned by the source's report was not found among recovered Git objects or at its expected output path, so that raw derived dataset is not included here.

## Limits

These files were found as dangling/unreachable Git objects, not through a commit or a named branch. The object contents are exact; the original path association is inferred from the embedded documentation and content. No 9B prompt/run is present in this recovered evaluation log. The exact historical source commit for these artifacts is not established by the dangling objects.
