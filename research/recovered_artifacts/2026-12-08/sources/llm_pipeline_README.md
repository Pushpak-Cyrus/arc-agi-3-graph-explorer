# LLM heuristic generation and replay testing

`tools/llm_heuristic.py` reads exactly `research/goal_data/text/<game>_L1.txt`.
It asserts the filename/level before reading; it does not load L2/L3 text or
structured winning-state records. The hosted backend reads `LLM_API_KEY` from the
process environment only. The local backend uses the existing Ollama-compatible
hook endpoint settings (`CYRUS_LOCAL_LLM_URL`, `CYRUS_LOCAL_LLM_MODEL`) and
requires loopback HTTP. Both request temperature zero. The local backend disables
optional model thinking for structured generation; any thinking field or tagged
thinking text returned anyway is stripped before parsing and recorded in the run log.

Responses are cached by SHA-256 of the full prompt in `research/llm_cache/`.
Prompts, raw responses, model names, token counts, status, and cache information
are appended to `research/llm_runs/runs.jsonl`. The key and authorization header
are never logged. Generated `h_<game>.py` files are written only after JSON,
AST/import, signature, and restricted-subprocess checks pass.
The request log includes each unmodified model content response, any separate
thinking field, token counts, and whether thinking was stripped.

```powershell
$env:LLM_API_KEY = "..."
python tools\llm_heuristic.py --dry-run
python tools\llm_heuristic.py --backend hosted
python tools\llm_heuristic.py --backend local
python tools\llm_heuristic.py --backend local --force --candidate-dir research\goal_eval\candidates_llm_local
python tools\llm_heuristic.py --import-response tu93 response.txt --model-name "model-name"
python research\goal_eval\evaluate.py --candidate-dir research\goal_eval\candidates_llm --output research\goal_eval\results_llm.jsonl
```

Dry-run prompts are written to `research/llm_prompts/<game>.txt`, with no model
request. Manual imports accept a `Goal: ...` line followed by one Python code
block (or the generation JSON response); the extracted function is tested in the
restricted subprocess against every object list in that game's exported L1
graph with a five-second process limit. Valid candidates are saved under
`research/goal_eval/candidates_llm/`; invalid code is logged and not rewritten.

The evaluator includes graph correlation/search results and heuristic checks:
whether a captured winning node attains the graph minimum, the non-rising share
along the shortest captured winning path, and population variance across states.
The path check uses the shortest winning path reconstructed from exported graph
edges; it is not necessarily the originally saved action trace.

`tools/heuristic_replay_test.py` explores a live environment instance, without
cloning state. Every branch is restored by one RESET followed by earlier-level
setup (uncounted) and target-level prefix replay (counted). The first root action
does not reset. `--max-actions` bounds counted target-level actions, including
resets and replay. Candidate evaluation uses the same restricted subprocess as
the graph evaluator.

```powershell
python tools\heuristic_replay_test.py --game tu93 --levels 1,2,3 --max-actions 30000
```

For tu93 L3, setup uses the 10-action oracle L2 solution saved in
`research/goal_data/winning_states.jsonl`, rather than the 1,802-action agent
trajectory.

No LLM output is implied by missing candidate files; the replay tool records
`skipped_no_candidate` for that mode and can still run its seeded random
baseline. Historical flag-off figures are included in replay results when a
matching saved run exists.
