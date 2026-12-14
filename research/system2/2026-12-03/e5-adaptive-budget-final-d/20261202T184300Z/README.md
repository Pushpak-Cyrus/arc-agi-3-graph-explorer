# System 1 frontier acceptance run

- Created UTC: 2026-12-02T19:38:53.415411+00:00
- Seed: 0
- Budgets: (5000,)
- Git commit: edd9495ad0f6289ff24239229611718417a7ce26
- System 2 takeover, learned ranking, relational planner, and local LLM: off.
- Fresh memory per game; RESET actions count toward budget and scorecard.
- `CYRUS_FRONTIER_MODE=1` uses multi-action attempts and resets only at a local dead end or the per-attempt cap.
- E5 adaptive budget: True; when enabled, the cap is estimated from the first three shrinking edge-bar observations and defaults to 50 when undetected.
- Command: `python scripts/reachability_system1.py --games sk48,sp80,su15,tr87,tu93,vc33,wa30 --budgets 5000`
- Acceptance fixed before evaluation: first-level completion within 50% of historical actions (cd82 <=862, sp80 <=714, tu93 <=1751).
- Full data: `runs.csv`, `runs.jsonl`, `summary.json`; complete action traces are under each `fresh_memory/` directory.
