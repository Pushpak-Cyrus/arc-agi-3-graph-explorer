# System 1 frontier acceptance run

- Created UTC: 2026-12-02T17:58:04.579968+00:00
- Seed: 0
- Budgets: (5000,)
- Git commit: a8cb7127442b77e2517427241fb912f9a2b7cebc
- System 2 takeover, learned ranking, and relational planner: off.
- Fresh memory per game; RESET actions count toward budget and scorecard.
- `CYRUS_FRONTIER_MODE=1` uses multi-action attempts and resets only at a local dead end or the per-attempt cap.
- Command: `python scripts/reachability_system1.py --games tu93 --budgets 5000`
- Acceptance fixed before evaluation: first-level completion within 50% of historical actions (cd82 <=862, sp80 <=714, tu93 <=1751).
- Full data: `runs.csv`, `runs.jsonl`, `summary.json`; complete action traces are under each `fresh_memory/` directory.
