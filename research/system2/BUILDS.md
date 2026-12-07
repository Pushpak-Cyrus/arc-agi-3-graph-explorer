# CYRUS Builds and Runs Ledger

This ledger records identifiable implementation milestones and saved evaluation/probe runs in the repository. Dates in run IDs are UTC. Files without a timestamped run directory are listed by their artifact filename. Old experimental logs often do not preserve a source commit; no commit is inferred where one was not recorded.

## Build and evaluation history

| Build / date | Run IDs or artifacts | Change and observed outcome |
|---|---|---|
| Stage 0 baseline — 2026-10-06 | `research/baselines/2026-10-06_stage0.md`; source HEAD recorded there as `eeb1535404f321d280a8f9194bbc1d7aca5f05fc` | Preserved baseline snapshot. Existing 25-game run recorded 1 level and 0.190476 aggregate scorecard. |
| System 2 integration — 2026-10-21 to 2026-10-22 | `all_games_outcome_policy_2026-10-21.txt`; `all_games_system2_2026-10-22.txt`; `all_games_system2_disabled_2026-10-22.txt`; `research/system2/evaluation_2026-10-22.md` | Added System 2 takeover / prediction logs. 25-game, 200-action comparisons still showed one r11l level and 0.190476 scorecard; not a controlled improvement. |
| Early action/context experiments — 2026-10-22 to 2026-10-25 | `all_games_learning_check_2026-10-22.txt/.jsonl`; `all_games_observation_feedback_2026-10-22.txt`; `all_games_learned_ranking_2026-10-22.txt`; `all_games_persistent_learning_2026-10-22.txt`; `all_games_relational_learning_2026-10-22.txt`; `all_games_relational_planner_2026-10-22.txt/.jsonl`; `all_games_click_selection_fix_2026-10-23.txt`; `all_games_palette_generalization_2026-10-23.txt`; `all_games_provisional_goal_guidance_2026-10-23.txt`; `all_games_context_effects_2026-10-25.txt`; `all_games_contextual_clicks_2026-10-25.txt`; `all_games_object_context_2026-10-25.txt`; `all_games_scene_context_2026-10-25.txt` | Successive System 1/System 2 ranking, context, goal-guidance, and click-selection experiments. Evidence repeatedly showed sparse confirmed progress and high action costs; these were exploratory, not independent baselines. |
| r11l-specific research and prototypes — 2026-10-21 to 2026-10-23 | `r11l_outcome_policy_2026-10-21.txt/.jsonl`; `r11l_learning_check_2026-10-22.txt/.jsonl`; `r11l_displacement_ids_1to5_2026-10-22.txt` and prediction/experiment JSONL; `r11l_relational_planner_2026-10-22.txt/.jsonl`; `r11l_failed_destination_2026-10-23.txt`; `r11l_bbox_center_2026-10-23.txt`; `r11l_bounded_route_2026-10-23.txt`; `r11l_click_selection_fix_2026-10-23.txt`; `r11l_relational_debug_2026-10-23.txt`; `r11l_replan_after_move_2026-10-23.txt`; `r11l_route_diagnostic_2026-10-23.txt`; `r11l_route_relaxation_2026-10-23.txt`; `r11l_waypoint_replan_2026-10-23.txt`; `r11l_stage2.jsonl`; `r11l_stage2_levelscope.jsonl`; `r11l_stage3.jsonl`; `r11l_stage3_ranked.jsonl`; `r11l_stage3_recheck.jsonl` | Produced working family-specific analyses/solvers. Kept as specialty evidence; excluded from general-agent headline runs. The 4.7619% score in the October 23 failed-destination artifact belongs to that distinct run. |
| Other focused experiments — 2026-10-23 to 2026-10-25 | `bp35_goal_guidance_speed_2026-10-23.txt`; `ls20_provisional_goal_guidance_2026-10-23.txt`; `ar25_system2_off_2026-10-25.txt`; `tr87_object_context_2026-10-25.txt`; `tr87_object_context_retry_2026-10-25.txt` | Single-game diagnostics and speed/context trials. No per-game behavior from these experiments was included in the frozen Phase 1c policy. |
| Cover/touch probe series — 2026-10-29 | `cover_touch_goal_probe_2026-10-29/{20261029T152522Z,20261029T152641Z,20261029T152757Z,20261029T152927Z}` | Probed generic cover/touch hypotheses and logged results; no goal-inference policy was used in Phase 1c. |
| Seed matrix — 2026-10-29 | `seed_matrix_2026-10-29/{20261029T073134Z,20261029T073156Z,20261029T073303Z,20261029T073315Z,20261029T073431Z}` | Multi-seed / condition matrix. Later audit found the seeds did not provide independent layouts; these are not treated as 5 independent layout trials. |
| Clean evaluation — 2026-10-30 to 2026-10-31 | `clean_evaluation_2026-10-30/{20261030T061510Z,20261030T061632Z,20261031T060224Z,20261031T061019Z,20261031T062047Z}` | Clean System 2/ablation evaluations. The 100-run matrix produced zero completed levels in every condition; several conditions were inactive. |
| Oracle development search — 2026-10-31 | `oracle_dev_2026-10-30/{20261031T055535Z,20261031T080059Z,20261031T080138Z,20261031T081956Z}` | Offline bounded oracle work, isolated under `tools/`. Oracle is not imported by the agent or used in evaluation. |
| Phase 0 diagnostics — 2026-10-31 | `research/system2/2026-10-31/phase0/` (`winning_trace_replay`, `diagnostic_a_action_inventory`, `diagnostic_b_state_space`, `oracle_validation`) | Winning-trace replay, action inventory, state-space growth, and oracle validation. |
| System 1 reachability revisions — 2026-10-30 to 2026-11-01 | `reachability_system1_2026-10-30/{20261030T092652Z,20261030T092706Z,20261030T092714Z,20261031T082638Z,20261101T170947Z,20261101T180224Z,20261101T180356Z,20261101T181031Z,20261101T181236Z,20261101T182436Z,20261101T182532Z,20261101T182703Z,20261101T183155Z,20261101T183431Z}` | System 1 reachability, termination, and reset/replay iterations. Final pre-Phase-1b run showed RESET/replay loops and motivated the systematic Phase 1b/1c changes. |
| Phase 1 report — 2026-11-01 and 2026-11-02 | `research/system2/2026-11-01/phase1/`; `research/system2/2026-11-02/phase1/` | Phase 1 prototype and diagnostics documented; no distinct timestamped run ID retained in these report folders. |
| Phase 1b acceptance — 2026-11-01 | `research/system2/2026-11-02/phase1b/20261101T185318Z` | 4-game, 5,000-action System 1 acceptance. No levels in cd82/sp80/tu93/ls20; old exhausted-root behavior produced zero-length attempts. Fixed thresholds failed. |
| Phase 2 all-game baseline — 2026-11-01 | `research/system2/2026-11-02/phase2/20261101T185937Z`; code commit recorded as `eeb1535404f321d280a8f9194bbc1d7aca5f05fc` | 25 games, 5,000-action cap, seed 0. Three final levels; four peak observations including vc33’s transient 1; reported mean scorecard 0.055558%. |
| Phase 1c failed runner attempt — 2026-11-02 | `phase1c/acceptance/20261102T065556Z` | Excluded: relative-path serialization error after game execution. |
| Phase 1c pre-final acceptance attempt — 2026-11-02 | `phase1c/acceptance/20261102T065741Z` | Excluded: captured the incomplete reset/replay guard; cd82 ran 5,000 actions with 2,341 resets, so this was not the frozen build result. |
| Phase 1c final acceptance — 2026-11-02 | `phase1c/acceptance_final/20261102T070046Z` | Frozen code commit `db03b91c464b23d25f5bbf1dc215f1d5b5b48267`. Four requested games, fresh memory, 5,000-action cap. sp80 reached Level 1 at 4,187; cd82/tu93/ls20 did not. All fixed thresholds failed. |
| Phase 1c interrupted 25-game attempt — 2026-11-02 | `phase1c/all25/20261102T070805Z` | Excluded: stopped during cn04 after completed ar25, bp35, and cd82 records; those rows are not used in the final table. |
| Phase 1c final 25-game matrix — 2026-11-02 | `phase1c/all25_g1/20261102T160709Z` through `phase1c/all25_g5/20261102T160709Z` | Frozen commit `db03b91c464b23d25f5bbf1dc215f1d5b5b48267`; five disjoint batches, all 25 unique games, fresh memory per game, seed 0, up to 5,000 actions. Combined outputs: `phase1c/all25_combined.csv`, `all25_combined.json`, and `phase1c/REPORT.md`. Five final levels, mean official local scorecard 0.003169%; zero trace-derived zero-length frontier attempts. |

## Frozen Phase 1c source commit

`db03b91c464b23d25f5bbf1dc215f1d5b5b48267` — **Fix Phase 1c frontier replay control**. Source files were not modified after this commit. Documentation and result aggregation were written after evaluation without changing the frozen code.
## Final paired build and evaluation — 2026-11-06

- **Frozen code commit:** `5a70a692278e11b90afc836430c934ae1263f3b1`, tagged `cyrus-final-2026-11-06`.
- **Runs:** `research/system2/2026-11-06/final/phase_final_{off,on}_g1..g5/20261106T062429Z`; five disjoint game groups in each condition.
- **Change:** reset-control fix plus optional `CYRUS_SEARCH_ORDER=1` depth schedule/widening. No goal inference or planner. System 2 takeover, learned ranking, relational planner, and local LLM off in both settings.
- **Protocol:** same commit for all 50 runs; seed 0, one cached layout per game, fresh memory per game, 5,000-action cap including RESETs.
- **Results:** flag off = 5 levels and mean official scorecard 0.055630%; flag on = 5 levels and 0.003169%. No run raised an exception; zero-length frontier attempts were 0/50. The dev set had no level advances. Acceptance thresholds failed: cd82 0, sp80 only on at 4,187 actions (threshold 714), tu93 0; ls20 0 in both conditions.
- **Artifacts:** `research/system2/2026-11-06/final/FINAL_REPORT.md`, `all25_comparison.csv`, `all25_comparison.json`, `condition_summary.csv`, and `paper_citation_manifest.csv` plus per-game traces and batch records under the run folders.
- **Freeze:** the agent source remains the tagged commit above. Post-run changes only document/aggregate results.

## CYRUS E5 close-out — 2026-12-07

| Reported result | Source commit | Tag | Provenance |
|---|---|---|---|
| Final flag-off baseline: 5 levels, mean scorecard 0.0556303% | `edd9495` (`cyrus-baseline-2026-11-08^{}`); reference state captured from the recorded `c5fe794` source plus its uncommitted changes | `cyrus-baseline-2026-11-08` | Baseline run artifacts and reference-state notes. The run did not record a commit hash; the tag freezes the documented source state. |
| Flag-on search-order comparison: 5 levels, mean scorecard 0.003169% | `5a70a692278e11b90afc836430c934ae1263f3b1` | `cyrus-final-2026-11-06` | Frozen paired evaluation in the 2026-11-06 run ledger. |
| Separate 2026-11-07 flag-on paired artifacts | Not recorded in `runs.jsonl` | None | `research/system2/2026-11-07/paired/flag_on/20261107T191917Z`; do not infer its source from the current branch tip. |
| E5 as run: estimator fell back to 50; 5 levels, 3 within 200 actions | `8a53551a44a6443e12f68d16e4e7bd1de78f9341` | `e5-asrun-null` | The requested as-run snapshot, committed before detector correction. |
| E5 detector manipulation check: 10/15 within 10%; required 12/15; E5b not run | `4eacca4553f29862b42f82ba6a048470880ccbac` | `e5-detector-fail` | Detector-only fix and regression test; the gate failed, so no E5b evaluation was performed. |
| Part C replay divergence diagnostics (six games) | Not embedded in the diagnostic artifact; the contemporaneous configuration was `cyrus-v3/predictive-explorer` | None | `research/system2/2026-12-02/v3-replay-diagnostic/20261202T181018Z/replay_diagnostic_summary.json`. The run artifact stores hashes and divergence data, not a source revision; no commit is asserted here. |

The baseline tag points to the committed snapshot of the source state described in the original run notes; it does not retroactively add a commit hash to the run artifact. The 2026-11-07 paired flag-on and Part C artifacts likewise do not contain source revision metadata. Those provenance gaps remain explicit rather than assigning a potentially incorrect commit.

### Close-out repository hygiene

- The final branch for this close-out is `cyrus-v3/e5-adaptive-budget`; it is not merged into `main`.
- The optional local LLM advisor source is preserved at `research/archive/llm/local_llm_advisor.py` and is no longer imported or wired into the agent. This removes only the opt-in `CYRUS_LOCAL_LLM_ENABLED` path; the recorded evaluations used it disabled.
- October root-level experiment logs are archived under `research/archive/2026-10/`. The `/*.jsonl` ignore pattern is root-only; JSONL research artifacts below `research/` remain trackable.
- `agent/my_agent.py` is committed and present in the pushed `origin/main` history.
- `vendor/ARC-AGI-3-Agents` is vendored as plain files from local snapshot `163c65d64d0792d936605ac8d09fd65e86149eda`, based on upstream `4743e7d0aaae0ded0d98a89a7e282e63564cd58b` plus one local commit. The resulting framework files are included in this repository rather than relying on a nested Git checkout.
