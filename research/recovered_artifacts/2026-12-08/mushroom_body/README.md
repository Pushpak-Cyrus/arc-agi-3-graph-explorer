# Offline mushroom-body frame-change predictor

## Facts

- Evaluated 115916 saved actions from 25 games in original per-game trace order; 26929 (23.2%) were status-masked no-ops.
- The mushroom-body model beat the last-signature baseline in 7 of 14 judgeable games, and online logistic regression in 5 of 14 judgeable games (strictly higher balanced accuracy).
- Too few examples to judge: bp35, ft09, lf52, r11l, re86, s5i5, sp80, tn36, tr87, tu93, vc33.
- Replayed transitions matched saved experiment-log state hashes for 115461 actions; 115463 experiment-log rows were read.

## Per-game results

| Game | Actions | No-op share | MB BA / first-seen BA / AUC | Last signature BA / first-seen BA / AUC | Exact match BA / first-seen BA / AUC | Logistic BA / first-seen BA / AUC | Assessment |
|---|---:|---:|---|---|---|---|---|
| ar25 | 5000 | 77.5% | 0.998 / 0.926 / 1.000 | 0.971 / 0.500 / 0.997 | 0.500 / 0.500 / 0.601 | 0.993 / 0.850 / 1.000 | adequate |
| bp35 | 5000 | 0.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| cd82 | 5000 | 30.9% | 0.401 / 0.391 / 0.376 | 0.511 / 0.500 / 0.514 | 0.500 / 0.500 / 0.520 | 0.460 / 0.464 / 0.467 | adequate |
| cn04 | 5000 | 32.4% | 0.647 / 0.662 / 0.785 | 0.691 / 0.500 / 0.696 | 0.500 / 0.500 / 0.518 | 0.687 / 0.635 / 0.807 | adequate |
| dc22 | 5000 | 44.2% | 0.469 / 0.402 / 0.487 | 0.593 / 0.500 / 0.596 | 0.500 / 0.500 / 0.525 | 0.488 / 0.524 / 0.563 | adequate |
| ft09 | 37 | 100.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| g50t | 5000 | 7.9% | 0.496 / 0.250 / 0.661 | 0.560 / 0.500 / 0.562 | 0.500 / 0.500 / 0.769 | 0.499 / 0.250 / 0.723 | adequate |
| ka59 | 5000 | 28.5% | 0.427 / 0.449 / 0.454 | 0.506 / 0.500 / 0.506 | 0.500 / 0.500 / 0.520 | 0.468 / 0.456 / 0.563 | adequate |
| lf52 | 5000 | 0.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| lp85 | 5000 | 79.7% | 0.995 / 0.818 / 1.000 | 0.986 / 0.500 / 0.999 | 0.500 / 0.500 / 0.584 | 0.987 / 0.823 / 1.000 | adequate |
| ls20 | 5000 | 0.6% | 0.827 / n/a / 0.948 | 0.913 / n/a / 0.913 | 0.500 / n/a / 0.552 | 0.500 / n/a / 0.865 | adequate |
| m0r0 | 5000 | 46.4% | 0.490 / 0.455 / 0.515 | 0.592 / 0.500 / 0.599 | 0.500 / 0.500 / 0.553 | 0.520 / 0.499 / 0.572 | adequate |
| r11l | 5000 | 0.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| re86 | 5000 | 0.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| s5i5 | 5000 | 0.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| sb26 | 5000 | 64.5% | 0.962 / 0.840 / 0.993 | 0.864 / 0.500 / 0.871 | 0.501 / 0.500 / 0.573 | 0.965 / 0.854 / 0.994 | adequate |
| sc25 | 879 | 70.4% | 0.943 / 0.744 / 0.973 | 0.916 / 0.500 / 0.959 | 0.502 / 0.500 / 0.510 | 0.946 / 0.708 / 0.981 | adequate |
| sk48 | 5000 | 74.5% | 0.974 / 0.912 / 0.995 | 0.959 / 0.500 / 0.972 | 0.500 / 0.500 / 0.783 | 0.986 / 0.824 / 0.995 | adequate |
| sp80 | 5000 | 0.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| su15 | 5000 | 26.9% | 0.981 / 0.883 / 0.998 | 0.972 / 0.500 / 0.988 | 0.500 / 0.500 / 0.537 | 0.977 / 0.875 / 0.999 | adequate |
| tn36 | 5000 | 0.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| tr87 | 5000 | 0.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| tu93 | 5000 | 0.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| vc33 | 5000 | 0.0% | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | n/a / n/a / n/a | too few to judge |
| wa30 | 5000 | 11.5% | 0.789 / n/a / 0.882 | 0.786 / n/a / 0.786 | 0.500 / n/a / 0.547 | 0.772 / n/a / 0.951 | adequate |

Balanced accuracy and AUC are null when an evaluation subset contains only one outcome class. “First-seen BA” evaluates only the first occurrence of each action signature in that game's trace. A game is marked too small to judge unless it has at least 20 evaluated actions and at least 5 changed and 5 unchanged outcomes.

## Method

- Source: saved flag-off traces and matching `experiments.jsonl` files under `research\system2\2026-11-07\paired\flag_off\20261107T182317Z`. Local cached games were replayed offline to reconstruct each 64x64 frame in the saved trace. The replayed status-masked frame hashes are matched against experiment-log before/after hashes when available.
- Outcome: 1 when the project's status-masked frame hash changes after the action, otherwise 0.
- Seed: 20261124. Each game has an independent online readout and baseline memory; the fixed mushroom-body projection is seeded and shared across games.
- Input vector: 2048 hashed binary features from action ID, click colour, clicked component colour/size/4x4 normalized shape, 3x3 colour neighborhood, and 16-bin coarse frame-colour histogram.
- Mushroom body: 4000 random units, 6 random input connections per unit, top 200 (5%) active, one sigmoid readout updated online with delta rule (learning rate 0.05).
- Online logistic regression uses the same hashed input vector and learning rate. The last-signature and exact state-action memories predict their most recent observed outcome; unseen keys predict 0.5. Every model predicts before seeing the current label.
- Outputs: `results.json`, `per_game.csv`, and per-action `action_records.jsonl`.
