"""Offline online-learning experiment for a sparse mushroom-body predictor."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "vendor" / "ARC-AGI-3-Agents"),
    str(ROOT / "Cyrus"),
]

import arc_agi  # noqa: E402
from arc_agi import OperationMode  # noqa: E402
from arcengine import GameAction  # noqa: E402
from frame_processor import FrameProcessor  # noqa: E402


SOURCE_RUN = (
    ROOT
    / "research"
    / "system2"
    / "2026-11-07"
    / "paired"
    / "flag_off"
    / "20261107T182317Z"
)
DEFAULT_OUTPUT = ROOT / "research" / "mb_eval"
DEFAULT_SEED = 20261124
INPUT_DIMENSION = 2048
MB_UNITS = 4000
MB_CONNECTIONS = 6
MB_ACTIVE_UNITS = MB_UNITS // 20
LEARNING_RATE = 0.05
MIN_JUDGABLE_ACTIONS = 20
MIN_JUDGABLE_PER_CLASS = 5
PALETTE_SIZE = 16


def read_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return rows


class StatusMaskedFrames:
    """Apply the project's status-bar masking and hash without full perception."""

    def __init__(self, game_id: str) -> None:
        self.processor = FrameProcessor(game_id)

    @staticmethod
    def _grid(raw_frame) -> np.ndarray:
        frame = np.asarray(raw_frame)
        if frame.ndim == 2:
            frame = frame.reshape(1, 64, 64)
        elif frame.ndim == 3:
            if frame.shape[-2:] != (64, 64):
                raise ValueError(f"Unexpected frame shape: {frame.shape}")
            if frame.shape[0] != 1:
                frame = frame[-1:]
        else:
            raise ValueError(f"Unexpected frame shape: {frame.shape}")
        return frame

    def process(self, raw_frame) -> Tuple[np.ndarray, str]:
        frame = self._grid(raw_frame)
        self.processor.frame_history.append(frame)
        if len(self.processor.frame_history) > self.processor.max_history:
            self.processor.frame_history.pop(0)
        masked = self.processor._mask_status_bar(frame)
        return masked[0].copy(), self.processor._state_to_hash(masked)


class FrameFeatures:
    def __init__(self, grid: np.ndarray) -> None:
        self.grid = grid
        self.histogram = np.bincount(
            np.clip(grid.astype(np.int64), 0, PALETTE_SIZE - 1).ravel(),
            minlength=PALETTE_SIZE,
        )[:PALETTE_SIZE]
        self.component_labels = np.zeros(grid.shape, dtype=np.int32)
        self.components: Dict[int, dict] = {}
        self.next_component_label = 1

    def component_at(self, x: int, y: int) -> Optional[dict]:
        height, width = self.grid.shape
        if not (0 <= x < width and 0 <= y < height):
            return None

        known_label = int(self.component_labels[y, x])
        if known_label:
            return self.components[known_label]

        colour = int(self.grid[y, x])
        seen = np.zeros(self.grid.shape, dtype=np.bool_)
        stack = [(y, x)]
        seen[y, x] = True
        cells = []
        while stack:
            row, col = stack.pop()
            cells.append((row, col))
            if row > 0 and not seen[row - 1, col] and int(self.grid[row - 1, col]) == colour:
                seen[row - 1, col] = True
                stack.append((row - 1, col))
            if row + 1 < height and not seen[row + 1, col] and int(self.grid[row + 1, col]) == colour:
                seen[row + 1, col] = True
                stack.append((row + 1, col))
            if col > 0 and not seen[row, col - 1] and int(self.grid[row, col - 1]) == colour:
                seen[row, col - 1] = True
                stack.append((row, col - 1))
            if col + 1 < width and not seen[row, col + 1] and int(self.grid[row, col + 1]) == colour:
                seen[row, col + 1] = True
                stack.append((row, col + 1))

        rows = [cell[0] for cell in cells]
        cols = [cell[1] for cell in cells]
        row_min, row_max = min(rows), max(rows)
        col_min, col_max = min(cols), max(cols)
        box_height = row_max - row_min + 1
        box_width = col_max - col_min + 1
        shape_bits = 0
        for row, col in cells:
            shape_row = min(3, (row - row_min) * 4 // box_height)
            shape_col = min(3, (col - col_min) * 4 // box_width)
            shape_bits |= 1 << (shape_row * 4 + shape_col)

        label = self.next_component_label
        self.next_component_label += 1
        component = {
            "colour": colour,
            "size": len(cells),
            "size_bin": min(12, int(math.log2(max(1, len(cells))))),
            "shape_4x4": f"{shape_bits:04x}",
            "height": box_height,
            "width": box_width,
        }
        for row, col in cells:
            self.component_labels[row, col] = label
        self.components[label] = component
        return component


def coarse_histogram(histogram: np.ndarray) -> List[int]:
    return [
        min(12, int(math.log2(int(count)))) if count else 0
        for count in histogram
    ]


def neighborhood_pattern(
    grid: np.ndarray, x: int, y: int
) -> List[int]:
    height, width = grid.shape
    pattern = []
    for row_delta in (-1, 0, 1):
        for col_delta in (-1, 0, 1):
            row, col = y + row_delta, x + col_delta
            if 0 <= row < height and 0 <= col < width:
                pattern.append(int(grid[row, col]))
            else:
                pattern.append(-1)
    return pattern


def hash_feature(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % INPUT_DIMENSION


def make_features(
    frame: FrameFeatures,
    frame_hash: str,
    action_id: int,
    x: Optional[int],
    y: Optional[int],
) -> Tuple[List[int], dict]:
    tokens = [f"action:{action_id}"]
    histogram = coarse_histogram(frame.histogram)
    for colour, count_bin in enumerate(histogram):
        tokens.append(f"histogram:{colour}:{count_bin}")

    click_colour = None
    component = None
    neighborhood = None
    if x is not None and y is not None:
        if 0 <= y < frame.grid.shape[0] and 0 <= x < frame.grid.shape[1]:
            click_colour = int(frame.grid[y, x])
            component = frame.component_at(x, y)
            neighborhood = neighborhood_pattern(frame.grid, x, y)
            tokens.append(f"click-colour:{click_colour}")
            if component:
                tokens.extend((
                    f"component-colour:{component['colour']}",
                    f"component-size:{component['size_bin']}",
                    f"component-shape:{component['shape_4x4']}",
                    f"component-class:{component['colour']}:{component['size_bin']}:{component['shape_4x4']}",
                ))
            for offset, colour in enumerate(neighborhood):
                tokens.append(f"neighborhood:{offset}:{colour}")
        else:
            tokens.append("click:out-of-bounds")
    else:
        tokens.append("click:none")

    feature_indices = sorted({hash_feature(token) for token in tokens})
    details = {
        "frame_hash_before": frame_hash,
        "click_colour": click_colour,
        "component_class": component,
        "neighborhood_3x3": neighborhood,
        "coarse_colour_histogram": histogram,
        "feature_indices": feature_indices,
    }
    return feature_indices, details


def action_signature(action_id: int, x: Optional[int], y: Optional[int]) -> str:
    return f"{action_id}:{x if x is not None else '-'}:{y if y is not None else '-'}"


def frame_log_key(
    signature: Sequence,
    before_hash: str,
    after_hash: str,
) -> Tuple:
    return (
        int(signature[0]),
        None if signature[1] is None else int(signature[1]),
        None if signature[2] is None else int(signature[2]),
        before_hash,
        after_hash,
    )


class MushroomBody:
    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.connections = rng.integers(
            0, INPUT_DIMENSION, size=(MB_UNITS, MB_CONNECTIONS)
        )
        self.tie_rank = rng.permutation(MB_UNITS)
        self.weights = np.zeros(MB_UNITS, dtype=np.float64)
        self.bias = 0.0

    def active_units(self, feature_indices: Sequence[int]) -> np.ndarray:
        present = np.zeros(INPUT_DIMENSION, dtype=np.bool_)
        present[list(feature_indices)] = True
        responses = present[self.connections].sum(axis=1)
        threshold = np.partition(
            responses, MB_UNITS - MB_ACTIVE_UNITS
        )[MB_UNITS - MB_ACTIVE_UNITS]
        above = np.flatnonzero(responses > threshold)
        tied = np.flatnonzero(responses == threshold)
        remaining = MB_ACTIVE_UNITS - len(above)
        if remaining:
            tied = tied[np.argsort(self.tie_rank[tied])[:remaining]]
            return np.concatenate((above, tied))
        return above

    @staticmethod
    def _probability(logit: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, logit))))

    def predict(self, feature_indices: Sequence[int]) -> Tuple[float, np.ndarray]:
        active = self.active_units(feature_indices)
        probability = self._probability(float(self.weights[active].sum()) + self.bias)
        return probability, active

    def update(self, probability: float, active: np.ndarray, label: int) -> None:
        delta = LEARNING_RATE * (label - probability)
        self.weights[active] += delta
        self.bias += delta


class OnlineLogisticRegression:
    def __init__(self) -> None:
        self.weights = np.zeros(INPUT_DIMENSION, dtype=np.float64)
        self.bias = 0.0

    @staticmethod
    def _probability(logit: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, logit))))

    def predict(self, feature_indices: Sequence[int]) -> float:
        return self._probability(
            float(self.weights[list(feature_indices)].sum()) + self.bias
        )

    def update(
        self, feature_indices: Sequence[int], probability: float, label: int
    ) -> None:
        delta = LEARNING_RATE * (label - probability)
        self.weights[list(feature_indices)] += delta
        self.bias += delta


def auc(labels: Sequence[int], probabilities: Sequence[float]) -> Optional[float]:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    order = sorted(range(len(labels)), key=lambda index: probabilities[index])
    positive_rank_sum = 0.0
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while (
            end < len(order)
            and probabilities[order[end]] == probabilities[order[cursor]]
        ):
            end += 1
        average_rank = (cursor + 1 + end) / 2.0
        positive_rank_sum += sum(
            average_rank for index in order[cursor:end] if labels[index]
        )
        cursor = end
    return (
        positive_rank_sum - positives * (positives + 1) / 2
    ) / (positives * negatives)


def metrics(
    labels: Sequence[int],
    probabilities: Sequence[float],
    first_seen: Optional[Sequence[bool]] = None,
) -> dict:
    if first_seen is None:
        selected_labels = list(labels)
        selected_probabilities = list(probabilities)
    else:
        selected = [
            index for index, is_first in enumerate(first_seen) if is_first
        ]
        selected_labels = [labels[index] for index in selected]
        selected_probabilities = [probabilities[index] for index in selected]

    positives = sum(selected_labels)
    negatives = len(selected_labels) - positives
    balanced_accuracy = None
    if positives and negatives:
        predicted = [probability >= 0.5 for probability in selected_probabilities]
        true_positive_rate = sum(
            label and prediction
            for label, prediction in zip(selected_labels, predicted)
        ) / positives
        true_negative_rate = sum(
            not label and not prediction
            for label, prediction in zip(selected_labels, predicted)
        ) / negatives
        balanced_accuracy = (true_positive_rate + true_negative_rate) / 2.0
    return {
        "balanced_accuracy": balanced_accuracy,
        "auc": auc(selected_labels, selected_probabilities),
        "evaluated_actions": len(selected_labels),
        "frame_changed_actions": positives,
        "no_op_actions": negatives,
    }


def replay_game(
    arcade,
    game_id: str,
    trace_dir: Path,
    seed: int,
    dataset_stream,
) -> dict:
    trace_path = trace_dir / "action_trace.jsonl"
    experiments_path = trace_dir / "experiments.jsonl"
    if not trace_path.is_file() or not experiments_path.is_file():
        raise FileNotFoundError(
            f"Expected both action_trace.jsonl and experiments.jsonl in {trace_dir}"
        )
    trace = read_jsonl(trace_path)
    experiments = read_jsonl(experiments_path)
    log_counts = Counter(
        frame_log_key(
            row["action_signature"],
            row["state_hash_before"],
            row["state_hash_after"],
        )
        for row in experiments
        if row.get("state_hash_before") and row.get("state_hash_after")
    )

    env = arcade.make(
        game_id, seed=0, scorecard_id=f"mb-predictor-{game_id}-{seed}"
    )
    if env is None:
        raise RuntimeError(f"Could not create cached game {game_id}")
    raw = env.reset()
    masker = StatusMaskedFrames(game_id)
    grid, current_hash = masker.process(raw.frame)

    frame_cache: OrderedDict[str, FrameFeatures] = OrderedDict()

    def get_frame_features(frame_hash: str, current_grid: np.ndarray) -> FrameFeatures:
        cached = frame_cache.get(frame_hash)
        if cached is not None:
            frame_cache.move_to_end(frame_hash)
            return cached
        value = FrameFeatures(current_grid)
        frame_cache[frame_hash] = value
        if len(frame_cache) > 1024:
            frame_cache.popitem(last=False)
        return value

    mushroom_body = MushroomBody(seed)
    logistic = OnlineLogisticRegression()
    last_signature_outcome: Dict[str, int] = {}
    exact_state_action_outcome: Dict[Tuple[str, str], int] = {}
    seen_signatures = set()
    labels: List[int] = []
    first_seen_flags: List[bool] = []
    predictions: Dict[str, List[float]] = {
        "mushroom_body": [],
        "last_signature": [],
        "exact_state_action": [],
        "online_logistic": [],
    }
    matched_log_rows = 0

    for position, action in enumerate(trace, start=1):
        action_id = int(action["action_id"])
        data = action.get("data") or {}
        x = int(data["x"]) if data.get("x") is not None else None
        y = int(data["y"]) if data.get("y") is not None else None
        signature = action_signature(action_id, x, y)
        feature_frame = get_frame_features(current_hash, grid)
        feature_indices, feature_details = make_features(
            feature_frame, current_hash, action_id, x, y
        )

        mb_probability, mb_active = mushroom_body.predict(feature_indices)
        logistic_probability = logistic.predict(feature_indices)
        is_first_signature = signature not in seen_signatures
        predictions["mushroom_body"].append(mb_probability)
        predictions["last_signature"].append(
            0.5 if signature not in last_signature_outcome
            else float(last_signature_outcome[signature])
        )
        exact_key = (current_hash, signature)
        predictions["exact_state_action"].append(
            0.5 if exact_key not in exact_state_action_outcome
            else float(exact_state_action_outcome[exact_key])
        )
        predictions["online_logistic"].append(logistic_probability)
        first_seen_flags.append(is_first_signature)

        raw = env.step(
            GameAction.from_id(action_id),
            data={key: data[key] for key in ("x", "y") if key in data},
        )
        if raw is None:
            raise RuntimeError(
                f"{game_id} action {position}: environment returned no state"
            )
        following_grid, following_hash = masker.process(raw.frame)
        label = int(current_hash != following_hash)
        log_key = (
            action_id,
            x,
            y,
            current_hash,
            following_hash,
        )
        experiment_log_match = log_counts[log_key] > 0
        if experiment_log_match:
            log_counts[log_key] -= 1
            matched_log_rows += 1

        record = {
            "game": game_id,
            "trace_index": position,
            "action_id": action_id,
            "click_xy": [x, y] if x is not None and y is not None else None,
            "signature": signature,
            "state_before": action.get("state"),
            "levels_completed_after": action.get("levels_completed"),
            "frame_hash_before": current_hash,
            "frame_hash_after": following_hash,
            "frame_changed_status_masked": bool(label),
            "first_time_seen_signature": is_first_signature,
            "experiment_log_hash_match": experiment_log_match,
            "click_colour": feature_details["click_colour"],
            "component_class": feature_details["component_class"],
            "neighborhood_3x3": feature_details["neighborhood_3x3"],
            "coarse_colour_histogram": feature_details[
                "coarse_colour_histogram"
            ],
            "feature_indices": feature_indices,
        }
        dataset_stream.write(
            json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n"
        )

        labels.append(label)
        mushroom_body.update(mb_probability, mb_active, label)
        logistic.update(feature_indices, logistic_probability, label)
        last_signature_outcome[signature] = label
        exact_state_action_outcome[exact_key] = label
        seen_signatures.add(signature)
        grid, current_hash = following_grid, following_hash

    if len(trace) == 0:
        raise ValueError(f"Empty action trace for {game_id}")

    model_metrics = {
        name: {
            **metrics(labels, probabilities),
            "first_seen_signature": metrics(
                labels, probabilities, first_seen_flags
            ),
        }
        for name, probabilities in predictions.items()
    }
    changed_count = sum(labels)
    no_op_count = len(labels) - changed_count
    judged = (
        len(labels) >= MIN_JUDGABLE_ACTIONS
        and changed_count >= MIN_JUDGABLE_PER_CLASS
        and no_op_count >= MIN_JUDGABLE_PER_CLASS
    )
    return {
        "game": game_id,
        "trace_actions": len(trace),
        "experiment_log_rows": len(experiments),
        "experiment_log_hash_matches": matched_log_rows,
        "experiment_log_match_fraction": matched_log_rows / len(trace),
        "frame_changed_actions": changed_count,
        "no_op_actions": no_op_count,
        "no_op_share": no_op_count / len(trace),
        "first_seen_signature_actions": sum(first_seen_flags),
        "too_few_examples_to_judge": not judged,
        "judgement_rule": (
            f"at least {MIN_JUDGABLE_ACTIONS} evaluated actions and at least "
            f"{MIN_JUDGABLE_PER_CLASS} examples of each outcome"
        ),
        "models": model_metrics,
    }


def csv_row(result: dict) -> dict:
    row = {
        "game": result["game"],
        "actions_evaluated": result["trace_actions"],
        "frame_changed_actions": result["frame_changed_actions"],
        "no_op_actions": result["no_op_actions"],
        "no_op_share": result["no_op_share"],
        "first_seen_signature_actions": result["first_seen_signature_actions"],
        "experiment_log_hash_matches": result["experiment_log_hash_matches"],
        "experiment_log_rows": result["experiment_log_rows"],
        "too_few_examples_to_judge": result["too_few_examples_to_judge"],
    }
    for model_name, metrics_by_model in result["models"].items():
        prefix = {
            "mushroom_body": "mb",
            "last_signature": "last_signature",
            "exact_state_action": "exact_match",
            "online_logistic": "logistic",
        }[model_name]
        row[f"{prefix}_balanced_accuracy"] = metrics_by_model[
            "balanced_accuracy"
        ]
        row[f"{prefix}_first_seen_balanced_accuracy"] = metrics_by_model[
            "first_seen_signature"
        ]["balanced_accuracy"]
        row[f"{prefix}_auc"] = metrics_by_model["auc"]
        row[f"{prefix}_first_seen_auc"] = metrics_by_model[
            "first_seen_signature"
        ]["auc"]
    return row


def format_metric(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def write_readme(results: Sequence[dict], aggregate: dict, output: Path) -> None:
    lines = [
        "# Offline mushroom-body frame-change predictor",
        "",
        "## Facts",
        "",
        (
            f"- Evaluated {aggregate['total_actions']} saved actions from "
            f"{len(results)} games in original per-game trace order; "
            f"{aggregate['total_no_op_actions']} ({aggregate['no_op_share']:.1%}) "
            "were status-masked no-ops."
        ),
        (
            f"- The mushroom-body model beat the last-signature baseline in "
            f"{aggregate['mushroom_body_beats_last_signature']['wins']} of "
            f"{aggregate['mushroom_body_beats_last_signature']['judgeable_games']} "
            "judgeable games, and online logistic regression in "
            f"{aggregate['mushroom_body_beats_logistic']['wins']} of "
            f"{aggregate['mushroom_body_beats_logistic']['judgeable_games']} "
            "judgeable games (strictly higher balanced accuracy)."
        ),
        (
            f"- Too few examples to judge: "
            f"{', '.join(aggregate['too_few_games']) if aggregate['too_few_games'] else 'none'}."
        ),
        (
            f"- Replayed transitions matched saved experiment-log state hashes "
            f"for {aggregate['experiment_log_hash_matches']} actions; "
            f"{aggregate['experiment_log_rows']} experiment-log rows were read."
        ),
        "",
        "## Per-game results",
        "",
        "| Game | Actions | No-op share | MB BA / first-seen BA / AUC | Last signature BA / first-seen BA / AUC | Exact match BA / first-seen BA / AUC | Logistic BA / first-seen BA / AUC | Assessment |",
        "|---|---:|---:|---|---|---|---|---|",
    ]
    for result in results:
        models = result["models"]
        cells = []
        for name in (
            "mushroom_body",
            "last_signature",
            "exact_state_action",
            "online_logistic",
        ):
            values = models[name]
            cells.append(
                " / ".join((
                    format_metric(values["balanced_accuracy"]),
                    format_metric(
                        values["first_seen_signature"]["balanced_accuracy"]
                    ),
                    format_metric(values["auc"]),
                ))
            )
        assessment = (
            "too few to judge" if result["too_few_examples_to_judge"] else "adequate"
        )
        lines.append(
            f"| {result['game']} | {result['trace_actions']} | "
            f"{result['no_op_share']:.1%} | " + " | ".join(cells)
            + f" | {assessment} |"
        )
    lines.extend((
        "",
        "Balanced accuracy and AUC are null when an evaluation subset contains "
        "only one outcome class. “First-seen BA” evaluates only the first "
        "occurrence of each action signature in that game's trace. A game is "
        "marked too small to judge unless it has at least 20 evaluated actions "
        "and at least 5 changed and 5 unchanged outcomes.",
        "",
        "## Method",
        "",
        (
            f"- Source: saved flag-off traces and matching `experiments.jsonl` "
            f"files under `{SOURCE_RUN.relative_to(ROOT)}`. Local cached games "
            "were replayed offline to reconstruct each 64x64 frame in the "
            "saved trace. The replayed status-masked frame hashes are matched "
            "against experiment-log before/after hashes when available."
        ),
        "- Outcome: 1 when the project's status-masked frame hash changes after the action, otherwise 0.",
        (
            f"- Seed: {aggregate['seed']}. Each game has an independent online "
            "readout and baseline memory; the fixed mushroom-body projection "
            "is seeded and shared across games."
        ),
        (
            f"- Input vector: {INPUT_DIMENSION} hashed binary features from "
            "action ID, click colour, clicked component colour/size/4x4 "
            "normalized shape, 3x3 colour neighborhood, and 16-bin coarse "
            "frame-colour histogram."
        ),
        (
            f"- Mushroom body: {MB_UNITS} random units, {MB_CONNECTIONS} "
            f"random input connections per unit, top {MB_ACTIVE_UNITS} "
            f"({MB_ACTIVE_UNITS / MB_UNITS:.0%}) active, one sigmoid readout "
            f"updated online with delta rule (learning rate {LEARNING_RATE})."
        ),
        (
            "- Online logistic regression uses the same hashed input vector "
            "and learning rate. The last-signature and exact state-action "
            "memories predict their most recent observed outcome; unseen keys "
            "predict 0.5. Every model predicts before seeing the current label."
        ),
        "- Outputs: `results.json`, `per_game.csv`, and per-action `action_records.jsonl`.",
        "",
    ))
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def run(seed: int, output: Path, source_run: Path) -> dict:
    games = sorted(
        path.name.removesuffix("_system1_seed0_cap5000")
        for path in (source_run / "fresh_memory").glob(
            "*_system1_seed0_cap5000"
        )
        if path.is_dir()
    )
    if len(games) != 25:
        raise ValueError(
            f"Expected traces for all 25 games in {source_run}; found {len(games)}"
        )
    output.mkdir(parents=True, exist_ok=True)
    arcade = arc_agi.Arcade(operation_mode=OperationMode.OFFLINE)
    results = []
    dataset_path = output / "action_records.jsonl"
    with dataset_path.open("w", encoding="utf-8") as dataset_stream:
        for index, game_id in enumerate(games, start=1):
            print(f"[{index:02}/{len(games)}] {game_id}", flush=True)
            trace_dir = (
                source_run
                / "fresh_memory"
                / f"{game_id}_system1_seed0_cap5000"
            )
            result = replay_game(
                arcade, game_id, trace_dir, seed, dataset_stream
            )
            results.append(result)
            print(
                f"  actions={result['trace_actions']} "
                f"no_op={result['no_op_share']:.1%} "
                f"log_hash_matches={result['experiment_log_hash_matches']} "
                f"too_few={result['too_few_examples_to_judge']}",
                flush=True,
            )

    judged = [
        result for result in results
        if not result["too_few_examples_to_judge"]
    ]
    wins_last_signature = sum(
        result["models"]["mushroom_body"]["balanced_accuracy"]
        > result["models"]["last_signature"]["balanced_accuracy"]
        for result in judged
    )
    wins_logistic = sum(
        result["models"]["mushroom_body"]["balanced_accuracy"]
        > result["models"]["online_logistic"]["balanced_accuracy"]
        for result in judged
    )
    total_actions = sum(result["trace_actions"] for result in results)
    total_no_ops = sum(result["no_op_actions"] for result in results)
    aggregate = {
        "seed": seed,
        "source_run": str(source_run.relative_to(ROOT)),
        "games": len(results),
        "total_actions": total_actions,
        "total_no_op_actions": total_no_ops,
        "no_op_share": total_no_ops / total_actions,
        "experiment_log_rows": sum(
            result["experiment_log_rows"] for result in results
        ),
        "experiment_log_hash_matches": sum(
            result["experiment_log_hash_matches"] for result in results
        ),
        "too_few_games": [
            result["game"] for result in results
            if result["too_few_examples_to_judge"]
        ],
        "mushroom_body_beats_last_signature": {
            "wins": wins_last_signature,
            "judgeable_games": len(judged),
        },
        "mushroom_body_beats_logistic": {
            "wins": wins_logistic,
            "judgeable_games": len(judged),
        },
    }
    payload = {
        "aggregate": aggregate,
        "configuration": {
            "projection_seed": seed,
            "input_dimension": INPUT_DIMENSION,
            "mushroom_body_units": MB_UNITS,
            "connections_per_unit": MB_CONNECTIONS,
            "active_units": MB_ACTIVE_UNITS,
            "learning_rate": LEARNING_RATE,
            "judgement_minimum_actions": MIN_JUDGABLE_ACTIONS,
            "judgement_minimum_per_class": MIN_JUDGABLE_PER_CLASS,
        },
        "games": results,
    }
    (output / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    rows = [csv_row(result) for result in results]
    with (output / "per_game.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_readme(results, aggregate, output)
    print(
        f"RESULTS={output / 'README.md'} "
        f"actions={total_actions} "
        f"mb_wins_last_signature={wins_last_signature}/{len(judged)} "
        f"mb_wins_logistic={wins_logistic}/{len(judged)}",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run(args.seed, args.output, args.source_run)


if __name__ == "__main__":
    main()
