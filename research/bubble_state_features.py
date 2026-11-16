"""Shared Bubble board features and strictly past-response history features.

Feature scales are fixed; no vocabulary or normalization is fitted to learner IDs
or board IDs. Only the board *before* the action and earlier response labels are
used. A caller must supply rows in the same chronological order as inference.
"""
from __future__ import annotations

from collections import deque
import math


MAX_ITEMS = 8
MAX_ABSOLUTE_VALUE = 99
PRIOR_STRENGTH = 5.0
HISTORY_COUNT_CAP = 200
STREAK_CAP = 20

FEATURE_NAMES = (
    *(f"value_midrank_{index}" for index in range(MAX_ITEMS)),
    *(f"item_present_{index}" for index in range(MAX_ITEMS)),
    "length_fraction",
    "pair_index_fraction",
    "end_index_fraction",
    "pass_fraction",
    "inversion_ratio",
    "adjacent_inversion_ratio",
    "equal_pair_ratio",
    "duplicate_fraction",
    "negative_fraction",
    "zero_fraction",
    "current_pair_rank_gap",
    "current_pair_absolute_gap",
    "active_span_fraction",
)

HISTORY_FEATURE_NAMES = (
    "history_smoothed_correctness",
    "history_previous_response",
    "history_last_five_smoothed_correctness",
    "history_log_count",
    "history_error_streak",
    "history_steps_since_error",
)

ALL_FEATURE_NAMES = FEATURE_NAMES + HISTORY_FEATURE_NAMES


def _integer(value, name, lower, upper=None):
    if type(value) is not int or value < lower or (upper is not None and value > upper):
        raise ValueError(f"Invalid {name}")
    return value


def board_features(before: dict) -> list[float]:
    """Encode a valid Bubble snapshot as 29 fixed-scale structural features.

    Equal values receive their average sorted rank, divided by ``length - 1``.
    Missing slots are zero-padded and distinguished by a presence mask. All
    features lie in [0, 1], except the signed current-pair rank gap in [-1, 1].
    ``pass`` is one-based; unusually large positive passes saturate at one.
    """
    if not isinstance(before, dict):
        raise ValueError("Board must be a dictionary")
    items = before.get("items")
    if not isinstance(items, list) or not 2 <= len(items) <= MAX_ITEMS:
        raise ValueError("Board must contain 2..8 items")
    values = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Invalid board item")
        values.append(_integer(item.get("value"), "item value", -MAX_ABSOLUTE_VALUE, MAX_ABSOLUTE_VALUE))
    length = len(values)
    pair = _integer(before.get("pair"), "pair", 0, length - 2)
    end = _integer(before.get("end"), "end", 1, length - 1)
    _integer(before.get("pass"), "pass", 1)
    if pair >= end:
        raise ValueError("Current pair must be inside the active boundary")

    # Midranks preserve equality and ordering, including negative input values.
    ranks = {
        value: (sum(other < value for other in values)
                + (sum(other == value for other in values) - 1) / 2.0) / (length - 1)
        for value in set(values)
    }
    total_pairs = length * (length - 1) / 2.0
    inversions = sum(values[left] > values[right]
                     for left in range(length) for right in range(left + 1, length))
    equal_pairs = sum(values[left] == values[right]
                      for left in range(length) for right in range(left + 1, length))
    features = (
        [ranks[value] for value in values] + [0.0] * (MAX_ITEMS - length)
        + [1.0] * length + [0.0] * (MAX_ITEMS - length)
        + [
            length / MAX_ITEMS,
            pair / (MAX_ITEMS - 1),
            end / (MAX_ITEMS - 1),
            min(before["pass"], MAX_ITEMS - 1) / (MAX_ITEMS - 1),
            inversions / total_pairs,
            sum(values[index] > values[index + 1] for index in range(length - 1)) / (length - 1),
            equal_pairs / total_pairs,
            (length - len(set(values))) / length,
            sum(value < 0 for value in values) / length,
            sum(value == 0 for value in values) / length,
            ranks[values[pair]] - ranks[values[pair + 1]],
            abs(values[pair] - values[pair + 1]) / (2 * MAX_ABSOLUTE_VALUE),
            (end - pair + 1) / MAX_ITEMS,
        ]
    )
    if len(features) != len(FEATURE_NAMES) or not all(math.isfinite(value) for value in features):
        raise ValueError("Invalid encoded board features")
    return features


def make_sequence(rows: list[dict], prior_probability: float) -> dict:
    """Build one learner sequence, emitting features before consuming each label.

    ``prior_probability`` should be selected from training data only and reused
    unchanged for validation/test/inference. Error streak counts consecutive past
    wrong responses; steps-since-error counts past correct responses since the
    last error (or the start of the history), both saturated at 20.
    """
    if (isinstance(prior_probability, bool) or not isinstance(prior_probability, (int, float))
            or not math.isfinite(prior_probability) or not 0.0 <= prior_probability <= 1.0):
        raise ValueError("Prior probability must be finite and in [0, 1]")
    if not isinstance(rows, list) or not rows:
        raise ValueError("A nonempty list of rows is required")
    if not isinstance(rows[0], dict):
        raise ValueError("Invalid observation")
    learner = rows[0].get("learnerId")
    if not isinstance(learner, str) or not learner.strip():
        raise ValueError("A nonempty learner ID is required")

    prior = float(prior_probability)
    features, responses = [], []
    recent = deque(maxlen=5)
    count, correct, error_streak, steps_since_error = 0, 0, 0, 0
    previous = prior
    for row in rows:
        if not isinstance(row, dict) or row.get("learnerId") != learner:
            raise ValueError("All rows must belong to the same learner")
        response = _integer(row.get("response"), "response", 0, 1)
        encoded = board_features(row.get("before"))
        encoded += [
            (correct + PRIOR_STRENGTH * prior) / (count + PRIOR_STRENGTH),
            previous,
            (sum(recent) + PRIOR_STRENGTH * prior) / (len(recent) + PRIOR_STRENGTH),
            math.log1p(min(count, HISTORY_COUNT_CAP)) / math.log1p(HISTORY_COUNT_CAP),
            min(error_streak, STREAK_CAP) / STREAK_CAP,
            min(steps_since_error, STREAK_CAP) / STREAK_CAP,
        ]
        if len(encoded) != len(ALL_FEATURE_NAMES) or not all(math.isfinite(value) for value in encoded):
            raise ValueError("Invalid sequence features")
        features.append(encoded)
        responses.append(response)

        # The current label can affect only subsequent feature rows.
        count += 1
        correct += response
        previous = float(response)
        recent.append(response)
        error_streak = error_streak + 1 if response == 0 else 0
        steps_since_error = steps_since_error + 1 if response == 1 else 0

    return {"learnerId": learner, "features": features, "responses": responses}
