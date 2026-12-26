"""Completion features shared between offline training and local model inference."""
from __future__ import annotations

from dataclasses import dataclass
import math

SELECTABLE = {"bubble", "selection", "insertion", "merge", "quick", "linear", "binary",
              "stack-mixed", "queue-mixed", "graph-basics", "bfs", "dfs", "dijkstra"}
LESSONS = sorted(SELECTABLE)
LEVELS = ("medium", "hard")
TARGET = 0.70
CONTEXT_FEATURES = ["hard", *[f"lesson:{lesson}" for lesson in LESSONS]]
HISTORY_FEATURES = [
    "gameAttempts", "gamePassRate", "candidateAttempts", "candidatePassRate",
    "curriculumAttempts", "curriculumPassRate", "latestMistakes",
    "latestEasyMistakes", "latestEasyElapsedFraction", "missingEasyElapsed",
]
ACTION_HISTORY_FEATURES = [
    "latestEasyLogFirstResponseCount", "latestEasySmoothedFirstAccuracy", "historySmoothedFirstAccuracy",
]


@dataclass(slots=True)
class AttemptCounts:
    total: int = 0
    passed: int = 0

    @classmethod
    def from_rows(cls, rows):
        return cls(len(rows), sum(row["verifiedPassed"] for row in rows))

    def add(self, passed):
        self.total += 1
        self.passed += passed

    def values(self):
        return math.log1p(self.total), (1 + self.passed) / (2 + self.total)


def elapsed_fraction(row):
    active = row["reportedActiveMs"]
    if active is None and row["engineVersion"] == "bubble-v1":
        active = row["reportedElapsedMs"]
    limit = row["issuedTimeLimitSeconds"]
    if type(active) is int and type(limit) is int and 0 <= active and limit > 0:
        return min(active / (1000 * limit), 1.0), 0
    return 0.0, 1


def features(history, game_history, latest_easy, lesson, candidate):
    level_history = [row for row in game_history if row["difficulty"] == candidate]
    return features_from_counts(
        AttemptCounts.from_rows(history), AttemptCounts.from_rows(game_history), AttemptCounts.from_rows(level_history),
        game_history[-1]["verifiedMistakes"], latest_easy, lesson, candidate)


def features_from_counts(curriculum, game, level, latest_mistakes, latest_easy, lesson, candidate):
    if "elapsedFraction" in latest_easy:
        fraction = latest_easy["elapsedFraction"]
        fraction, missing = (0.0, 1) if fraction is None else (fraction, 0)
    else:
        fraction, missing = elapsed_fraction(latest_easy)
    return [
        int(candidate == "hard"), *[int(lesson == name) for name in LESSONS],
        *game.values(), *level.values(), *curriculum.values(),
        math.log1p(latest_mistakes or 0),
        math.log1p(latest_easy["verifiedMistakes"] or 0), fraction, missing,
    ]


def action_features(history, latest_easy):
    return action_features_from_counts(
        sum(row["verifiedFirstCorrect"] for row in history),
        sum(row["verifiedFirstIncorrect"] for row in history), latest_easy)


def action_features_from_counts(correct, incorrect, latest_easy):
    easy_correct = latest_easy["verifiedFirstCorrect"]
    easy_count = easy_correct + latest_easy["verifiedFirstIncorrect"]
    count = correct + incorrect
    return [math.log1p(easy_count), (easy_correct + 1) / (easy_count + 2), (correct + 1) / (count + 2)]
