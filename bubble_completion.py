"""Optional model for the probability of finishing a Bubble difficulty."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

TARGET = "bubble_level_completion"
FEATURES = (
    "target_hard", "history_count", "latest_easy", "latest_medium", "latest_completed",
    "latest_elapsed_fraction", "latest_move_accuracy", "latest_first_accuracy",
    "history_completion_rate", "history_first_accuracy", "target_attempt_count",
    "target_completion_rate",
)
Difficulty = Literal["easy", "medium", "hard"]
Count = Annotated[StrictInt, Field(ge=0, le=2000)]


class AttemptSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")
    difficulty: Difficulty
    completed: Annotated[bool, Field(strict=True)]
    elapsedFraction: Annotated[float, Field(ge=0, le=1)]
    correctMoves: Count
    incorrectMoves: Count
    firstCorrect: Count
    firstTotal: Count

    @model_validator(mode="after")
    def valid_counts(self):
        if (self.firstCorrect > self.firstTotal or self.firstCorrect > self.correctMoves
                or self.firstTotal - self.firstCorrect > self.incorrectMoves):
            raise ValueError("Invalid first response counts")
        return self


class CompletionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schemaVersion: Literal[1]
    predictionTarget: Literal["bubble_level_completion"]
    history: Annotated[list[AttemptSummary], Field(min_length=1, max_length=20)]
    candidates: Annotated[list[Literal["medium", "hard"]], Field(min_length=2, max_length=2)]

    @model_validator(mode="after")
    def both_candidates(self):
        if len(set(self.candidates)) != 2:
            raise ValueError("Expected the Medium and Hard difficulties")
        return self


def completion_features(history: list[AttemptSummary], candidate: str) -> tuple[float, ...]:
    """Use only terminal attempts recorded before the candidate is played."""
    latest = history[-1]
    at_level = [row for row in history if row.difficulty == candidate]

    def rate(numerator, denominator):
        return (numerator + 1) / (denominator + 2)

    return (
        float(candidate == "hard"), len(history) / 20, float(latest.difficulty == "easy"),
        float(latest.difficulty == "medium"), float(latest.completed), latest.elapsedFraction,
        rate(latest.correctMoves, latest.correctMoves + latest.incorrectMoves),
        rate(latest.firstCorrect, latest.firstTotal),
        rate(sum(row.completed for row in history), len(history)),
        rate(sum(row.firstCorrect for row in history), sum(row.firstTotal for row in history)),
        len(at_level) / 20, rate(sum(row.completed for row in at_level), len(at_level)),
    )


class CompletionPredictor:
    def __init__(self, model=None):
        self.model = model

    @classmethod
    def from_environment(cls):
        path = os.getenv("AI_BUBBLE_COMPLETION_MODEL")
        if not path or os.getenv("AI_ALLOW_EXPERIMENTAL", "").lower() != "true":
            return cls()
        try:
            model = json.loads(Path(path).read_text(encoding="utf-8"))
            validation = model["validation"]
            counts = validation["heldOutOutcomes"]
            if (model["schemaVersion"] != 1 or model["predictionTarget"] != TARGET
                    or model["featureNames"] != list(FEATURES)
                    or not isinstance(model["modelVersion"], str) or not model["modelVersion"].strip()
                    or len(model["coefficients"]) != len(FEATURES)
                    or any(type(value) not in (float, int) or not math.isfinite(value)
                           for value in [model["intercept"], *model["coefficients"]])
                    or validation["splitBy"] != "learner" or validation["status"] != "passed"
                    or any(type(counts[level][label]) is not int or counts[level][label] < 1
                           for level in ("medium", "hard") for label in ("completed", "timed_out"))):
                return cls()
            return cls(model)
        except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError):
            return cls()

    @property
    def status(self):
        return "experimental_ready" if self.model is not None else "model_not_ready"

    def predict(self, request: CompletionRequest):
        if self.model is None:
            return {"status": "model_not_ready", "predictionTarget": TARGET}
        result = {}
        try:
            for level in request.candidates:
                logit = self.model["intercept"] + math.fsum(
                    weight * value for weight, value in zip(
                        self.model["coefficients"], completion_features(request.history, level)))
                exponential = math.exp(-abs(logit))
                result[level] = 1 / (1 + exponential) if logit >= 0 else exponential / (1 + exponential)
        except ArithmeticError:
            return {"status": "temporarily_unavailable", "predictionTarget": TARGET}
        return {"status": "ready", "predictionTarget": TARGET, "modelVersion": self.model["modelVersion"],
                "probabilities": result}
