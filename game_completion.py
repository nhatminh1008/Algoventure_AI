"""Serve the experimental full-attempt pass model for lessons with selectable difficulty."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from research.completion_features import (
    ACTION_HISTORY_FEATURES, CONTEXT_FEATURES, HISTORY_FEATURES, LESSONS, LEVELS, SELECTABLE, TARGET,
    action_features, features,
)

PREDICTION_TARGET = "attempt_pass"
FEATURE_NAMES = CONTEXT_FEATURES + HISTORY_FEATURES + ACTION_HISTORY_FEATURES
Count = Annotated[int, Field(ge=0, le=2**63-1)]
LessonId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9-]{0,49}$")]


class CompletionAttempt(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    lessonId: LessonId
    difficulty: Literal["easy", "medium", "hard"]
    verifiedPassed: bool
    verifiedMistakes: Count
    verifiedFirstCorrect: Count
    verifiedFirstIncorrect: Count
    elapsedFraction: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)] | None


class CompletionRecommendationRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    schemaVersion: Literal[1]
    lessonId: LessonId
    history: list[CompletionAttempt]


class GameCompletionPredictor:
    def __init__(self, model=None, digest=None):
        self.model = model
        self.digest = digest
        self.version = f"attempt-pass-{digest[:12]}" if digest else None

    @classmethod
    def from_environment(cls):
        path = os.getenv("AI_GAME_COMPLETION_MODEL")
        if not path or os.getenv("AI_ALLOW_EXPERIMENTAL", "").lower() != "true":
            return cls()
        try:
            raw = Path(path).read_bytes()
            model = json.loads(raw)
            if (model["schemaVersion"] != 1 or model["predictionTarget"] != PREDICTION_TARGET
                    or model["architecture"] != "l2-logistic-regression" or model["status"] != "offline_research"
                    or model["lessons"] != LESSONS or model["candidates"] != list(LEVELS)
                    or model["targetProbability"] != TARGET or model["featureNames"] != FEATURE_NAMES
                    or not re.fullmatch(r"[0-9a-f]{64}", model["sourceSha256"])
                    or not isinstance(model["coefficients"], list) or len(model["coefficients"]) != len(FEATURE_NAMES)
                    or any(type(v) not in (int, float) or not math.isfinite(v)
                           for v in [model["intercept"], *model["coefficients"]])):
                return cls()
            return cls(model, hashlib.sha256(raw).hexdigest())
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            return cls()

    @property
    def status(self):
        return "experimental_ready" if self.model is not None else "model_not_ready"

    def recommend(self, request):
        result = {"predictionTarget": PREDICTION_TARGET, "targetCorrectness": TARGET, "modelVersion": self.version}
        if self.model is None:
            return {**result, "status": "model_not_ready"}
        lesson = request.lessonId
        if lesson not in SELECTABLE or any(r.lessonId not in SELECTABLE for r in request.history):
            return {**result, "status": "model_not_ready", "reasonCode": "unsupported_lesson"}
        if not request.history:
            return {**result, "status": "insufficient_history", "reasonCode": "easy_pass_required"}
        last = request.history[-1]
        if last.lessonId != lesson or last.difficulty != "easy" or not last.verifiedPassed:
            return {**result, "status": "insufficient_history", "reasonCode": "easy_pass_required"}

        history = [r.model_dump() for r in request.history]
        game_history = [r for r in history if r["lessonId"] == lesson]
        actions = action_features(history, history[-1])
        probabilities = {}
        try:
            for level in LEVELS:
                values = features(history, game_history, history[-1], lesson, level) + actions
                logit = self.model["intercept"] + math.fsum(
                    w*v for w, v in zip(self.model["coefficients"], values, strict=True))
                if not math.isfinite(logit):
                    raise ArithmeticError("Nonfinite completion logit")
                exp = math.exp(-abs(logit))
                probabilities[level] = 1 / (1 + exp) if logit >= 0 else exp / (1 + exp)
        except ArithmeticError:
            return {**result, "status": "temporarily_unavailable"}
        return {**result, "status": "ready", "mediumProbability": probabilities["medium"],
                "hardProbability": probabilities["hard"],
                "recommendedDifficulty": min(LEVELS, key=lambda level: abs(probabilities[level] - TARGET))}
