import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app
from game_completion import CompletionRecommendationRequest, FEATURE_NAMES, GameCompletionPredictor
from research.completion_features import LESSONS, LEVELS, action_features, features

ENDPOINT = "/v1/completion/recommendation"
TRAINED = (Path(__file__).resolve().parents[1] / ".runtime" /
           "game-completion-20261130-214532" / "action-history" / "model.json")


def attempt(lesson, level, passed, correct, incorrect, elapsed=None):
    return dict(lessonId=lesson, difficulty=level, verifiedPassed=passed, verifiedMistakes=incorrect,
                verifiedFirstCorrect=correct, verifiedFirstIncorrect=incorrect, elapsedFraction=elapsed)


def context():
    return dict(schemaVersion=1, lessonId="bubble", history=[
        attempt("bfs", "hard", True, 4, 2, .4),
        attempt("bubble", "easy", True, 3, 1, .5),
        attempt("bubble", "medium", False, 2, 2, 1),
        attempt("bubble", "easy", True, 6, 2),
    ])


class GameCompletionServingTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "model.json"
        model = dict(schemaVersion=1, predictionTarget="attempt_pass", architecture="l2-logistic-regression",
                     status="offline_research", sourceSha256="a" * 64, lessons=LESSONS, candidates=["medium", "hard"],
                     targetProbability=.7, featureNames=FEATURE_NAMES, intercept=0., coefficients=[0.] * len(FEATURE_NAMES))
        self.path.write_text(json.dumps(model), encoding="utf-8")
        self.env = {"AI_GAME_COMPLETION_MODEL": str(self.path), "AI_ALLOW_EXPERIMENTAL": "true"}

    def test_tie_prefers_medium_and_cold_start_has_no_probability(self):
        with patch.dict(os.environ, self.env), TestClient(app) as client:
            body = context()
            ready = client.post(ENDPOINT, json=body).json()
            self.assertEqual((ready["status"], ready["recommendedDifficulty"], ready["mediumProbability"],
                              ready["hardProbability"]), ("ready", "medium", .5, .5))
            for history in ([], body["history"][:-1], [attempt("bfs", "easy", True, 5, 0)]):
                response = client.post(ENDPOINT, json={**body, "history": history}).json()
                self.assertEqual(response["status"], "insufficient_history")
                self.assertNotIn("mediumProbability", response)
            self.assertEqual(client.post(ENDPOINT, json={**body, "lessonId": "tree-bfs"}).json()["reasonCode"],
                             "unsupported_lesson")
            body["history"][-1]["verifiedFirstCorrect"] = -1
            self.assertEqual(client.post(ENDPOINT, json=body).status_code, 422)

    def test_streaming_scores_match_offline_features_for_short_and_long_histories(self):
        model = json.loads(self.path.read_bytes())
        model["coefficients"] = [math.cos(i) / 7 for i in range(len(FEATURE_NAMES))]
        predictor = GameCompletionPredictor(model)
        rows = [attempt("bubble" if i % 5 else "bfs", ("easy", "medium", "hard")[i % 3],
                        i % 7 < 2, i % 13, i % 11, .3) for i in range(2500)]
        for count, elapsed in [(0, None), (15, 0.), (2500, .6)]:
            with self.subTest(count=count, elapsed=elapsed):
                last = attempt("bubble", "easy", True, 7, 3, elapsed)
                history = [*rows[:count], last]
                request = CompletionRecommendationRequest(schemaVersion=1, lessonId="bubble", history=history)
                result = predictor.recommend(request)
                game = [row for row in history if row["lessonId"] == "bubble"]
                for level in LEVELS:
                    vector = features(history, game, last, "bubble", level) + action_features(history, last)
                    logit = math.fsum(w*v for w, v in zip(model["coefficients"], vector, strict=True))
                    exp = math.exp(-abs(logit))
                    expected = 1 / (1 + exp) if logit >= 0 else exp / (1 + exp)
                    self.assertEqual(result[level + "Probability"], expected)

    def test_unsupported_history_never_gets_silently_dropped(self):
        request = CompletionRecommendationRequest(
            schemaVersion=1, lessonId="bubble",
            history=[attempt("unknown", "easy", True, 1, 0), *context()["history"]])
        self.assertEqual(GameCompletionPredictor({}).recommend(request)["reasonCode"], "unsupported_lesson")

    def test_disabled_or_incompatible_model_is_unavailable(self):
        with patch.dict(os.environ, {**self.env, "AI_ALLOW_EXPERIMENTAL": "false"}), TestClient(app) as client:
            self.assertEqual(client.post(ENDPOINT, json=context()).json()["status"], "model_not_ready")
            self.assertEqual(client.get("/health").json()["completionLessonIds"], [])
        model = json.loads(self.path.read_bytes())
        model["featureNames"].reverse()
        self.path.write_text(json.dumps(model), encoding="utf-8")
        with patch.dict(os.environ, self.env):
            self.assertIsNone(GameCompletionPredictor.from_environment().model)

    def test_recommends_the_difficulty_closest_to_target_after_a_verified_easy_pass(self):
        model = json.loads(self.path.read_bytes())
        model["coefficients"][FEATURE_NAMES.index("hard")] = math.log(7 / 3)
        self.path.write_text(json.dumps(model), encoding="utf-8")
        body = context()
        with patch.dict(os.environ, self.env), TestClient(app) as client:
            response = client.post(ENDPOINT, json=body)
            self.assertEqual(200, response.status_code)
            result = response.json()
            self.assertEqual("ready", result["status"])
            self.assertEqual("hard", result["recommendedDifficulty"])
            self.assertEqual(.5, result["mediumProbability"])
            self.assertAlmostEqual(.7, result["hardProbability"])

            for latest in (attempt("bubble", "easy", False, 2, 4), attempt("bfs", "easy", True, 6, 0)):
                with self.subTest(latest=latest):
                    response = client.post(ENDPOINT, json={**body, "history": [*body["history"], latest]})
                    self.assertEqual(200, response.status_code)
                    result = response.json()
                    self.assertEqual("insufficient_history", result["status"])
                    self.assertEqual("easy_pass_required", result["reasonCode"])
                    for key in ("recommendedDifficulty", "mediumProbability", "hardProbability"):
                        self.assertNotIn(key, result)

    @unittest.skipUnless(TRAINED.is_file(), "Local 30 November training artifact required for frozen-score parity")
    def test_frozen_model_matches_independent_logits_for_cross_lesson_history(self):
        with patch.dict(os.environ, {**self.env, "AI_GAME_COMPLETION_MODEL": str(TRAINED)}), TestClient(app) as client:
            health = client.get("/health").json()
            self.assertEqual(health["completionModelStatus"], "experimental_ready")
            self.assertEqual(health["completionModelSha256"], "64159accdc52a1a738a0840ec5ff8be0a214fed2266f3234649d1eba49660bc2")
            self.assertEqual(health["completionLessonIds"], LESSONS)
            for level in ("medium", "hard"):
                with self.subTest(level=level):
                    key = level + "Probability"
                    result = client.post(ENDPOINT, json=context()).json()
                    self.assertEqual(result["modelVersion"], "attempt-pass-64159accdc52")
                    self.assertEqual(result["predictionTarget"], "attempt_pass")
                    self.assertEqual(result["recommendedDifficulty"], "medium")
                    self.assertAlmostEqual(result[key], {"medium": .9906267041973746, "hard": .9950345533235525}[level], places=13)
            easy = [attempt("bubble", "easy", True, 6, 2, .5)]
            single = client.post(ENDPOINT, json={**context(), "history": easy}).json()
            self.assertAlmostEqual(single["mediumProbability"], .9943233538362295, places=13)
            self.assertAlmostEqual(single["hardProbability"], .9957304760086727, places=13)


if __name__ == "__main__":
    unittest.main()
