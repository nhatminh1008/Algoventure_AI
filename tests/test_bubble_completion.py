import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app
from bubble_completion import FEATURES, TARGET


class BubbleCompletionTests(unittest.TestCase):
    def setUp(self):
        self.payload = {
            "schemaVersion": 1,
            "predictionTarget": TARGET,
            "history": [{"difficulty": "easy", "completed": True, "elapsedFraction": .4,
                         "correctMoves": 8, "incorrectMoves": 2, "firstCorrect": 7, "firstTotal": 8}],
            "candidates": ["medium", "hard"],
        }

    def test_missing_completion_model_does_not_return_probabilities(self):
        with patch.dict(os.environ, {"AI_BUBBLE_COMPLETION_MODEL": ""}), TestClient(app) as client:
            result = client.post("/v1/bubble/pass-probabilities", json=self.payload)
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json(), {"status": "model_not_ready", "predictionTarget": TARGET})

    def test_completion_artifact_scores_both_difficulties_and_requires_outcomes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "completion.json"
            model = {"schemaVersion": 1, "predictionTarget": TARGET, "featureNames": list(FEATURES),
                     "modelVersion": "unit-test", "coefficients": [-.9, *([0.] * (len(FEATURES) - 1))],
                     "intercept": 1.8,
                     "validation": {"splitBy": "learner", "status": "passed", "heldOutOutcomes": {
                         level: {"completed": 1, "timed_out": 1} for level in ("medium", "hard")}}}
            path.write_text(json.dumps(model), encoding="utf-8")
            with patch.dict(os.environ, {"AI_BUBBLE_COMPLETION_MODEL": str(path), "AI_ALLOW_EXPERIMENTAL": "true"}):
                with TestClient(app) as client:
                    result = client.post("/v1/bubble/pass-probabilities", json=self.payload).json()
                    self.assertEqual(result["status"], "ready")
                    self.assertGreater(result["probabilities"]["medium"], result["probabilities"]["hard"])
                model["validation"]["heldOutOutcomes"]["hard"]["timed_out"] = 0
                path.write_text(json.dumps(model), encoding="utf-8")
                with TestClient(app) as client:
                    self.assertEqual(client.post("/v1/bubble/pass-probabilities", json=self.payload).json()["status"],
                                     "model_not_ready")
