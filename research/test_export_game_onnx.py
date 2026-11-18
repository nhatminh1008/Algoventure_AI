import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from export_game_onnx import serving_metadata


class ServingMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "observations.jsonl"
        self.path.write_text('\n'.join(json.dumps({"activity": activity}) for activity in
                                      ("minigame", "supplementary")) + '\n', encoding="utf-8")
        self.dataset = dict(
            encodingVersion="bubble-board-v1", predictionTarget="first_swap_opportunity",
            observationsSha256=hashlib.sha256(self.path.read_bytes()).hexdigest(),
            splits={"train": {"learners": 1, "observations": 59},
                    "validation": {"learners": 0}, "test": {"learners": 0}})
        self.run = {"trainingSequences": 1, "optimizerSteps": 2}

    def test_mixed_history_scope_preserves_training_limits(self):
        result = serving_metadata(self.run, self.dataset, self.path, "all_verified_bubble")
        self.assertEqual("all_verified_bubble", result["historyScope"])
        self.assertEqual({"minigame": 1, "supplementary": 1}, result["sourceActivityCounts"])
        self.assertEqual(2, result["trainingSummary"]["optimizerSteps"])
        self.assertEqual(0, result["trainingSummary"]["testLearners"])
        self.assertEqual("integration_pilot", result["deploymentPurpose"])

    def test_minigame_scope_cannot_relabel_supplementary_training(self):
        with self.assertRaisesRegex(ValueError, "scope does not cover"):
            serving_metadata(self.run, self.dataset, self.path, "minigame")

    def test_scope_requires_original_hash_bound_observations(self):
        with self.assertRaisesRegex(ValueError, "requires the original"):
            serving_metadata(self.run, self.dataset, None, "all_verified_bubble")
        self.path.write_text('{"activity":"minigame"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Observations changed"):
            serving_metadata(self.run, self.dataset, self.path, "all_verified_bubble")


if __name__ == "__main__":
    unittest.main()
