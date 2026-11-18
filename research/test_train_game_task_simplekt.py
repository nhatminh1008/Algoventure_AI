import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_game_task_simplekt import baseline, candidate_rows, metrics


class GameEvaluationTests(unittest.TestCase):
    def test_causal_baseline_does_not_use_current_or_future_response(self):
        original = [{"learnerId": "test", "responses": [1, 0, 1, 0]}]
        changed = [{"learnerId": "test", "responses": [1, 1, 0, 1]}]
        a = baseline(original, .7, True)[0]["probabilities"]
        b = baseline(changed, .7, True)[0]["probabilities"]
        self.assertEqual(a[0], b[0])
        self.assertNotEqual(a[1], b[1])
        self.assertEqual([.7] * 3, baseline(original, .7, False)[0]["probabilities"])

    def test_metrics_report_both_classes_instead_of_accuracy_only(self):
        result = metrics([0, 1], [.2, .8])
        self.assertAlmostEqual(.04, result["brier"])
        self.assertEqual(1., result["incorrectRecall"])
        self.assertEqual(1., result["balancedAccuracy"])
        with self.assertRaises(ValueError):
            metrics([0], [float("nan")])

    def test_candidate_catalog_keeps_raw_identity_and_versioned_model_type_separate(self):
        candidates = candidate_rows()
        self.assertEqual([5, 7, 8], [len(row["input"]) for row in candidates])
        for row in candidates:
            self.assertTrue(row["questionId"].startswith("bubble-board-v1:"))
            self.assertTrue(row["modelQuestionId"].startswith("bubble-task-type-v1:"))
            self.assertNotEqual(row["questionId"], row["modelQuestionId"])


if __name__ == "__main__":
    unittest.main()
