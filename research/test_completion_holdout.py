import math
import unittest
from unittest.mock import Mock

import numpy as np

from completion_holdout import evaluate_holdout


def row(learner, difficulty, passed, first=True):
    return {
        "learner": learner, "difficulty": difficulty, "passed": passed, "firstChoice": first,
        "features": [[0, math.log(1.5)], [1, math.log(7 / 3)]],
    }


def metrics(rows, labels, scores):
    assert len(rows) == len(labels) == len(scores)
    return {"passed": int(labels.sum()), "mean": float(scores.mean()) if len(scores) else None}


class CompletionHoldoutTests(unittest.TestCase):
    def setUp(self):
        self.model = {"candidates": ["medium", "hard"], "targetProbability": 0.7,
                      "coefficients": [0.0, 1.0], "intercept": 0.0}
        self.dev = [row("d1", "medium", 1), row("d1", "medium", 1), row("d2", "hard", 0)]
        context = Mock()
        context.predict_proba.side_effect = lambda x: np.tile([0.25, 0.75], (len(x), 1))
        self.fit = Mock(return_value=context)

    def test_scores_frozen_weights_on_played_level_and_fits_only_dev_context(self):
        test = [row("t1", "medium", 1), row("t2", "hard", 0), row("t2", "hard", 1, first=False)]
        report = evaluate_holdout(self.dev, test, self.model, self.fit, metrics, 1)
        self.fit.assert_called_once()
        values, labels = self.fit.call_args.args
        np.testing.assert_array_equal(values, [[0], [0], [1]])
        np.testing.assert_array_equal(labels, [1, 1, 0])
        self.assertEqual(report["development"]["learners"], 2)
        self.assertEqual(report["test"]["attempts"], 3)
        self.assertAlmostEqual(report["results"]["prior"]["mean"], 0.6)
        self.assertAlmostEqual(report["firstChoiceResults"]["personalized"]["mean"], 0.65)
        policy = report["firstChoiceRecommendations"]
        self.assertEqual(policy["actualDifficulty"], {"medium": 1, "hard": 1})
        self.assertEqual((policy["hard"], policy["near70"], policy["matchedActualDifficulty"]), (2, 2, 1))
        self.assertEqual(policy["matchedResults"]["passed"], 0)

    def test_overlap_fails_before_baseline_is_fit(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate_holdout(self.dev, [row("d1", "hard", 0)], self.model, self.fit, metrics, 1)
        self.fit.assert_not_called()

    def test_no_first_choices_leaves_policy_range_empty(self):
        test = [row("t", "medium", 1, first=False)]
        report = evaluate_holdout(self.dev, test, self.model, self.fit, metrics, 1)
        self.assertEqual(report["firstChoiceRecommendations"]["decisions"], 0)
        self.assertIsNone(report["firstChoiceRecommendations"]["minPredictedPass"])


if __name__ == "__main__":
    unittest.main()
