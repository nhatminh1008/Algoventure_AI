import math
import unittest

from train_game_completion import (
    ACTION_HISTORY_FEATURES, CONTEXT_FEATURES, HISTORY_FEATURES, examples, learner_folds, run,
)


def attempt(key, difficulty, start, end, receipt, *, passed=True, lesson="bubble"):
    def timestamp(second):
        return f"2026-11-25T09:00:{second:02d}+00:00"

    return {
        "attemptId": key, "learnerId": "learner", "lessonId": lesson,
        "playUnit": "selectable_difficulty", "source": "map", "engineVersion": "bubble-v1",
        "difficulty": difficulty, "startedAt": timestamp(start), "terminalAt": timestamp(end),
        "terminalReceivedAt": timestamp(receipt), "verifiedPassed": passed, "afterEasyPass": difficulty != "easy",
        "verifiedMistakes": 0, "issuedTimeLimitSeconds": 10, "reportedActiveMs": 1000,
    }


class GameCompletionTrainingTests(unittest.TestCase):
    def test_first_choice_uses_only_data_available_at_easy_completion(self):
        easy = attempt("easy", "easy", 1, 2, 3)
        played_between = attempt("other", "easy", 4, 5, 5, lesson="bfs")
        target = attempt("target", "medium", 7, 8, 9, passed=False)
        retry = attempt("retry", "hard", 12, 13, 14)
        first, later = examples([retry, played_between, target, easy])
        index = len(CONTEXT_FEATURES) + HISTORY_FEATURES.index("curriculumAttempts")
        self.assertTrue(first["firstChoice"])
        self.assertAlmostEqual(first["features"][0][index], math.log1p(1))
        self.assertFalse(later["firstChoice"])
        self.assertAlmostEqual(later["features"][1][index], math.log1p(3))

    def test_late_easy_upload_cannot_supply_historical_features(self):
        easy = attempt("easy", "easy", 1, 2, 9)
        target = attempt("target", "medium", 7, 8, 10)
        self.assertEqual(examples([target, easy]), [])

    def test_action_history_uses_only_verified_attempts_available_at_each_decision(self):
        easy = attempt("easy", "easy", 1, 2, 3)
        between = attempt("between", "easy", 4, 5, 6, lesson="bfs")
        late = attempt("late", "easy", 1, 2, 17, lesson="bfs")
        first_target = attempt("first-target", "medium", 7, 8, 9, passed=False)
        retry = attempt("retry", "hard", 12, 13, 14)
        rows = [easy, between, late, first_target, retry]
        for row, (correct, incorrect) in zip(rows, [(2, 1), (0, 3), (99, 0), (1, 1), (0, 99)]):
            row.update(verifiedFirstCorrect=correct, verifiedFirstIncorrect=incorrect)
        first, later = examples(rows, action_history=True)
        for candidate in first["features"]:
            self.assertEqual(candidate[-3:], [math.log1p(3), 3 / 5, 3 / 5])
        for candidate in later["features"]:
            self.assertEqual(candidate[-3:], [math.log1p(3), 3 / 5, 4 / 10])
        for base, enriched in zip(examples(rows), (first, later)):
            self.assertEqual(base["features"], [candidate[:-3] for candidate in enriched["features"]])

    def test_action_history_requires_real_counts_and_handles_zero_responses(self):
        easy = attempt("easy", "easy", 1, 2, 3)
        target = attempt("target", "medium", 7, 8, 9)
        rows = [easy, target]
        default = examples(rows)
        with self.assertRaisesRegex(ValueError, "re-export"):
            examples(rows, action_history=True)
        for row in rows:
            row.update(verifiedFirstCorrect=0, verifiedFirstIncorrect=0)
        self.assertEqual(examples(rows), default)
        self.assertEqual(examples(rows, action_history=True)[0]["features"][0][-3:], [0.0, 0.5, 0.5])
        for invalid in (-1, False, 1.5, None):
            easy["verifiedFirstCorrect"] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                examples(rows, action_history=True)

    def test_action_history_artifact_feature_order_and_context_baseline(self):
        attempts = []
        for i in range(6):
            easy = attempt("easy", "easy", 1, 2, 3)
            target = attempt("target", "medium", 7, 8, 9, passed=i >= 3)
            for row in (easy, target):
                row.update(learnerId=str(i), verifiedFirstCorrect=i, verifiedFirstIncorrect=5-i)
            attempts.extend([easy, target])
        baseline, original = run(examples(attempts))
        extended = examples(attempts, action_history=True)
        evaluation, model = run(extended, action_history=True)
        self.assertEqual(model["featureNames"], original["featureNames"] + ACTION_HISTORY_FEATURES)
        self.assertEqual(len(model["coefficients"]), len(model["featureNames"]))
        self.assertEqual(baseline["results"]["lessonAndDifficulty"], evaluation["results"]["lessonAndDifficulty"])
        with self.assertRaisesRegex(ValueError, "dimensions"):
            run(extended)

    def test_folds_keep_all_attempts_of_a_learner_together(self):
        rows = [{"learner": str(index), "passed": index >= 3} for index in range(7)]
        rows += [{"learner": str(index), "passed": True} for index in range(7)]
        folds = learner_folds(rows)
        self.assertEqual(set.union(*folds), {str(index) for index in range(7)})
        self.assertEqual(sum(map(len, folds)), 7)
        self.assertTrue(all(len(fold & {"0", "1", "2"}) == 1 for fold in folds))


if __name__ == "__main__":
    unittest.main()
