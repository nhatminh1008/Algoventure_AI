import math
import unittest

from train_game_completion import CONTEXT_FEATURES, HISTORY_FEATURES, examples, learner_folds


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

    def test_folds_keep_all_attempts_of_a_learner_together(self):
        rows = [{"learner": str(index), "passed": index >= 3} for index in range(7)]
        rows += [{"learner": str(index), "passed": True} for index in range(7)]
        folds = learner_folds(rows)
        self.assertEqual(set.union(*folds), {str(index) for index in range(7)})
        self.assertEqual(sum(map(len, folds)), 7)
        self.assertTrue(all(len(fold & {"0", "1", "2"}) == 1 for fold in folds))


if __name__ == "__main__":
    unittest.main()
