import copy
import math
import unittest

from bubble_state_features import ALL_FEATURE_NAMES, FEATURE_NAMES, HISTORY_FEATURE_NAMES, board_features, make_sequence


def board(values, pair=0, end=None, pass_no=1):
    return {"items": [{"value": value} for value in values], "pair": pair,
            "end": len(values) - 1 if end is None else end, "pass": pass_no}


def rows(labels, learner="learner-a"):
    return [{"learnerId": learner, "before": board([4, 1, 3, 2]), "response": response}
            for response in labels]


class BoardFeatureTests(unittest.TestCase):
    def test_structure_generalizes_to_unseen_numeric_boards_without_ids(self):
        # A translation changes every board hash but preserves all these features.
        original = board_features(board([4, 1, 3, 2]))
        unseen = board_features(board([44, 41, 43, 42]))
        self.assertEqual(original, unseen)
        changed = board_features(board([1, 4, 3, 2]))
        self.assertNotEqual(original, changed)
        source = rows([1, 0])
        renamed = copy.deepcopy(source)
        for row in renamed:
            row.update(learnerId="never-seen-learner", questionId="new-board-id", attemptId="new-attempt")
        self.assertEqual(make_sequence(source, .7)["features"], make_sequence(renamed, .7)["features"])

    def test_duplicate_negative_and_zero_features_have_exact_meanings(self):
        result = dict(zip(FEATURE_NAMES, board_features(board([-2, 0, -2, 4]))))
        self.assertAlmostEqual(result["value_midrank_0"], 1 / 6)
        self.assertEqual(result["value_midrank_0"], result["value_midrank_2"])
        self.assertAlmostEqual(result["value_midrank_1"], 2 / 3)
        self.assertEqual(result["value_midrank_3"], 1)
        self.assertAlmostEqual(result["inversion_ratio"], 1 / 6)
        self.assertAlmostEqual(result["adjacent_inversion_ratio"], 1 / 3)
        self.assertAlmostEqual(result["equal_pair_ratio"], 1 / 6)
        self.assertEqual(result["duplicate_fraction"], .25)
        self.assertEqual(result["negative_fraction"], .5)
        self.assertEqual(result["zero_fraction"], .25)
        self.assertAlmostEqual(result["current_pair_rank_gap"], -.5)
        self.assertAlmostEqual(result["current_pair_absolute_gap"], 2 / 198)
        equal = dict(zip(FEATURE_NAMES, board_features(board([0, 0]))))
        self.assertEqual(equal["value_midrank_0"], .5)
        self.assertEqual(equal["inversion_ratio"], 0)
        self.assertEqual(equal["equal_pair_ratio"], 1)

    def test_fixed_bounds_padding_and_active_span(self):
        self.assertEqual(len(FEATURE_NAMES), 29)
        self.assertEqual(len(HISTORY_FEATURE_NAMES), 6)
        self.assertEqual(len(ALL_FEATURE_NAMES), len(set(ALL_FEATURE_NAMES)))
        self.assertLessEqual(len(ALL_FEATURE_NAMES), 40)
        result = board_features(board([99, -99]))
        self.assertEqual(result[2:8], [0.0] * 6)
        self.assertEqual(result[8:16], [1.0, 1.0] + [0.0] * 6)
        self.assertEqual(result[FEATURE_NAMES.index("current_pair_absolute_gap")], 1)
        for snapshot in (board([99, -99]), board(list(range(-4, 4)), pair=3, end=5, pass_no=1000)):
            result = dict(zip(FEATURE_NAMES, board_features(snapshot)))
            for name, value in result.items():
                self.assertTrue(math.isfinite(value))
                self.assertLessEqual(value, 1)
                self.assertGreaterEqual(value, -1 if name == "current_pair_rank_gap" else 0)
        self.assertEqual(result["active_span_fraction"], 3 / 8)
        self.assertEqual(result["pass_fraction"], 1)

    def test_reject_malformed_boards_and_nonfinite_values(self):
        malformed = [None, [], {}, board([1]), board(list(range(9))), board([True, 1]),
                     board([1.0, 2]), board([math.nan, 1]), board([math.inf, 1]),
                     board([-100, 0]), board([0, 100]), board([1, 2], pair=-1),
                     board([1, 2], pair=1), board([1, 2], pair=True),
                     board([3, 2, 1], pair=1, end=1), board([1, 2], end=0),
                     board([1, 2], end=2), board([1, 2], pass_no=0),
                     board([1, 2], pass_no=1.5), board([1, 2], pass_no=True),
                     {"items": [None, {"value": 1}], "pair": 0, "end": 1, "pass": 1}]
        for value in malformed:
            with self.subTest(value=value), self.assertRaises(ValueError):
                board_features(value)


class HistoryFeatureTests(unittest.TestCase):
    def test_current_and_future_labels_do_not_change_current_or_past_features(self):
        original = rows([1, 0, 1, 0, 1, 1])
        expected = make_sequence(original, .7)["features"]
        for index in range(len(original)):
            changed = copy.deepcopy(original)
            for row in changed[index:]:
                row["response"] = 1 - row["response"]
            actual = make_sequence(changed, .7)["features"]
            self.assertEqual(expected[:index + 1], actual[:index + 1])
        self.assertEqual(original, rows([1, 0, 1, 0, 1, 1]))

    def test_only_past_labels_affect_history_and_never_board_features(self):
        original = rows([1, 0, 1])
        changed = rows([0, 0, 1])
        left = make_sequence(original, .7)["features"]
        right = make_sequence(changed, .7)["features"]
        self.assertEqual(left[0], right[0])
        self.assertNotEqual(left[1][len(FEATURE_NAMES):], right[1][len(FEATURE_NAMES):])
        for first, second in zip(left, right):
            self.assertEqual(first[:len(FEATURE_NAMES)], second[:len(FEATURE_NAMES)])
        poisoned = copy.deepcopy(original)
        for row in poisoned:
            row.update(after=board([1, 2, 3, 4]), correct=False, action="swap", automaticComparisons=99,
                       time=999999, futureResponse=0)
        self.assertEqual(make_sequence(original, .7), make_sequence(poisoned, .7))

    def test_prior_and_recent_history_are_smoothed_from_earlier_labels(self):
        result = make_sequence(rows([0, 0, 1, 1, 1, 1, 1]), .6)
        histories = [dict(zip(HISTORY_FEATURE_NAMES, row[len(FEATURE_NAMES):])) for row in result["features"]]
        self.assertEqual(result["responses"], [0, 0, 1, 1, 1, 1, 1])
        self.assertEqual(result["learnerId"], "learner-a")
        self.assertEqual(histories[0]["history_smoothed_correctness"], .6)
        self.assertEqual(histories[0]["history_previous_response"], .6)
        self.assertEqual(histories[0]["history_log_count"], 0)
        self.assertEqual(histories[1]["history_smoothed_correctness"], .5)
        self.assertEqual(histories[2]["history_error_streak"], .1)
        self.assertEqual(histories[3]["history_steps_since_error"], .05)
        self.assertEqual(histories[6]["history_last_five_smoothed_correctness"], .7)
        self.assertAlmostEqual(histories[6]["history_smoothed_correctness"], 7 / 11)

    def test_history_caps_and_new_learner_start(self):
        wrong = make_sequence(rows([0] * 202), 1.0)["features"][-1]
        correct = make_sequence(rows([1] * 202), 0.0)["features"][-1]
        wrong_history = dict(zip(HISTORY_FEATURE_NAMES, wrong[len(FEATURE_NAMES):]))
        correct_history = dict(zip(HISTORY_FEATURE_NAMES, correct[len(FEATURE_NAMES):]))
        self.assertEqual(wrong_history["history_log_count"], 1)
        self.assertEqual(wrong_history["history_error_streak"], 1)
        self.assertEqual(wrong_history["history_steps_since_error"], 0)
        self.assertEqual(correct_history["history_steps_since_error"], 1)
        self.assertEqual(correct_history["history_error_streak"], 0)
        self.assertEqual(make_sequence(rows([0], "another"), .7)["features"], make_sequence(rows([1]), .7)["features"])

    def test_invalid_rows_labels_priors_and_mixed_learners_reject(self):
        for prior in (None, True, -.01, 1.01, math.nan, math.inf, "0.7"):
            with self.subTest(prior=prior), self.assertRaises(ValueError):
                make_sequence(rows([1]), prior)
        malformed = [[], None, [None], rows([True]), rows([.0]), rows([2]), rows([-1]),
                     rows([1], ""), rows([1], " "), rows([1]) + rows([1], "another")]
        missing_board = rows([1])
        del missing_board[0]["before"]
        malformed.append(missing_board)
        for value in malformed:
            with self.subTest(value=value), self.assertRaises(ValueError):
                make_sequence(value, .7)


if __name__ == "__main__":
    unittest.main()
