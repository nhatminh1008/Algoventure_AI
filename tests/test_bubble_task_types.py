import copy
import unittest

from bubble_task_types import QUESTION_ENCODING, question_id, task_descriptor


def board(values=(5, 1, 4, 2, 3), pair=0, end=None, pass_number=1):
    return {"items": [{"value": value} for value in values], "pair": pair,
            "end": len(values) - 1 if end is None else end, "pass": pass_number}


class BubbleTaskTypesTests(unittest.TestCase):
    def test_deterministic_and_invariant_to_strictly_increasing_value_relabelling(self):
        before = board()
        renamed = board((-10, -50, -20, -40, -30))
        self.assertEqual(question_id(before), question_id(renamed))
        self.assertEqual((5, "initial", "left", "high"), task_descriptor(before))
        self.assertTrue(question_id(before).startswith(QUESTION_ENCODING + ":"))
        self.assertEqual(question_id(before), question_id(copy.deepcopy(before)))

    def test_position_and_inversion_buckets_have_fixed_boundaries(self):
        self.assertEqual((5, "initial", "left", "low"), task_descriptor(board((2, 1, 3, 4, 5))))
        self.assertNotEqual(question_id(board()), question_id(board(pass_number=2)))
        self.assertEqual("right", task_descriptor(board((1, 2, 3, 5, 4), pair=3))[2])

    def test_rejects_unsupported_or_malformed_boards(self):
        cases = [board((4, 1, 3, 2)), board((3, 1, 3, 2, 4)), board((1, 2, 3, 4, 5)),
                 board((100, 1, 4, 2, 3)), board((True, 1, 4, 2, 3)),
                 board(pair=-1), board(pair=4), board(end=5), board(pass_number=0),
                 board(pass_number=True), board(pass_number=5)]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                question_id(value)


if __name__ == "__main__":
    unittest.main()
