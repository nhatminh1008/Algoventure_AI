from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from io import StringIO
import json
from pathlib import Path
import unittest

from check_bubble_pilot import EXERCISES, ORDERS, opening_result, print_report, summarize
from prepare_game_dataset import candidate_questions


CATALOG = json.loads(Path(__file__).with_name("bubble-candidates.json").read_text(encoding="utf-8"))
QUESTIONS = {row["id"]: row["questionId"] for row in candidate_questions(CATALOG)}
INPUTS = {row["id"]: row["input"] for row in CATALOG["exercises"]}
START = datetime(2026, 11, 16, tzinfo=timezone.utc)


def evaluation(exercise, correct):
    values = INPUTS[exercise]
    pair = next(i for i in range(len(values) - 1) if values[i] > values[i + 1])
    return {"opportunity": 1, "firstResponse": True, "serverVerified": True, "correct": correct,
            "kcId": "bubble.next_swap.v1", "before": {"items": [{"value": v} for v in values],
                                                     "pair": pair, "end": len(values) - 1, "pass": 1}}


class PilotAuditTests(unittest.TestCase):
    def setUp(self):
        self.roster = {slot: f"{slot.lower()}@example.invalid" for slot in ORDERS}
        self.accounts = {email: (slot, 2, 0) for slot, email in self.roster.items()}

    def test_full_balanced_schedule_counts_36_including_incorrect_openings(self):
        self.assertEqual(Counter(ORDERS.values()), Counter({
            "ABC": 2, "ACB": 2, "BAC": 2, "BCA": 2, "CAB": 2, "CBA": 2,
        }))
        rows = []
        for slot, order in ORDERS.items():
            for index, letter in enumerate(order):
                exercise = EXERCISES[letter]
                rows.append((slot, f"{slot}-{letter}", START + timedelta(minutes=index),
                             exercise, evaluation(exercise, correct=index != 0)))
        slots = summarize(self.roster, self.accounts, rows, QUESTIONS)
        report = StringIO()
        with redirect_stdout(report):
            self.assertEqual(print_report(slots), 0)
        self.assertIn("36/36", report.getvalue())
        self.assertNotIn("lệch thứ tự", report.getvalue())
        self.assertNotIn("@example.invalid", report.getvalue())

    def test_wrong_opening_survives_repeat_and_repeat_does_not_fill_another_cell(self):
        exercise = EXERCISES["A"]
        rows = [
            ("P01", "original", START, exercise, evaluation(exercise, False)),
            ("P01", "repeat", START + timedelta(minutes=1), exercise, evaluation(exercise, True)),
            ("P01", "ungraded", START + timedelta(minutes=2), EXERCISES["B"], None),
        ]
        slots = summarize(self.roster, self.accounts, rows, QUESTIONS)
        self.assertEqual(slots["P01"]["valid"][exercise], (START, "original", False))
        self.assertEqual(slots["P01"]["repeat"], 1)
        self.assertEqual(slots["P01"]["invalid"][EXERCISES["B"]], 1)
        report = StringIO()
        with redirect_stdout(report):
            self.assertEqual(print_report(slots), 1)
        self.assertIn("1/36", report.getvalue())
        self.assertIn("Thiếu mở đầu", report.getvalue())

    def test_second_opportunity_wrong_board_and_unverified_response_are_excluded(self):
        exercise = EXERCISES["A"]
        opening = evaluation(exercise, True)
        self.assertIsNone(opening_result({**opening, "opportunity": 2}, QUESTIONS[exercise]))
        self.assertIsNone(opening_result({**opening, "firstResponse": False}, QUESTIONS[exercise]))
        self.assertIsNone(opening_result({**opening, "serverVerified": False}, QUESTIONS[exercise]))
        self.assertIsNone(opening_result(opening, QUESTIONS[EXERCISES["B"]]))
