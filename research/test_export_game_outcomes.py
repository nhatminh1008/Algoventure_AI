import unittest

from export_game_outcomes import evidence, export, unit


def attempt(**changes):
    row = dict(user="account-A", attempt="attempt-A", lesson="bfs", role="2", qa=False,
               guest=False, mode="play", activity=None, engine="gameplay-v1", source="map",
               assignment=None, recipient=False, difficulty="medium", stage=1, sortOrder=None,
               reportedTimingVersion=None, challenge="challenge-A", issuedAt="2026-01-01T00:00:00+00:00",
               course=None, mapStage=None, stageLimits=None, limitSeconds=100,
               started="2026-01-01T00:00:00+00:00", received="2026-01-01T00:03:00+00:00",
               status="timed_out", lastKind="timed_out", lastAt="2026-01-01T00:01:00+00:00",
               lastReceived="2026-01-01T00:04:00+00:00", elapsedMs=60000, activeMs=30000,
               mistakes=4, ungraded=0, unverifiedMoves=0, boundaries=0, pauses=0, validPauses=True, pausedMs=0,
               eventIntegrity=True, outcome=None,
               goalVerified=None, terminalScore=False, legacyStars=None, receiptMatch=None, ambiguousReceipt=False)
    return dict(row, **changes)


class AttemptOutcomesTest(unittest.TestCase):
    def test_first_response_counts_preserve_measured_zero_and_missing_legacy_fields(self):
        for fields, expected in (({}, (None, None)), (dict(verifiedFirstCorrect=3, verifiedFirstIncorrect=0), (3, 0))):
            with self.subTest(fields=fields):
                [row], _ = export([attempt(mistakes=4, **fields)], b"x" * 32, {"bfs"})
                self.assertEqual((row["verifiedFirstCorrect"], row["verifiedFirstIncorrect"]), expected)
                self.assertEqual(row["verifiedMistakes"], 4)

    def test_legacy_timeout_corroboration_keeps_rule_and_labels_distinct(self):
        [row], report = export([attempt()], b"x" * 32, {"bfs"})
        self.assertIsNone(row["verifiedPassed"])
        self.assertIs(row["researchPassed"], False)
        self.assertIsNone(row["reportedTimingVersion"])
        self.assertEqual(report["evidenceTiers"], {"corroborated": 1})
        self.assertNotIn("account-A", str(row))
        self.assertNotIn("challenge-A", str(row))

    def test_reported_negative_does_not_override_uncertain_timing_or_data(self):
        for changes in (dict(mistakes=2), dict(activeMs=None), dict(challenge=None),
                        dict(ungraded=1), dict(boundaries=1), dict(pauses=1), dict(validPauses=False),
                        dict(pausedMs=32000), dict(eventIntegrity=False),
                        dict(issuedAt="2026-01-01T00:03:59+00:00"), dict(reportedTimingVersion=2),
                        dict(stageLimits=[100, 200, 300]), dict(lastKind="completed")):
            with self.subTest(**changes):
                self.assertEqual(evidence(attempt(**changes), "selectable_difficulty")[0], "unlabelled")

    def test_only_coherent_versioned_evidence_overrides_legacy_derivation(self):
        outcome = dict(schemaVersion=1, status="timed_out", verified=True, evidence="issued_timeout_replay")
        self.assertEqual(evidence(attempt(outcome=outcome), "sequential_stage"), ("verified", "issued_timeout_replay"))
        for invalid in (dict(verified=False), dict(verified=1), dict(status="completed"), dict(schemaVersion=2),
                        dict(evidence="client_only")):
            with self.subTest(**invalid):
                self.assertEqual(evidence(attempt(outcome=dict(outcome, **invalid)), "selectable_difficulty")[0],
                                 "unlabelled")

    def test_official_zero_star_result_wins_over_goal_replay_and_receipt(self):
        failed = attempt(lastKind="completed", status="completed", goalVerified=True, legacyStars=0, receiptMatch=1)
        self.assertEqual(evidence(failed, "sequential_stage"), ("unlabelled", "conflicting_pass_evidence"))
        failed["outcome"] = dict(schemaVersion=1, status="completed", verified=True, evidence="issued_completion_replay")
        self.assertEqual(evidence(failed, "sequential_stage"), ("unlabelled", "conflicting_pass_evidence"))

    def test_bubble_legacy_label_checks_issued_clock_and_mistake_rule(self):
        bubble = attempt(lesson="bubble", engine="bubble-v1", status="completed", lastKind="completed", mistakes=0)
        self.assertEqual(evidence(bubble, "selectable_difficulty")[0], "verified")
        for invalid in (dict(mistakes=5), dict(unverifiedMoves=1), dict(issuedAt=None), dict(pausedMs=1000)):
            with self.subTest(**invalid):
                self.assertEqual(evidence(dict(bubble, **invalid), "selectable_difficulty")[0], "unlabelled")

    def test_unknown_and_nonterminal_outcomes_stay_unlabelled(self):
        for status in ("abandoned", "in_progress"):
            row = attempt(status=status, lastKind="action" if status == "in_progress" else status)
            self.assertEqual(evidence(row, "selectable_difficulty")[0], "unlabelled")

    def test_resolved_map_stage_whole_course_classroom_and_single_units(self):
        self.assertEqual(unit(attempt(lesson="matrix", course="plan", mapStage=2, difficulty="easy")), ("sequential_stage", 2))
        self.assertEqual(unit(attempt(lesson="tree-bfs")), ("whole_course", None))
        self.assertEqual(unit(attempt(lesson="tree-bfs", source="classroom")), ("assigned_course", None))
        self.assertEqual(unit(attempt(lesson="matrix", challenge=None)), ("unknown_course_unit", None))
        self.assertEqual(unit(attempt(lesson="stack-peek")), ("single_stage", 1))
        self.assertEqual(unit(attempt(lesson="linked-reversal", stage=3)), ("sequential_stage", 3))
        self.assertEqual(unit(attempt(lesson="new-lesson")), ("unknown", None))

    def test_after_easy_uses_terminal_time_and_same_person_lesson(self):
        easy = attempt(attempt="easy", difficulty="easy", status="completed", lastKind="completed",
                       legacyStars=2, received="2026-01-01T01:00:00+00:00")
        after = attempt(attempt="after", started="2026-01-01T00:01:01+00:00", lastAt="2026-01-01T00:02:00+00:00")
        data = [after, dict(after, user="other"), dict(after, lesson="dfs", attempt="different"),
                dict(after, attempt="overlap", started="2026-01-01T00:00:59+00:00"), easy]
        rows, report = export(data, b"x" * 32, {"bfs", "dfs"})
        self.assertEqual(report["afterEasyPass"]["attempts"], 1)
        self.assertEqual(report["afterEasyVerified"]["attempts"], 0)
        self.assertEqual(sum(row["afterEasyPass"] for row in rows), 1)

    def test_only_normal_learners_and_matching_classroom_recipients_included(self):
        shared = dict(source="classroom", assignment="assignment-A")
        classroom = attempt(**shared, recipient=True, status="completed", lastKind="completed", receiptMatch=2)
        rows, report = export([classroom, attempt(**shared), attempt(role="1"), attempt(guest=True), attempt(qa=True),
                               attempt(mode="demo"), attempt(activity="supplementary")], b"x" * 32, {"bfs"})
        self.assertEqual(len(rows), 1)
        self.assertNotIn("assignment-A", str(rows[0]))
        self.assertEqual(rows[0]["receiptMatch"], "unique_challenge")
        self.assertTrue(rows[0]["verifiedPassed"])
        self.assertEqual(sum(report["excluded"].values()), 6)

    def test_duplicates_abort_instead_of_counting_one_attempt_twice(self):
        with self.assertRaisesRegex(ValueError, "Duplicate attempt"):
            export([attempt(), attempt()], b"x" * 32, {"bfs"})


if __name__ == "__main__":
    unittest.main()
