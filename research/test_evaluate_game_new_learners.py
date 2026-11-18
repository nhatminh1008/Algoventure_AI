import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_game_new_learners import split_new_learners


def event(learner, sequence=1):
    return dict(learnerId=learner, attemptId="attempt-" + learner, sequence=sequence,
                response=1, questionId="frozen", kcId="kc", before={"pair": 0})


class NewLearnerEvaluationTests(unittest.TestCase):
    def test_known_learners_are_excluded_even_when_their_event_is_new(self):
        old = [event("known")]
        current = old + [event("known", 2), event("new")]
        grouped, excluded, new_old_events = split_new_learners(old, current)
        self.assertEqual({"new"}, set(grouped))
        self.assertEqual({"known"}, excluded)
        self.assertEqual(1, new_old_events)

    def test_changed_or_missing_old_events_fail_closed(self):
        old = [event("known")]
        changed = copy.deepcopy(old)
        changed[0]["response"] = 0
        for current in (changed, [event("different-key")]):
            with self.subTest(current=current):
                with self.assertRaises(ValueError):
                    split_new_learners(old, current)


if __name__ == "__main__":
    unittest.main()
