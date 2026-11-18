import copy
import unittest
from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient

from app import app
from bubble_linear_tutor import board_question_id
from bubble_task_types import question_id
from model_registry import ModelBinding, ModelRegistry
from tutor import Tutor


KC = 'bubble.next_swap.v1'


def board(values):
    return dict(items=[dict(value=v) for v in values], pair=0, end=len(values)-1, **{'pass': 1})


class TaskTypeServingTests(unittest.TestCase):
    def setUp(self):
        self.before = board([5, 1, 4, 2, 3])
        self.shifted = board([15, 11, 14, 12, 13])
        self.history = [dict(questionId=board_question_id(self.shifted), kcId=KC, response=0, before=self.shifted)]
        self.candidates = [dict(id='bubble-5-v2', questionId=board_question_id(self.before), kcId=KC, before=self.before)]
        self.tutor = Tutor()
        self.tutor.question_encoder = question_id
        self.tutor.manifest = dict(architecture='simplekt', modelVersion='unit-fixture',
            historyScope='minigame', sequenceLength=200, questionVocab={question_id(self.before): 0},
            kcVocab={KC: 0}, outputName='probabilities', deploymentPurpose='experimental_game_training')
        self.tutor.session = Mock()
        self.tutor.session.run.return_value = [np.array([[.4, .71]])]
        self.tutor.experimental = True
        self.tutor.reason = 'experimental_ready'

    def test_unseen_raw_board_uses_trained_type_and_preserves_external_candidate_identity(self):
        result = self.tutor.recommend(self.history, self.candidates, history_scope='minigame')
        self.assertEqual('ready', result['status'])
        self.assertEqual(1, result['historyUsed'])
        self.assertEqual(0, result['historySkipped'])
        self.assertEqual([dict(exerciseId='bubble-5-v2', questionId=self.candidates[0]['questionId'],
            kcId=KC, predictedCorrectness=.71)], result['candidatePredictions'])
        feed = self.tutor.session.run.call_args.args[1]
        np.testing.assert_array_equal(feed['qseqs'], [[0]])
        np.testing.assert_array_equal(feed['rseqs'], [[0]])

    def test_missing_or_unsupported_history_is_disclosed_without_synthetic_answers(self):
        old = dict(questionId='old-board', kcId=KC, response=1)
        result = self.tutor.recommend([old] + self.history, self.candidates, history_scope='minigame')
        self.assertEqual(1, result['historySkipped'])
        self.assertEqual(1, result['historyUsed'])
        self.assertEqual('no_known_history', self.tutor.recommend([old], self.candidates,
            history_scope='minigame')['reasonCode'])

    def test_hash_mismatch_and_out_of_domain_candidate_are_rejected(self):
        mismatch = copy.deepcopy(self.candidates)
        mismatch[0]['before'] = self.shifted
        result = self.tutor.recommend(self.history, mismatch, history_scope='minigame')
        self.assertEqual('unsupported_candidate_board', result['reasonCode'])
        unsupported = board([4, 1, 3, 2])
        candidate = dict(id='old', questionId=board_question_id(unsupported), kcId=KC, before=unsupported)
        result = self.tutor.recommend(self.history, [candidate], history_scope='minigame')
        self.assertEqual('unsupported_candidate_board', result['reasonCode'])
        self.tutor.session.run.assert_not_called()

    def test_http_preserves_pass_alias_and_discloses_model_quality(self):
        registry = ModelRegistry([ModelBinding('bubble', 'bubble-board-v1', 'first_swap_opportunity',
            ['bubble'], self.tutor)])
        with TestClient(app) as client:
            client.app.state.tutor = registry
            response = client.post('/v1/recommendations', json=dict(schemaVersion=1, lessonId='bubble',
                historyScope='minigame', history=self.history, candidates=self.candidates))
            self.assertEqual(200, response.status_code)
            result = response.json()
            self.assertEqual('ready', result['status'])
            self.assertTrue(result['experimental'])
            self.assertFalse(result['qualityValidated'])
            self.assertEqual('experimental_game_training', result['deploymentPurpose'])


if __name__ == '__main__':
    unittest.main()
