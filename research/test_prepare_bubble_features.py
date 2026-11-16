import copy
import hashlib
import hmac
import unittest

from export_game_observations import question_id
from prepare_bubble_features import build_feature_dataset, join_before_boards


KEY = bytes(range(32))


def pseudonym(kind, value):
    return hmac.new(KEY, f'{kind}:{value}'.encode(), hashlib.sha256).hexdigest()


def fixture(uid, sequence, response):
    before = {'items': [{'value': 3, 'id': 'unused'}, {'value': 1}], 'pair': 0, 'end': 1, 'pass': 1}
    row = dict(learnerId=pseudonym('learner', uid), attemptId=pseudonym('attempt', uid+'-a'),
        sequence=sequence, lessonId='bubble', activity='minigame', isQa=False,
        encodingVersion='bubble-board-v1', kcId='bubble.next_swap.v1', response=response,
        questionId=question_id(before), rawServerVerified=True)
    evaluation = dict(before=before, after={'private': 'ignored'}, correct=bool(response),
        firstResponse=True, kcId=row['kcId'], serverVerified=True)
    return row, (uid, uid+'-a', sequence, evaluation)


class FeatureSnapshotTests(unittest.TestCase):
    def test_identity_join_preserves_frozen_order_and_excludes_extra_events(self):
        one, raw_one = fixture('a', 1, 0)
        two, raw_two = fixture('a', 4, 1)
        _, extra = fixture('new', 1, 1)
        result, excluded = join_before_boards([one, two], [raw_two, extra, raw_one], KEY)
        self.assertEqual([r['sequence'] for r in result], [1, 4])
        self.assertEqual([r['response'] for r in result], [0, 1])
        self.assertEqual(excluded, 1)
        self.assertEqual(set(result[0]['before']['items'][0]), {'value'})
        self.assertNotIn('after', result[0])

    def test_rejects_changed_label_board_verification_and_missing_event(self):
        row, raw = fixture('a', 1, 0)
        for field, value in [('correct', True), ('serverVerified', None), ('firstResponse', False)]:
            changed = copy.deepcopy(raw)
            changed[3][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                join_before_boards([row], [changed], KEY)
        changed = copy.deepcopy(raw)
        changed[3]['before']['items'][0]['value'] = 4
        with self.assertRaises(ValueError):
            join_before_boards([row], [changed], KEY)
        with self.assertRaises(ValueError):
            join_before_boards([row], [], KEY)

    def test_rejects_duplicates_and_wrong_activity(self):
        row, raw = fixture('a', 1, 0)
        for observations, db_rows in [([row, row], [raw]), ([row], [raw, raw]),
                                      ([{**row, 'activity':'supplementary'}], [raw])]:
            with self.assertRaises(ValueError):
                join_before_boards(observations, db_rows, KEY)

    def test_preserves_splits_targets_and_uses_train_only_prior(self):
        observations, raw = [], []
        split_labels = {'train': [1, 0, 1], 'validation': [1, 1], 'test': [0, 0]}
        assignments, original = {}, {}
        for split, labels in split_labels.items():
            uid = pseudonym('learner', split)
            assignments[uid] = split
            original[split] = [{'learnerId':uid, 'responses':labels}]
            for sequence, label in enumerate(labels, 1):
                row, item = fixture(split, sequence, label)
                observations.append(row)
                raw.append(item)
        enriched, _ = join_before_boards(observations, raw, KEY)
        metadata = {'sequenceLength':200, 'splitSeed':42,
                    'splits':{s:{'scoredTargets':len(y)-1} for s,y in split_labels.items()}}
        records, result = build_feature_dataset(enriched, metadata, assignments, original)
        self.assertEqual(result['trainPriorProbability'], .5)
        self.assertEqual(result['featureCount'], 35)
        self.assertEqual([records[s][0]['responses'] for s in original], list(split_labels.values()))
        self.assertEqual(result['splits']['test']['incorrectTargets'], 1)
        # Deliberately changing a frozen target is detected before an experiment can run.
        changed = copy.deepcopy(original)
        changed['train'][0]['responses'][1] = 1
        with self.assertRaises(ValueError):
            build_feature_dataset(enriched, metadata, assignments, changed)


if __name__ == '__main__':
    unittest.main()
