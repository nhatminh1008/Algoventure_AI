"""Enrich an immutable minigame snapshot with pre-action boards, read-only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import hmac
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from check_bubble_pilot import database_settings, DEFAULT_BACKEND_ENV
from export_game_observations import question_id


QUERY = """
SELECT a.user_id, a.client_attempt_id, i.sequence_no, i.evaluation::jsonb
FROM learning_attempts a
JOIN app_users u ON u.id=a.user_id
JOIN learning_interactions i ON i.user_id=a.user_id AND i.client_attempt_id=a.client_attempt_id
WHERE a.lesson_id='bubble' AND u.role=2 AND u.status=0
 AND a.metadata::jsonb->>'engineVersion'='bubble-v1'
 AND COALESCE(NULLIF(a.metadata::jsonb->>'activity',''),'minigame')='minigame'
 AND i.kind='move' AND i.evaluation::jsonb->>'firstResponse'='true'
 AND NOT (lower(u.email) LIKE 'qa.%%' OR lower(u.email) LIKE '%%@example.test')
ORDER BY a.received_at,a.client_attempt_id,i.sequence_no
"""


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_at(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def join_before_boards(observations, database_rows, key):
    """Join by pseudonymous event identity and verify labels/boards, never by label."""
    if len(key) != 32:
        raise ValueError('Expected original 32-byte pseudonym key')
    def pseudonym(kind, value):
        return hmac.new(key, f'{kind}:{value}'.encode(), hashlib.sha256).hexdigest()
    lookup = {}
    for uid, aid, sequence, evaluation in database_rows:
        identity = pseudonym('learner', uid), pseudonym('attempt', aid), sequence
        if identity in lookup:
            raise ValueError('Duplicate database observation')
        lookup[identity] = evaluation
    result, seen = [], set()
    for row in observations:
        if (row.get('lessonId') != 'bubble' or row.get('activity') != 'minigame'
                or row.get('isQa') is not False or row.get('encodingVersion') != 'bubble-board-v1'
                or row.get('kcId') != 'bubble.next_swap.v1' or type(row.get('response')) is not int
                or row['response'] not in (0, 1)):
            raise ValueError('Snapshot must contain compatible Bubble minigame observations only')
        identity = row['learnerId'], row['attemptId'], row['sequence']
        if identity in seen:
            raise ValueError('Duplicate snapshot event')
        seen.add(identity)
        if identity not in lookup:
            raise ValueError('Original snapshot event is no longer available in database')
        evaluation = lookup[identity]
        if (evaluation.get('firstResponse') is not True or type(evaluation.get('correct')) is not bool
                or int(evaluation['correct']) != row['response']
                or evaluation.get('kcId') != row['kcId'] or evaluation.get('serverVerified') is False
                or evaluation.get('serverVerified') != row.get('rawServerVerified')):
            raise ValueError('Original event label or verification evidence changed')
        before = evaluation['before']
        board = {'items': [{'value': item['value']} for item in before['items']],
                 'pair': before['pair'], 'end': before['end'], 'pass': before['pass']}
        if question_id(board) != row['questionId']:
            raise ValueError('Pre-action board does not match original question hash')
        result.append({**row, 'before': board})
    return result, len(lookup) - len(result)


def build_feature_dataset(enriched, original_dataset, assignments, original_splits):
    from bubble_state_features import ALL_FEATURE_NAMES, make_sequence
    grouped = defaultdict(list)
    for row in enriched:
        grouped[row['learnerId']].append(row)
    if set(grouped) != set(assignments):
        raise ValueError('Learner assignment changed')
    train_labels = [y for row in original_splits['train'] for y in row['responses'][1:]]
    if not train_labels or not 0 < sum(train_labels) < len(train_labels):
        raise ValueError('Train baseline requires both response classes')
    prior = sum(train_labels) / len(train_labels)
    sequences = {split: [] for split in ('train', 'validation', 'test')}
    for learner in sorted(grouped):
        if not 2 <= len(grouped[learner]) <= original_dataset['sequenceLength']:
            raise ValueError('This snapshot pipeline requires one 2..200 response sequence per learner')
        record = make_sequence(grouped[learner], prior)
        record['start'] = 0
        sequences[assignments[learner]].append(record)
    counts = {}
    for split, records in sequences.items():
        original = {r['learnerId']: r for r in original_splits[split]}
        if len(original) != len(records):
            raise ValueError('Split sequence count changed')
        for row in records:
            if row['responses'] != original[row['learnerId']]['responses']:
                raise ValueError('Sequence ordering or labels changed')
        labels = [y for row in records for y in row['responses'][1:]]
        counts[split] = dict(learners=len(records), sequences=len(records),
            observations=sum(len(r['responses']) for r in records), scoredTargets=len(labels),
            correctTargets=sum(labels), incorrectTargets=len(labels)-sum(labels))
        if len(labels) != original_dataset['splits'][split]['scoredTargets']:
            raise ValueError('Scoring coverage changed')
    metadata = dict(schemaVersion=1, encodingVersion='bubble-state-features-v1',
        architecture='simplekt-board-features-v1', lessonId='bubble', activity='minigame',
        featureNames=list(ALL_FEATURE_NAMES), featureCount=len(ALL_FEATURE_NAMES),
        featureScaling='Fixed mathematical board/history scales, no fitted scaler',
        featureTiming='Pre-action board and strictly preceding response history only',
        trainPriorProbability=prior, sequenceLength=original_dataset['sequenceLength'],
        splits=counts, splitSeed=original_dataset['splitSeed'],
        splitMethod='Exactly reuse original learner assignments and target ordering',
        questionIdUsedAsModelInput=False, questionOovRateNotApplicable=True,
        supplementaryObservations=0, deploymentReady=False,
        evaluationDesign='Validation selects model; previously inspected test is retrospective exploratory comparison')
    return sequences, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--key', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend-env', type=Path, default=DEFAULT_BACKEND_ENV)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Output must be a new directory')
    old_dataset = read_json(args.snapshot / 'dataset/dataset.json')
    observations_path = args.snapshot / 'observations.jsonl'
    if digest(observations_path) != old_dataset['observationsSha256']:
        raise ValueError('Original snapshot hash mismatch')
    observations = rows_at(observations_path)
    assignments = read_json(args.snapshot / 'dataset/learner-splits.json')
    old_splits = {split: rows_at(args.snapshot / f'dataset/{split}.jsonl')
                  for split in ('train', 'validation', 'test')}
    import psycopg
    try:
        with psycopg.connect(**database_settings(args.backend_env)) as conn:
            conn.read_only = True
            conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
            with conn.cursor() as cur:
                cur.execute("SET LOCAL statement_timeout='25s'")
                cur.execute('SHOW transaction_read_only')
                if cur.fetchone()[0] != 'on':
                    raise ValueError('Read-only transaction required')
                cur.execute(QUERY)
                raw = cur.fetchall()
    except psycopg.Error as error:
        raise RuntimeError(f'Database read failed (SQLSTATE {error.sqlstate or "n/a"})') from None
    enriched, extra = join_before_boards(observations, raw, args.key.read_bytes())
    sequences, metadata = build_feature_dataset(enriched, old_dataset, assignments, old_splits)
    metadata.update(createdAt=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
        sourceSnapshot=str(args.snapshot.resolve()), sourceObservationsSha256=digest(observations_path),
        originalFilesSha256={name: digest(args.snapshot/'dataset'/name) for name in
            ('train.jsonl', 'validation.jsonl', 'test.jsonl', 'vocab.json', 'dataset.json', 'learner-splits.json')},
        inputProvenanceCounts=dict(Counter(r['inputProvenance'] for r in enriched)),
        rawServerVerifiedCounts=dict(Counter(str(r['rawServerVerified']) for r in enriched)),
        additionalDatabaseEventsExcluded=extra,
        sourceCodeSha256={name:digest(Path(__file__).parent/name) for name in
            ('prepare_bubble_features.py','bubble_state_features.py')})
    args.output.mkdir(parents=True, exist_ok=False)
    for split, records in sequences.items():
        (args.output/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records), encoding='utf-8')
    (args.output/'observations.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in enriched), encoding='utf-8')
    (args.output/'learner-splits.json').write_text(json.dumps(assignments,indent=2)+'\n',encoding='utf-8')
    metadata['filesSha256']={name:digest(args.output/name) for name in
        ('train.jsonl','validation.jsonl','test.jsonl','observations.jsonl','learner-splits.json')}
    (args.output/'dataset.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(metadata,indent=2))


if __name__ == '__main__':
    main()
