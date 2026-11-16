"""Opt-in serving for the frozen Bubble structural/history logistic artifact."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from research import bubble_state_features as features
from tutor import POLICY, TARGET, choose_target_correctness, unavailable

ARCHITECTURE = 'bubble-logistic-features-v1'
ENCODING = 'bubble-board-v1'
KC = 'bubble.next_swap.v1'
QUESTION = re.compile(r'bubble-board-v1:[0-9a-f]{64}')


def board_question_id(before):
    features.board_features(before)  # Validate the same domain as training.
    values = ','.join(str(item['value']) for item in before['items'])
    canonical = f"{values}|{before['pair']}|{before['end']}|{before['pass']}"
    return ENCODING + ':' + hashlib.sha256(canonical.encode('utf-8')).hexdigest()


def next_features(responses, before, prior):
    """Identical to make_sequence's final row; historical boards are unnecessary."""
    if any(type(value) is not int or value not in (0, 1) for value in responses):
        raise ValueError('Invalid history response')
    result = features.board_features(before)
    count = len(responses)
    recent = responses[-5:]
    error_streak = steps_since_error = 0
    for response in reversed(responses):
        if response != 0:
            break
        error_streak += 1
    for response in reversed(responses):
        if response != 1:
            break
        steps_since_error += 1
    result += [
        (sum(responses) + features.PRIOR_STRENGTH * prior) / (count + features.PRIOR_STRENGTH),
        float(responses[-1]) if responses else prior,
        (sum(recent) + features.PRIOR_STRENGTH * prior) / (len(recent) + features.PRIOR_STRENGTH),
        math.log1p(min(count, features.HISTORY_COUNT_CAP)) / math.log1p(features.HISTORY_COUNT_CAP),
        min(error_streak, features.STREAK_CAP) / features.STREAK_CAP,
        min(steps_since_error, features.STREAK_CAP) / features.STREAK_CAP,
    ]
    return result


class BubbleLinearTutor:
    def __init__(self, manifest_path, *, allow_experimental=False):
        self.manifest = self.model = None
        self.reason = 'model_not_configured'
        self.experimental = self.test_only = False
        try:
            self._load(Path(manifest_path), allow_experimental)
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            self.reason = 'artifact_invalid'

    @property
    def inference_ready(self):
        return self.model is not None

    def _load(self, path, allowed):
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if (not allowed or manifest.get('schemaVersion') != 1
                or manifest.get('architecture') != ARCHITECTURE
                or manifest.get('encodingVersion') != ENCODING
                or manifest.get('predictionTarget') != TARGET
                or manifest.get('lessonIds') != ['bubble']
                or manifest.get('deploymentMode') != 'experimental'
                or manifest.get('validation', {}).get('status') != 'deferred'
                or manifest.get('historyScope') != 'minigame'
                or type(manifest.get('maxHistoryLength')) is not int
                or not 1 <= manifest['maxHistoryLength'] <= 2000
                or not isinstance(manifest.get('modelVersion'), str) or not manifest['modelVersion']):
            raise ValueError('Incompatible experimental artifact')
        def adjacent(name):
            candidate = path.parent / name
            if candidate.resolve().parent != path.parent.resolve():
                raise ValueError('Artifact must be adjacent to manifest')
            return candidate
        model_path = adjacent(manifest['modelFile'])
        model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if model_hash != manifest['modelSha256']:
            raise ValueError('Model hash mismatch')
        model = json.loads(model_path.read_text(encoding='utf-8'))
        feature_hash = hashlib.sha256(Path(features.__file__).read_bytes()).hexdigest()
        if (model.get('architecture') != ARCHITECTURE
                or model.get('featureEncoding') != 'bubble-state-features-v1'
                or model.get('featureNames') != list(features.ALL_FEATURE_NAMES)
                or model.get('sourceCodeSha256', {}).get('bubble_state_features.py') != feature_hash):
            raise ValueError('Feature implementation mismatch')
        coefficients, intercept, prior = model['coefficients'], model['intercept'], model['trainPriorProbability']
        if (not isinstance(coefficients, list) or len(coefficients) != len(features.ALL_FEATURE_NAMES)
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in coefficients + [intercept, prior])
                or not 0 < prior < 1):
            raise ValueError('Invalid coefficients')
        technical = manifest['technicalValidation']
        evidence_path = adjacent(technical['evidence'])
        if (technical['status'] != 'passed'
                or hashlib.sha256(evidence_path.read_bytes()).hexdigest() != technical['evidenceSha256']):
            raise ValueError('Invalid technical evidence')
        evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
        if (evidence.get('status') != 'passed' or evidence.get('modelSha256') != model_hash
                or evidence.get('featureSourceSha256') != feature_hash
                or evidence.get('servingSourceSha256') != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()):
            raise ValueError('Technical evidence is for a different implementation')
        self.manifest, self.model = manifest, model
        self.experimental = True
        self.reason = 'experimental_ready'

    def predict(self, responses, before):
        values = next_features(responses, before, self.model['trainPriorProbability'])
        logit = self.model['intercept'] + math.fsum(w * value for w, value in zip(self.model['coefficients'], values))
        if logit >= 0:
            return 1 / (1 + math.exp(-logit))
        exponential = math.exp(logit)
        return exponential / (1 + exponential)

    def recommend(self, history, candidates, *, prediction_target=TARGET, encoding_version=ENCODING,
                  lesson_id=None, history_scope=None):
        if not history:
            return unavailable('insufficient_history', 'no_observations')
        if not self.inference_ready:
            return unavailable('model_not_ready', self.reason)
        if prediction_target != TARGET or encoding_version != ENCODING or lesson_id not in (None, 'bubble'):
            return unavailable('model_not_ready', 'incompatible_model_contract')
        if history_scope != 'minigame':
            return unavailable('model_not_ready', 'incompatible_history_scope')
        if len(history) > self.manifest['maxHistoryLength']:
            return unavailable('model_not_ready', 'history_limit_exceeded')
        if not candidates:
            return unavailable('model_not_ready', 'no_eligible_exercises')
        if any(row.get('kcId') != KC or not QUESTION.fullmatch(row.get('questionId', ''))
               or type(row.get('response')) is not int or row['response'] not in (0, 1) for row in history):
            return unavailable('model_not_ready', 'incompatible_history')
        try:
            if len({row['id'] for row in candidates}) != len(candidates):
                raise ValueError('Duplicate candidates')
            for row in candidates:
                before = row['before']
                if row['kcId'] != KC or board_question_id(before) != row['questionId']:
                    raise ValueError('Candidate question hash mismatch')
                pair = before['pair']
                if before['items'][pair]['value'] <= before['items'][pair+1]['value']:
                    raise ValueError('Candidate is not a swap opportunity')
        except (ValueError, TypeError, KeyError, AttributeError, IndexError):
            return unavailable('model_not_ready', 'invalid_candidate_board')
        try:
            responses = [row['response'] for row in history]
            scores = {row['id']: self.predict(responses, row['before']) for row in candidates}
            chosen = choose_target_correctness(scores)
            return dict(status='ready', exerciseId=chosen, predictedCorrectness=scores[chosen],
                modelVersion=self.manifest['modelVersion'], policyVersion=POLICY,
                reasonCode='experimental_target_correctness', predictionTarget=TARGET,
                encodingVersion=ENCODING, historyUsed=len(history), historySkipped=0)
        except (ValueError, TypeError, ArithmeticError):
            return unavailable('temporarily_unavailable', 'inference_failed')
