import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app
import bubble_linear_tutor as serving
from bubble_linear_tutor import BubbleLinearTutor, board_question_id, next_features
from model_registry import ModelRegistry
from research.bubble_state_features import ALL_FEATURE_NAMES, make_sequence


def board(values=(4, 1, 3, 2)):
    return {'items':[{'value':value} for value in values],'pair':0,'end':len(values)-1,'pass':1}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BubbleLinearTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.model = dict(architecture=serving.ARCHITECTURE, featureEncoding='bubble-state-features-v1',
            featureNames=list(ALL_FEATURE_NAMES), coefficients=[(index-17)*.03 for index in range(35)],
            intercept=.2, trainPriorProbability=.8,
            sourceCodeSha256={'bubble_state_features.py':digest(Path(serving.features.__file__))})
        self.before = board()
        qid = board_question_id(self.before)
        self.history = [dict(questionId=qid,kcId=serving.KC,response=value) for value in (1,0,1)]
        self.candidates = [dict(id='candidate',questionId=qid,kcId=serving.KC,before=self.before)]
        self.manifest = dict(schemaVersion=1,architecture=serving.ARCHITECTURE,encodingVersion=serving.ENCODING,
            predictionTarget=serving.TARGET,lessonIds=['bubble'],deploymentMode='experimental',
            validation={'status':'deferred'},historyScope='minigame',maxHistoryLength=2000,
            modelVersion='unit-test-only',modelFile='model.json')
        self.write_fixture()

    def write_fixture(self):
        model_path = self.folder/'model.json'
        model_path.write_text(json.dumps(self.model),encoding='utf-8')
        evidence = dict(status='passed',modelSha256=digest(model_path),
            featureSourceSha256=digest(Path(serving.features.__file__)),
            servingSourceSha256=digest(Path(serving.__file__)))
        evidence_path = self.folder/'evidence.json'
        evidence_path.write_text(json.dumps(evidence),encoding='utf-8')
        self.manifest['modelSha256'] = digest(model_path)
        self.manifest['technicalValidation'] = dict(status='passed',evidence='evidence.json',evidenceSha256=digest(evidence_path))
        self.path = self.folder/'manifest.json'
        self.path.write_text(json.dumps(self.manifest),encoding='utf-8')

    def tutor(self):
        return BubbleLinearTutor(self.path,allow_experimental=True)

    def test_explicit_opt_in_and_history_scope_required(self):
        self.assertFalse(BubbleLinearTutor(self.path).inference_ready)
        tutor = self.tutor()
        self.assertTrue(tutor.inference_ready)
        self.assertEqual('incompatible_history_scope',tutor.recommend(self.history,self.candidates)['reasonCode'])
        result = tutor.recommend(self.history,self.candidates,history_scope='minigame')
        self.assertEqual('ready',result['status'])
        self.assertEqual('experimental_target_correctness',result['reasonCode'])
        self.assertEqual(3,result['historyUsed'])
        self.assertEqual(0,result['historySkipped'])
        self.assertEqual('incompatible_model_contract',tutor.recommend(self.history,self.candidates,
            history_scope='minigame',lesson_id='linear')['reasonCode'])

    def test_numerical_parity_with_full_causal_sequence(self):
        tutor = self.tutor()
        rows = []
        for index,response in enumerate([1,0,0,1,1,0]*6):
            current = board((5,-2,3,0,-1,4,2)) if index%2 else self.before
            history = [row['response'] for row in rows]
            next_row = dict(learnerId='test',before=current,response=response)
            expected = make_sequence(rows+[next_row],.8)['features'][-1]
            self.assertEqual(expected,next_features(history,current,.8))
            logit = self.model['intercept']+sum(w*x for w,x in zip(self.model['coefficients'],expected))
            self.assertAlmostEqual(1/(1+math.exp(-logit)),tutor.predict(history,current),places=14)
            rows.append(next_row)

    def test_candidate_hash_and_swap_opportunity_are_enforced(self):
        tutor = self.tutor()
        cases = []
        changed = copy.deepcopy(self.candidates)
        changed[0]['before']['items'][0]['value'] += 1
        cases.append(changed)
        changed = copy.deepcopy(self.candidates)
        del changed[0]['before']
        cases.append(changed)
        changed = copy.deepcopy(self.candidates)
        changed[0]['before'] = board((1,2,3,4))
        changed[0]['questionId'] = board_question_id(changed[0]['before'])
        cases.append(changed)
        cases.append(self.candidates*2)
        for candidates in cases:
            with self.subTest(candidates=candidates):
                self.assertEqual('invalid_candidate_board',tutor.recommend(self.history,candidates,history_scope='minigame')['reasonCode'])

    def test_history_contract_limits_and_boolean_labels_fail_closed(self):
        tutor = self.tutor()
        for update in ({'response':True},{'response':'1'},{'questionId':'unhashed'}, {'kcId':'linear.next_action.v1'}):
            history = [{**self.history[0],**update}]
            self.assertEqual('incompatible_history',tutor.recommend(history,self.candidates,history_scope='minigame')['reasonCode'])
        self.assertEqual('no_observations',tutor.recommend([],self.candidates,history_scope='minigame')['reasonCode'])
        self.assertEqual('history_limit_exceeded',tutor.recommend(self.history*667,self.candidates,history_scope='minigame')['reasonCode'])

    def test_tampered_weights_feature_order_evidence_and_paths_are_rejected(self):
        for mutate in ('weights','features','evidence','path','coefficient_nan','coefficient_bool'):
            with self.subTest(mutate=mutate):
                original_model,original_manifest = copy.deepcopy(self.model),copy.deepcopy(self.manifest)
                if mutate=='weights':
                    (self.folder/'model.json').write_text('{}',encoding='utf-8')
                elif mutate=='evidence':
                    (self.folder/'evidence.json').write_text('{}',encoding='utf-8')
                else:
                    if mutate=='features': self.model['featureNames'].reverse()
                    if mutate=='path': self.manifest['modelFile']='../outside.json'
                    if mutate=='coefficient_nan': self.model['coefficients'][0]=float('nan')
                    if mutate=='coefficient_bool': self.model['coefficients'][0]=True
                    self.write_fixture()
                self.assertFalse(self.tutor().inference_ready)
                self.model,self.manifest = original_model,original_manifest
                self.write_fixture()

    def test_registry_http_experimental_disclosure_and_strict_integer_boards(self):
        with patch.dict(os.environ,{'AI_MODEL_MANIFEST':str(self.path),'AI_ALLOW_EXPERIMENTAL':'true'},clear=True):
            registry = ModelRegistry.from_environment()
        with TestClient(app) as client:
            client.app.state.tutor = registry
            body = dict(schemaVersion=1,lessonId='bubble',historyScope='minigame',
                        history=self.history,candidates=self.candidates)
            result = client.post('/v1/recommendations',json=body)
            self.assertEqual(200,result.status_code)
            self.assertEqual('ready',result.json()['status'])
            self.assertEqual(serving.ARCHITECTURE,result.json()['modelArchitecture'])
            self.assertEqual('experimental_target_correctness',result.json()['reasonCode'])
            health = client.get('/health').json()
            self.assertTrue(health['experimental'])
            self.assertFalse(health['models'][0]['qualityValidated'])
            for value in (True,1.0,'1'):
                invalid = copy.deepcopy(body)
                invalid['candidates'][0]['before']['items'][0]['value'] = value
                self.assertEqual(422,client.post('/v1/recommendations',json=invalid).status_code)
                invalid = copy.deepcopy(body)
                invalid['history'][0]['response'] = value
                self.assertEqual(422,client.post('/v1/recommendations',json=invalid).status_code)
            invalid = copy.deepcopy(body)
            invalid['candidates'][0]['before']['items'][0]['id'] = 0
            self.assertEqual(422,client.post('/v1/recommendations',json=invalid).status_code)


if __name__ == '__main__':
    unittest.main()
