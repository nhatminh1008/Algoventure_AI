import json
import math
import unittest

import numpy as np

from bubble_linear_model import ARCHITECTURE, predict_next, predict_probabilities
from bubble_state_features import ALL_FEATURE_NAMES, FEATURE_NAMES, make_sequence


class LinearArtifactTests(unittest.TestCase):
    def artifact(self):
        return dict(architecture=ARCHITECTURE,featureNames=list(ALL_FEATURE_NAMES),
            coefficients=[0.0]*len(ALL_FEATURE_NAMES),intercept=math.log(4),trainPriorProbability=.8)

    def test_portable_coefficients_and_json_reload(self):
        artifact = self.artifact()
        artifact['coefficients'][0] = -1
        features = np.zeros((2,len(ALL_FEATURE_NAMES)))
        features[1,0] = 1
        expected = [1/(1+math.exp(-math.log(4))),1/(1+math.exp(-(math.log(4)-1)))]
        np.testing.assert_allclose(predict_probabilities(artifact,features),expected,rtol=0,atol=1e-15)
        np.testing.assert_array_equal(predict_probabilities(artifact,features),
                                      predict_probabilities(json.loads(json.dumps(artifact)),features))

    def test_next_state_uses_prior_history_and_unseen_board(self):
        artifact = self.artifact()
        artifact['coefficients'][len(FEATURE_NAMES)] = 2
        board = dict(items=[{'value':9},{'value':-3},{'value':4}],pair=0,end=2,**{'pass':1})
        history = [{'before':board,'response':0}]
        sequence = make_sequence([dict(learnerId='x',**row) for row in history]
            +[dict(learnerId='x',before=board,response=1)],.8)
        expected = predict_probabilities(artifact,sequence['features'][-1])[0]
        self.assertEqual(predict_next(artifact,history,board),expected)
        self.assertLess(predict_next(artifact,history,board),predict_next(artifact,[],board))

    def test_rejects_bad_schema_and_nonfinite_inputs(self):
        artifact = self.artifact()
        for changed in ({**artifact,'architecture':'wrong'}, {**artifact,'coefficients':[1]},
                        {**artifact,'intercept':float('nan')}):
            with self.assertRaises(ValueError):
                predict_probabilities(changed,[0]*len(ALL_FEATURE_NAMES))
        with self.assertRaises(ValueError):
            predict_probabilities(artifact,[float('nan')]*len(ALL_FEATURE_NAMES))


if __name__ == '__main__':
    unittest.main()
