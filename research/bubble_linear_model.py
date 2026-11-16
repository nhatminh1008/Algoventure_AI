"""Portable research inference for a frozen structural/history logistic model."""
from __future__ import annotations

import numpy as np

from bubble_state_features import ALL_FEATURE_NAMES, make_sequence


ARCHITECTURE = 'bubble-logistic-features-v1'


def predict_probabilities(artifact, features):
    if artifact.get('architecture') != ARCHITECTURE or artifact.get('featureNames') != list(ALL_FEATURE_NAMES):
        raise ValueError('Unsupported model or feature contract')
    coefficients = np.asarray(artifact['coefficients'],dtype=np.float64)
    intercept = float(artifact['intercept'])
    values = np.asarray(features,dtype=np.float64)
    if values.ndim == 1:
        values = values[None,:]
    if (coefficients.shape != (len(ALL_FEATURE_NAMES),) or values.ndim != 2
            or values.shape[1] != len(ALL_FEATURE_NAMES)
            or not np.isfinite(coefficients).all() or not np.isfinite(intercept)
            or not np.isfinite(values).all()):
        raise ValueError('Invalid model coefficients or input features')
    logits = values @ coefficients + intercept
    result = np.empty_like(logits)
    positive = logits >= 0
    result[positive] = 1/(1+np.exp(-logits[positive]))
    exponent = np.exp(logits[~positive])
    result[~positive] = exponent/(1+exponent)
    return result


def predict_next(artifact, history, before):
    """History contains only completed first responses; before is the next state."""
    rows = [dict(learnerId='inference',before=row['before'],response=row['response']) for row in history]
    # The placeholder is consumed after the current feature vector is emitted.
    rows.append(dict(learnerId='inference',before=before,response=0))
    sequence = make_sequence(rows,artifact['trainPriorProbability'])
    return float(predict_probabilities(artifact,sequence['features'][-1])[0])
