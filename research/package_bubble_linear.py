"""Package frozen Bubble logistic weights after exact serving parity checks.

No fitting or quality approval occurs here. The output is an opt-in experimental
artifact for the existing Bubble prediction contract and minigame-only history.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'research'))

import bubble_linear_tutor as serving
from bubble_linear_model import predict_probabilities
from bubble_state_features import ALL_FEATURE_NAMES


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def package(experiment, dataset, output):
    experiment, dataset, output = map(Path, (experiment, dataset, output))
    require(not output.exists(), 'Output must be a new directory')
    model_path = experiment / 'structural-logistic-model.json'
    model_bytes = model_path.read_bytes()
    model = json.loads(model_bytes)
    model_hash = hashlib.sha256(model_bytes).hexdigest()
    selection_path = experiment / 'final-selection-plan.json'
    selection = read_json(selection_path)
    evaluation = read_json(experiment / 'evaluation.json')
    metadata = read_json(dataset / 'dataset.json')
    feature_hash = sha256(ROOT / 'research/bubble_state_features.py')
    require(model.get('architecture') == serving.ARCHITECTURE
            and model.get('featureNames') == list(ALL_FEATURE_NAMES)
            and model.get('featureEncoding') == 'bubble-state-features-v1'
            and model.get('fittedOn') == 'train only'
            and model.get('recommendedResearchModel') is True
            and model.get('selectedBy') == 'validation BCE', 'Unselected or incompatible frozen model')
    require(selection.get('selectedModel') == 'structural_logistic'
            and selection.get('selectionBeforeRetrospectiveTest') is True
            and model.get('selectionPlanSha256') == sha256(selection_path)
            and evaluation.get('recommendedModelSha256') == model_hash,
            'Selection or evaluation does not bind these model weights')
    require(model.get('sourceCodeSha256', {}).get('bubble_state_features.py') == feature_hash
            and model.get('sourceCodeSha256', {}).get('bubble_linear_model.py') == sha256(ROOT / 'research/bubble_linear_model.py'),
            'Research feature/inference source changed')
    require(metadata.get('encodingVersion') == 'bubble-state-features-v1'
            and metadata.get('featureNames') == list(ALL_FEATURE_NAMES)
            and metadata.get('activity') == 'minigame' and metadata.get('lessonId') == 'bubble'
            and metadata.get('trainPriorProbability') == model['trainPriorProbability']
            and metadata.get('sourceCodeSha256', {}).get('bubble_state_features.py') == feature_hash,
            'Incompatible source dataset')
    grouped = defaultdict(list)
    for name in ('observations.jsonl', 'train.jsonl', 'validation.jsonl', 'test.jsonl'):
        require(metadata['filesSha256'][name] == sha256(dataset / name), 'Dataset hash mismatch: ' + name)
    for row in read_rows(dataset / 'observations.jsonl'):
        require(row.get('activity') == 'minigame' and row.get('lessonId') == 'bubble'
                and row.get('isQa') is False and row.get('questionId') == serving.board_question_id(row['before']),
                'Out-of-scope or inconsistent observation')
        grouped[row['learnerId']].append(row)
    precomputed = {}
    for split in ('train', 'validation', 'test'):
        records = read_rows(dataset / (split + '.jsonl'))
        require(len(records) == metadata['splits'][split]['sequences'], 'Sequence count mismatch')
        for record in records:
            require(record['learnerId'] not in precomputed, 'Learner appears in multiple splits')
            precomputed[record['learnerId']] = record
    require(set(grouped) == set(precomputed), 'Missing learner sequences')
    checks = []
    feature_error = probability_error = 0.0
    predictor = SimpleNamespace(model=model)
    for learner, rows in grouped.items():
        record = precomputed[learner]
        require(record['responses'] == [row['response'] for row in rows]
                and len(record['features']) == len(rows), 'Observation order or labels differ')
        reference = predict_probabilities(model, record['features']).tolist()
        history = []
        for index, row in enumerate(rows):
            actual_features = serving.next_features(history, row['before'], model['trainPriorProbability'])
            error = max(abs(a-b) for a,b in zip(actual_features, record['features'][index]))
            require(len(actual_features) == len(record['features'][index]) == len(ALL_FEATURE_NAMES)
                    and error <= 1e-12, 'Serving feature reconstruction differs')
            feature_error = max(feature_error, error)
            actual = serving.BubbleLinearTutor.predict(predictor, history, row['before'])
            error = abs(actual - reference[index])
            require(error <= 1e-12, 'Serving probability differs from frozen research inference')
            probability_error = max(probability_error, error)
            checks.append((list(history), row['before'], actual))
            history.append(row['response'])
    require(len(checks) == sum(v['observations'] for v in metadata['splits'].values()), 'Observation count mismatch')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'model.json').write_bytes(model_bytes)
    evidence = dict(status='passed', scope='Technical inference parity only; no model quality approval',
        createdAt=datetime.now(timezone.utc).isoformat(), modelSha256=model_hash,
        featureSourceSha256=feature_hash, servingSourceSha256=sha256(Path(serving.__file__)),
        researchInferenceSourceSha256=sha256(ROOT / 'research/bubble_linear_model.py'),
        sourceDatasetSha256=sha256(dataset / 'dataset.json'), selectionPlanSha256=sha256(selection_path),
        observationsChecked=len(checks), learnersChecked=len(grouped),
        maxFeatureError=feature_error, maxProbabilityError=probability_error, tolerance=1e-12,
        modelRefitted=False, historyScope='minigame', qualityValidation='deferred')
    evidence_path = output / 'technical-validation.json'
    write_json(evidence_path, evidence)
    manifest = dict(schemaVersion=1, architecture=serving.ARCHITECTURE,
        modelVersion='bubble-linear-experimental-' + model_hash[:12],
        encodingVersion=serving.ENCODING, predictionTarget=serving.TARGET, lessonIds=['bubble'],
        deploymentMode='experimental', validation={'status':'deferred'}, historyScope='minigame',
        maxHistoryLength=2000, featureCount=len(ALL_FEATURE_NAMES), kcVocab={serving.KC:0},
        modelFile='model.json', modelSha256=model_hash,
        technicalValidation={'status':'passed','evidence':evidence_path.name,'evidenceSha256':sha256(evidence_path)},
        limitations=['Experimental model selected on a small learner cohort.',
                     'The prior test was viewed; retrospective results are not new independent confirmation.',
                     'History must contain only server-graded Bubble minigame first responses.'])
    manifest_path = output / 'manifest.json'
    write_json(manifest_path, manifest)
    loaded = serving.BubbleLinearTutor(manifest_path, allow_experimental=True)
    require(loaded.inference_ready, 'Packaged model did not pass strict loader verification')
    require(not serving.BubbleLinearTutor(manifest_path).inference_ready, 'Experimental opt-in gate failed')
    for history, before, expected in checks:
        require(abs(loaded.predict(history, before) - expected) <= 1e-12, 'Packaged reload changed probability')
    require(sha256(model_path) == model_hash, 'Original frozen model changed')
    return dict(manifestPath=str(manifest_path.resolve()), modelVersion=manifest['modelVersion'],
                modelSha256=model_hash, observationsChecked=len(checks),
                maxFeatureError=feature_error, maxProbabilityError=probability_error,
                experimental=True, qualityValidated=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--experimental', action='store_true', required=True)
    args = parser.parse_args(argv)
    print(json.dumps(package(args.experiment, args.dataset, args.output), indent=2))


if __name__ == '__main__':
    main()
