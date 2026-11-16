"""Retrospective evaluation of a validation-selected feature-simpleKT checkpoint."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types
from zoneinfo import ZoneInfo

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from bubble_feature_simplekt import FeatureSimpleKT
from bubble_linear_model import ARCHITECTURE as LINEAR_ARCHITECTURE, predict_probabilities
from bubble_state_features import ALL_FEATURE_NAMES, FEATURE_NAMES, make_sequence
from train_bubble_features import load_json, sha256, read_records, feed


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(labels, probabilities):
    y, p = np.asarray(labels, dtype=int), np.asarray(probabilities, dtype=np.float64)
    require(len(y) > 0 and y.shape == p.shape and set(y.tolist()) <= {0, 1}, 'Invalid metric labels')
    require(np.isfinite(p).all() and ((p > 0) & (p < 1)).all(), 'Invalid probabilities')
    prediction = p >= .5
    tn = int(((y == 0) & ~prediction).sum())
    fp = int(((y == 0) & prediction).sum())
    fn = int(((y == 1) & ~prediction).sum())
    tp = int(((y == 1) & prediction).sum())
    both = len(set(y.tolist())) == 2
    return dict(targets=len(y), correctTargets=int(y.sum()), incorrectTargets=int((1-y).sum()),
        bce=float(np.mean(-(y*np.log(p)+(1-y)*np.log1p(-p)))),
        brierScore=float(np.mean((p-y)**2)),
        rocAuc=float(roc_auc_score(y,p)) if both else None,
        incorrectAveragePrecision=float(average_precision_score(1-y,1-p)) if both else None,
        accuracy=float(np.mean(prediction == y)),
        balancedAccuracy=(tp/(tp+fn)+tn/(tn+fp))/2 if both else None,
        incorrectRecall=tn/(tn+fp) if tn+fp else None,
        predictedIncorrect=tn+fn,
        confusionMatrix=[[tn,fp],[fn,tp]],
        predictionMinimum=float(p.min()), predictionMaximum=float(p.max()), predictionMean=float(p.mean()))


def source_class(folder):
    package = types.ModuleType('feature_evaluation_source')
    package.__path__ = [str(folder.resolve())]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(package.__name__+'.simplekt', folder/'simplekt.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.device = torch.device('cpu')
    return module.simpleKT


def flatten(records):
    x = np.asarray([f for record in records for f in record['features'][1:]], dtype=np.float64)
    y = np.asarray([r for record in records for r in record['responses'][1:]], dtype=np.int64)
    return x, y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--baseline-experiment', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, required=True)
    args = parser.parse_args()
    report_path = args.experiment/'evaluation.json'
    predictions_path = args.experiment/'test-predictions.jsonl'
    require(not report_path.exists() and not predictions_path.exists(), 'Evaluation output already exists')
    run = load_json(args.experiment/'run.json')
    protocol = load_json(args.protocol)
    final_selection_path = args.experiment/'final-selection-plan.json'
    final_selection = load_json(final_selection_path)
    require(final_selection['selectedModel'] == 'structural_logistic'
            and final_selection['selectionBeforeRetrospectiveTest'] is True
            and final_selection['logisticConfiguration'] == dict(C=1.0,solver='lbfgs',max_iter=2000,
                                                                random_state=42,class_weight=None),
            'Final selection must be frozen before this evaluation')
    require(datetime.fromisoformat(final_selection['registeredAt']) < datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')),
            'Invalid selection timestamp')
    require(run['status'] == 'completed' and run['testUsedForSelection'] is False, 'Training incomplete or invalid scope')
    require(run['candidateDropouts'] == [.1,.25] and run['seed'] == 42, 'Experiment differs from frozen grid')
    for key in ('maxEpochs','minEpochs','patience','minDelta'):
        require(run[key] == protocol[key], 'Experiment differs from protocol: '+key)
    require(run['learningRate'] == protocol['optimizer']['lr']
            and run['weightDecay'] == protocol['optimizer']['weight_decay']
            and run['gradientClip'] == protocol['optimizer']['gradientClip'],
            'Optimizer differs from frozen protocol')
    require(datetime.fromisoformat(protocol['registeredAt']) < datetime.fromisoformat(run['startedAt']),
            'Protocol must predate training')
    checkpoint = args.experiment/'selected-model.pt'
    require(sha256(checkpoint) == run['checkpointSha256'], 'Selected checkpoint changed')
    for name, expected in run['datasetFilesSha256'].items():
        require(sha256(args.dataset/name) == expected, 'Training data changed: '+name)
    for name, expected in run['researchSourceSha256'].items():
        require(sha256(Path(__file__).parent/name) == expected, 'Research code changed: '+name)
    for name, expected in run['pinnedSourceSha256'].items():
        require(sha256(args.experiment/'pinned_source'/name) == expected, 'Pinned source changed')
    metadata = load_json(args.dataset/'dataset.json')
    require(metadata['featureNames'] == list(ALL_FEATURE_NAMES), 'Feature order changed')
    for name, expected in metadata['filesSha256'].items():
        require(sha256(args.dataset/name) == expected, 'Prepared feature data changed: '+name)
    records = {split:read_records(args.dataset/f'{split}.jsonl',len(ALL_FEATURE_NAMES),metadata['sequenceLength'])
               for split in ('train','validation','test')}
    sets = {s:{r['learnerId'] for r in values} for s,values in records.items()}
    require(not (sets['train']&sets['validation'] or sets['train']&sets['test'] or sets['validation']&sets['test']),
            'Learner overlap')
    observations = [json.loads(line) for line in (args.dataset/'observations.jsonl').read_text(encoding='utf-8').splitlines()]
    require(all(row['activity']=='minigame' and row['lessonId']=='bubble' and row['isQa'] is False for row in observations),
            'Unexpected observation scope')
    grouped = defaultdict(list)
    for row in observations:
        grouped[row['learnerId']].append(row)
    for values in records.values():
        for row in values:
            rebuilt = make_sequence(grouped[row['learnerId']],metadata['trainPriorProbability'])
            require(rebuilt['features'] == row['features'] and rebuilt['responses'] == row['responses'],
                    'Causal feature reconstruction mismatch')
    train_x, train_y = flatten(records['train'])
    prior = float(train_y.mean())
    require(abs(prior-metadata['trainPriorProbability']) < 1e-12, 'Baseline prior mismatch')
    # Frozen diagnostic baseline: no tuning, scaling fit, class weighting, or test fitting.
    logistic = LogisticRegression(C=1.0, solver='lbfgs', max_iter=2000, random_state=42)
    logistic.fit(train_x,train_y)
    require(logistic.n_iter_.max() < 2000, 'Logistic baseline failed to converge')
    logistic_artifact = dict(architecture=LINEAR_ARCHITECTURE, C=1.0, featureNames=list(ALL_FEATURE_NAMES),
        coefficients=logistic.coef_[0].tolist(), intercept=float(logistic.intercept_[0]), fittedOn='train only',
        trainPriorProbability=prior, featureEncoding='bubble-state-features-v1',
        trainingTargets=len(train_y), recommendedResearchModel=True, selectedBy='validation BCE',
        selectionPlanSha256=sha256(final_selection_path),
        sourceCodeSha256={name:sha256(Path(__file__).parent/name) for name in
            ('bubble_state_features.py','bubble_linear_model.py')},
        deploymentReady=False, selectedForDeployment=False)
    torch.set_num_threads(2)
    cls = source_class(args.experiment/'pinned_source')
    config = load_json(args.experiment/'model-config.json')
    selection = load_json(args.experiment/'selection.json')
    selected = next(c for c in selection['candidates'] if c['candidate'] == selection['selectedCandidate'])
    require(selected['config'] == config and config.get('linear_residual') is True,
            'Selected model configuration differs')
    require(selection['selectedCandidate'] == run['selectedCandidate']
            and selection['selectedEpoch'] == run['selectedEpoch']
            and selection['testUsedForSelection'] is False,
            'Selection metadata differs')
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    require(all(torch.isfinite(t).all().item() for t in state.values()), 'Non-finite weights')
    model = FeatureSimpleKT(cls,**config)
    model.load_state_dict(state,strict=True)
    model.eval()
    restored = FeatureSimpleKT(cls,**config)
    restored.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True),strict=True)
    restored.eval()
    predictions, split_reports = {}, {}
    causal_max = reload_max = prefix_max = 0.0
    checked_positions = 0
    for split, values in records.items():
        predictions[split] = []
        with torch.inference_mode():
            for record in values:
                x,y = feed(record)
                output = model(x,y)
                require(torch.isfinite(output).all().item(), 'Non-finite output')
                reload_max = max(reload_max,float((output-restored(x,y)).abs().max()))
                # Verify response causality end-to-end, including history feature rebuilding.
                raw = grouped[record['learnerId']]
                for position in sorted({0,len(raw)//2,len(raw)-1}):
                    changed = [dict(row) for row in raw]
                    changed[position]['response'] = 1-changed[position]['response']
                    changed_sequence = make_sequence(changed,prior)
                    cx,cy = feed(changed_sequence)
                    error = float((model(cx,cy)[:,:position+1]-output[:,:position+1]).abs().max())
                    causal_max = max(causal_max,error)
                    checked_positions += 1
                prefix = len(raw)//2
                prefix_max = max(prefix_max,float((model(x[:,:prefix],y[:,:prefix])-output[:,:prefix]).abs().max()))
                for index,(label,probability) in enumerate(zip(record['responses'][1:],output[0,1:].tolist()),1):
                    predictions[split].append(dict(learnerId=record['learnerId'],historyPosition=index,
                        response=label,probabilityCorrect=probability))
        x,y = flatten(values)
        probability = [r['probabilityCorrect'] for r in predictions[split]]
        require(len(y) == metadata['splits'][split]['scoredTargets'], 'Target count differs')
        history_probability = x[:,len(FEATURE_NAMES)]
        split_reports[split] = dict(learners=len(values),model=metrics(y,probability),
            trainPrior=metrics(y,np.full(len(y),prior)),historyPrior=metrics(y,history_probability),
            structuralLogistic=metrics(y,logistic.predict_proba(x)[:,1]))
        portable = predict_probabilities(logistic_artifact,x)
        require(np.allclose(portable,logistic.predict_proba(x)[:,1],rtol=0,atol=1e-12),
                'Portable logistic model does not reproduce fitted probabilities')
        if split == 'test':
            for row, value in zip(predictions[split],portable):
                row['recommendedModelProbabilityCorrect'] = float(value)
    require(reload_max == 0 and causal_max <= 1e-7 and prefix_max <= 1e-6, 'Reload or causal verification failed')
    require(abs(split_reports['validation']['model']['bce']-run['selectedValidationBce']) < 1e-6,
            'Selected validation loss does not reproduce')
    require(abs(split_reports['validation']['structuralLogistic']['bce']-final_selection['selectedValidationBce']) < 1e-10,
            'Frozen final selection validation loss does not reproduce')
    baseline_report = load_json(args.baseline_experiment/'test-evaluation.json')
    old_predictions_path = args.baseline_experiment/'test-predictions.jsonl'
    require(sha256(old_predictions_path) == baseline_report['predictionsSha256'], 'Old predictions changed')
    require(metadata['originalFilesSha256']['test.jsonl'] == baseline_report['testDatasetSha256'],
            'Comparison test dataset differs')
    old = [json.loads(line) for line in old_predictions_path.read_text(encoding='utf-8').splitlines()]
    old_map = {(r['learnerId'],r['historyPosition']):r for r in old}
    require(len(old_map) == len(old) == len(predictions['test']), 'Comparison target count differs')
    old_probs = []
    for row in predictions['test']:
        match = old_map[(row['learnerId'],row['historyPosition'])]
        require(match['response'] == row['response'], 'Comparison target differs')
        row['originalModelProbabilityCorrect'] = match['probabilityCorrect']
        old_probs.append(match['probabilityCorrect'])
    original_metrics = metrics([r['response'] for r in predictions['test']],old_probs)
    require(sha256(checkpoint) == run['checkpointSha256'], 'Evaluation mutated checkpoint')
    for row in predictions['test']:
        row['predictedCorrect'] = row['probabilityCorrect'] >= .5
    with predictions_path.open('x',encoding='utf-8') as stream:
        for row in predictions['test']:
            stream.write(json.dumps(row)+'\n')
    linear_path = args.experiment/'structural-logistic-model.json'
    linear_path.write_text(json.dumps(logistic_artifact,indent=2)+'\n',encoding='utf-8')
    result = dict(status='completed',evaluatedAt=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).isoformat(),
        evaluationDesign='Exploratory retrospective comparison on a previously viewed test; not fresh independent confirmation',
        selectedCandidate=run['selectedCandidate'],selectedEpoch=run['selectedEpoch'],
        selectedCandidateScope='Feature-simpleKT checkpoint, separate from overall validation-selected research model',
        recommendedResearchModel='structural_logistic',recommendedModelSelection=final_selection,
        recommendedModelSha256=sha256(linear_path),recommendedModelParameterCount=len(ALL_FEATURE_NAMES)+1,
        parameterCount=sum(p.numel() for p in model.parameters()),featureCount=len(ALL_FEATURE_NAMES),
        classificationThreshold=.5,positiveClass='correct response=1',
        confusionMatrixLabels={'rows':['actual_incorrect','actual_correct'],'columns':['predicted_incorrect','predicted_correct']},
        splits=split_reports,originalModelOnSameTest=original_metrics,
        originalCheckpointSha256=baseline_report['checkpointSha256'],
        selectedCheckpointSha256=run['checkpointSha256'],protocolSha256=sha256(args.protocol),
        modelConfigSha256=sha256(args.experiment/'model-config.json'),
        selectionSha256=sha256(args.experiment/'selection.json'),
        datasetSha256=sha256(args.dataset/'dataset.json'),testPredictionsSha256=sha256(predictions_path),
        evaluationScriptSha256=sha256(Path(__file__)),
        checks=dict(exactSameTargetsAsOriginal=True,featureReconstructionPassed=True,learnerDisjoint=True,
            reloadMaxError=reload_max,currentResponseCausalityMaxError=causal_max,
            responsePositionsChecked=checked_positions,prefixMaxError=prefix_max,checkpointUnchanged=True),
        currentRunTestUsedForSelection=False,priorTestExposure=True,
        tuningAfterThisRetrospectiveEvaluation=False,deploymentPerformed=False,deploymentReady=False,
        limitations=['Only three test learners and eight incorrect targets; within-learner responses are correlated.',
            'Prior test results informed the redesign, so this reused set is not untouched.',
            'No genuinely new learners were added to this comparison.',
            'Feature encoding fixes unseen-board representation, but does not guarantee predictive quality.',
            'Threshold remains 0.5; diagnostic baselines are fitted on train only without tuning.'])
    with report_path.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
