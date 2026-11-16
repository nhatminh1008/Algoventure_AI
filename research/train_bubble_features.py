"""Bounded, validation-selected Bubble feature-simpleKT research experiment.

Uses train/validation only. A previously inspected test remains an exploratory
comparison set and must be evaluated separately after selection is frozen.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys
import zipfile

import numpy as np
import torch
from torch.nn import functional as F

from audit_csedm import ARCHIVE_SHA, source_model
from bubble_feature_simplekt import ARCHITECTURE, FeatureSimpleKT
from bubble_state_features import ALL_FEATURE_NAMES


GRID = (.10, .25)
SEED = 42
MAX_EPOCHS = 60
MIN_EPOCHS = 15
PATIENCE = 5
MIN_DELTA = 1e-4
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def validate_feature_contract(dataset, dataset_path):
    if (dataset.get("encodingVersion") != "bubble-state-features-v1"
            or dataset.get("featureNames") != list(ALL_FEATURE_NAMES)):
        raise ValueError("Incompatible feature encoding or feature order")
    for name in ("train.jsonl", "validation.jsonl"):
        if dataset.get("filesSha256", {}).get(name) != sha256(dataset_path / name):
            raise ValueError("Feature dataset file changed: " + name)
    feature_source = Path(__file__).with_name("bubble_state_features.py")
    if dataset.get("sourceCodeSha256", {}).get(feature_source.name) != sha256(feature_source):
        raise ValueError("Feature implementation changed since dataset preparation")


def read_records(path, num_features, sequence_length):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    learners = set()
    for record in records:
        uid = record.get("learnerId")
        features, responses = record.get("features"), record.get("responses")
        if (not isinstance(uid, str) or not uid or uid in learners
                or not isinstance(features, list) or not isinstance(responses, list)
                or not 2 <= len(responses) <= sequence_length or len(features) != len(responses)
                or any(type(y) is not int or y not in (0, 1) for y in responses)
                or any(not isinstance(row, list) or len(row) != num_features
                       or any(type(v) not in (int, float) or not math.isfinite(v) for v in row)
                       for row in features)):
            raise ValueError("Invalid feature sequence or duplicate learner")
        learners.add(uid)
    if not records:
        raise ValueError("Empty learner split")
    return records


def feed(record):
    return (torch.tensor([record["features"]], dtype=torch.float32),
            torch.tensor([record["responses"]], dtype=torch.int64))


def evaluate_bce(model, feeds):
    model.eval()
    loss_sum, targets = 0.0, 0
    with torch.inference_mode():
        for features, responses in feeds:
            logits = model.logits(features, responses)[:, 1:]
            labels = responses[:, 1:].float()
            loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="sum")
            if not torch.isfinite(loss):
                raise ValueError("Non-finite evaluation loss")
            loss_sum += float(loss)
            targets += labels.numel()
    return loss_sum / targets


def train_candidate(cls, config, train_feeds, validation_feeds, output):
    output.mkdir(exist_ok=False)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = FeatureSimpleKT(cls, **config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    checkpoint = output / "model.pt"
    total_targets = sum(responses[:, 1:].numel() for _, responses in train_feeds)
    train_loss = evaluate_bce(model, train_feeds)
    validation_loss = evaluate_bce(model, validation_feeds)
    history = [dict(epoch=0, trainBce=train_loss, validationBce=validation_loss, optimizerSteps=0)]
    best_loss = significant_best = validation_loss
    best_epoch, steps, stale = 0, 0, 0
    torch.save(model.state_dict(), checkpoint)
    write_json(output / "history.json", history)
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = list(range(len(train_feeds)))
        random.shuffle(order)
        for index in order:
            features, responses = train_feeds[index]
            optimizer.zero_grad(set_to_none=True)
            logits = model.logits(features, responses)[:, 1:]
            # Uniformly shuffled learners, scaled so expected gradient is the
            # token-weighted BCE gradient rather than equal-length averaging.
            loss = F.binary_cross_entropy_with_logits(logits, responses[:, 1:].float(), reduction="sum")
            loss = loss * len(train_feeds) / total_targets
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
        train_loss = evaluate_bce(model, train_feeds)
        validation_loss = evaluate_bce(model, validation_feeds)
        history.append(dict(epoch=epoch, trainBce=train_loss, validationBce=validation_loss, optimizerSteps=steps))
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            torch.save(model.state_dict(), checkpoint)
        if validation_loss < significant_best - MIN_DELTA:
            significant_best, stale = validation_loss, 0
        else:
            stale += 1
        write_json(output / "history.json", history)
        print(json.dumps(dict(candidate=output.name, **history[-1], bestEpoch=best_epoch)), flush=True)
        if epoch >= MIN_EPOCHS and stale >= PATIENCE:
            break
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    result = dict(status="completed", candidate=output.name, config=config, epochsCompleted=history[-1]["epoch"],
                  optimizerSteps=steps, selectedEpoch=best_epoch, bestValidationBce=best_loss,
                  selectedTrainBce=evaluate_bce(model, train_feeds),
                  selectedValidationBce=evaluate_bce(model, validation_feeds),
                  stoppedEarly=history[-1]["epoch"] < MAX_EPOCHS, checkpointSha256=sha256(checkpoint))
    if abs(result["selectedValidationBce"] - best_loss) > 1e-9:
        raise ValueError("Best checkpoint validation loss does not reproduce")
    write_json(output / "model-config.json", config)
    write_json(output / "run.json", result)
    return result


def run_experiment(args):
    dataset = load_json(args.dataset / "dataset.json")
    validate_feature_contract(dataset, args.dataset)
    names = dataset.get("featureNames")
    prior = dataset.get("trainPriorProbability")
    sequence_length = dataset.get("sequenceLength")
    if (dataset.get("schemaVersion") != 1 or not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names)
            or type(prior) not in (int, float) or not 0 < prior < 1
            or type(sequence_length) is not int or not 2 <= sequence_length <= 200):
        raise ValueError("Invalid feature dataset metadata")
    records = {split: read_records(args.dataset / (split + ".jsonl"), len(names), sequence_length)
               for split in ("train", "validation")}
    if {r["learnerId"] for r in records["train"]} & {r["learnerId"] for r in records["validation"]}:
        raise ValueError("Train/validation learners overlap")
    for split in records:
        targets = sum(len(r["responses"]) - 1 for r in records[split])
        if targets != dataset["splits"][split]["scoredTargets"]:
            raise ValueError("Declared target count differs: " + split)
    train_labels = [value for record in records["train"] for value in record["responses"][1:]]
    if abs(sum(train_labels) / len(train_labels) - prior) > 1e-12:
        raise ValueError("Prior was not fitted from training targets")
    if sha256(args.archive) != ARCHIVE_SHA:
        raise ValueError("Frozen source archive checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    run_path = args.output / "run.json"
    run = dict(status="running", startedAt=datetime.now(timezone.utc).isoformat(),
        architecture=ARCHITECTURE, purpose="Research-only feature encoding improvement",
        initialization="Random shared features and simpleKT weights; train-prior output bias; no transferred checkpoint",
        selectionMetric="token-weighted validation BCE", epochZeroEligible=True,
        seed=SEED, candidateDropouts=list(GRID), maxEpochs=MAX_EPOCHS, minEpochs=MIN_EPOCHS,
        patience=PATIENCE, minDelta=MIN_DELTA,
        learningRate=LEARNING_RATE, weightDecay=WEIGHT_DECAY, gradientClip=1.0,
        optimizer="AdamW", trainingObjective="token-weighted BCE via scaled per-learner steps",
        sourceArchiveSha256=ARCHIVE_SHA,
        datasetFilesSha256={name:sha256(args.dataset / name) for name in ("train.jsonl", "validation.jsonl", "dataset.json")},
        researchSourceSha256={name:sha256(Path(__file__).with_name(name)) for name in
                             ("train_bubble_features.py", "bubble_feature_simplekt.py", "bubble_state_features.py")},
        testRead=False, testEvaluated=False, testUsedForSelection=False,
        priorTestExposure="Old test results were inspected before this redesign; later comparison is exploratory.",
        deploymentReady=False, deploymentPerformed=False, torchVersion=torch.__version__)
    write_json(run_path, run)
    try:
        research_source = args.output / "research_source"
        research_source.mkdir(exist_ok=False)
        for name in run["researchSourceSha256"]:
            shutil.copy2(Path(__file__).with_name(name), research_source / name)
        torch.set_num_threads(2)
        with zipfile.ZipFile(args.archive) as archive:
            cls = source_model(archive, args.output / "pinned_source")
        run["pinnedSourceSha256"] = {name:sha256(args.output / "pinned_source" / name) for name in ("simplekt.py", "utils.py")}
        write_json(run_path, run)
        feeds = {split:[feed(record) for record in values] for split,values in records.items()}
        candidates = []
        for dropout in GRID:
            config = dict(num_features=len(names), prior_probability=prior, d_model=32,
                          n_blocks=1, dropout=dropout, d_ff=64, heads=4, sequence_length=sequence_length,
                          linear_residual=True)
            candidates.append(train_candidate(cls, config, feeds["train"], feeds["validation"],
                                              args.output / ("dropout-" + str(dropout).replace(".", ""))))
        selected = min(candidates, key=lambda candidate: candidate["bestValidationBce"])
        source = args.output / selected["candidate"] / "model.pt"
        shutil.copy2(source, args.output / "selected-model.pt")
        write_json(args.output / "model-config.json", selected["config"])
        write_json(args.output / "feature-config.json", dict(featureNames=names, trainPriorProbability=prior,
            featureEncoding="bubble-state-features-v1", inputContract="float board and causal-history features; binary historical responses"))
        selection = dict(selectionMetric=run["selectionMetric"], selectedCandidate=selected["candidate"],
            selectedEpoch=selected["selectedEpoch"], selectedValidationBce=selected["selectedValidationBce"],
            selectedTrainBce=selected["selectedTrainBce"], candidates=candidates, testUsedForSelection=False)
        write_json(args.output / "selection.json", selection)
        run.update(status="completed", completedAt=datetime.now(timezone.utc).isoformat(),
            selectedCandidate=selected["candidate"], selectedEpoch=selected["selectedEpoch"],
            selectedValidationBce=selected["selectedValidationBce"], selectedTrainBce=selected["selectedTrainBce"],
            optimizerSteps=sum(candidate["optimizerSteps"] for candidate in candidates),
            checkpointSha256=sha256(args.output / "selected-model.pt"),
            limitations=["Shared features handle unseen boards without question-ID OOV; this does not guarantee predictive quality.",
                         "Small learner cohort and few incorrect validation targets limit selection reliability.",
                         "Old test has already been viewed; it is not an untouched independent confirmation.",
                         "This feature contract is not compatible with the existing serving ONNX interface."])
        write_json(run_path, run)
        print(json.dumps(run, indent=2), flush=True)
        return run
    except BaseException as error:
        run.update(status="failed", failureType=type(error).__name__, failureMessage=str(error),
                   failedAt=datetime.now(timezone.utc).isoformat())
        write_json(run_path, run)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experimental", action="store_true", required=True)
    return run_experiment(parser.parse_args(argv))


if __name__ == "__main__":
    main()
