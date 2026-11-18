"""Train and retrospectively evaluate standard simpleKT on verified Bubble types.

This is a game adaptation run, not a repeat of the completed public-data research.
It never changes existing snapshots, checkpoints, or the active serving package.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
import zipfile

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bubble_task_types import QUESTION_ENCODING, question_id, task_descriptor
import bubble_task_types
from audit_csedm import ARCHIVE_SHA, source_model
from export_game_observations import question_id as raw_question_id
from prepare_game_dataset import validate_rows
from train_game_simplekt import tensors

KC = "bubble.next_swap.v1"
SPLITS = ("train", "validation", "test")
SEEDS = (42, 43, 44)
CATALOG = [
    {"id": "bubble-5-v2", "input": [5, 1, 4, 2, 3]},
    {"id": "bubble-7-v2", "input": [7, 2, 6, 1, 5, 3, 4]},
    {"id": "bubble-8-v2", "input": [8, 3, 7, 2, 6, 1, 5, 4]},
]
CONFIG = dict(d_model=128, n_blocks=1, dropout=.1, d_ff=128, final_fc_dim=128,
              final_fc_dim2=128, num_attn_heads=4, seq_len=200, emb_type="qid")
PROTOCOL = dict(schemaVersion=1, architecture="simplekt", questionEncodingVersion=QUESTION_ENCODING,
    seeds=list(SEEDS), modelConfig=CONFIG, optimizer="Adam", learningRate=.001,
    weightDecay=.0001, gradientClip=1.0, maxEpochs=50, earlyStopPatience=8,
    earlyStopMinDelta=.00001, selection="lowest validation BCE across fixed seeds and epochs",
    calibration="none", calibrationReason="Only four validation learners and five incorrect targets; no calibrator fitted",
    historyScope="minigame", classificationThreshold=.5, targetCorrectness=.70,
    bootstrapUnit="learner", bootstrapReplicates=2000, bootstrapSeed=20261118,
    evaluation="retrospective reused test; no claim of untouched test or learning gains")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def candidate_rows():
    result = []
    for row in CATALOG:
        values = row["input"]
        pair = next(i for i in range(len(values) - 1) if values[i] > values[i + 1])
        before = {"items": [{"value": value} for value in values], "pair": pair,
                  "end": len(values) - 1, "pass": 1}
        result.append({**row, "lessonId": "bubble", "kcId": KC, "before": before,
                       "questionId": raw_question_id(before), "modelQuestionId": question_id(before),
                       "taskDescriptor": task_descriptor(before)})
    return result


def prepare(source, output):
    meta = read(source / "dataset.json")
    for name in ("observations.jsonl", "learner-splits.json"):
        if digest(source / name) != meta["filesSha256"][name]:
            raise ValueError("Source snapshot checksum changed: " + name)
    rows = records(source / "observations.jsonl")
    assignments = read(source / "learner-splits.json")
    validate_rows(rows, "bubble-board-v1")
    grouped = defaultdict(list)
    for row in rows:
        if (row["activity"] != "minigame" or row["lessonId"] != "bubble" or row["kcId"] != KC
                or raw_question_id(row["before"]) != row["questionId"]):
            raise ValueError("Incompatible source event or pre-action board")
        grouped[row["learnerId"]].append(row)
    if set(grouped) != set(assignments) or set(assignments.values()) != set(SPLITS):
        raise ValueError("Source learner split is incomplete")
    training = [row for row in rows if assignments[row["learnerId"]] == "train"]
    qv = {qid: index for index, qid in enumerate(sorted({question_id(row["before"]) for row in training}))}
    vocab = dict(questionVocab=qv, kcVocab={KC: 0}, questionOovId=len(qv), kcOovId=1,
                 numQuestions=len(qv) + 1, numConcepts=2)
    output.mkdir(parents=True, exist_ok=False)
    prepared, summary = {}, {}
    for split in SPLITS:
        prepared[split] = []
        for learner in sorted(grouped):
            if assignments[learner] != split:
                continue
            history = grouped[learner]
            if not 2 <= len(history) <= 200:
                raise ValueError("This snapshot requires one complete 2..200 response learner sequence")
            prepared[split].append(dict(learnerId=learner, start=0,
                questions=[qv.get(question_id(row["before"]), len(qv)) for row in history],
                concepts=[0] * len(history), responses=[row["response"] for row in history]))
        original = {row["learnerId"]: row for row in records(source / (split + ".jsonl"))}
        for row in prepared[split]:
            if row["responses"] != original[row["learnerId"]]["responses"]:
                raise ValueError("Original target chronology changed")
        labels = [value for row in prepared[split] for value in row["responses"][1:]]
        summary[split] = dict(learners=len(prepared[split]), observations=sum(len(r["responses"]) for r in prepared[split]),
            sequences=len(prepared[split]), scoredTargets=len(labels), correctTargets=sum(labels),
            incorrectTargets=len(labels) - sum(labels), questionOov=sum(q == len(qv) for r in prepared[split] for q in r["questions"]))
        (output / (split + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in prepared[split]), encoding="utf-8")
    coverage = []
    for candidate in candidate_rows():
        matching = [row for row in training if question_id(row["before"]) == candidate["modelQuestionId"]]
        coverage.append(dict(id=candidate["id"], rawQuestionId=candidate["questionId"],
            modelQuestionId=candidate["modelQuestionId"], taskDescriptor=candidate["taskDescriptor"],
            trainObservations=len(matching), trainLearners=len({r["learnerId"] for r in matching})))
    if any(row["questionOov"] for row in summary.values()) or any(not row["trainObservations"] for row in coverage):
        raise ValueError("This run requires complete supported type coverage; do not invent OOV embeddings")
    report = dict(schemaVersion=1, encodingVersion="bubble-board-v1", questionEncodingVersion=QUESTION_ENCODING,
        predictionTarget="first_swap_opportunity", sequenceLength=200, datasetPrepared=True, deploymentReady=False,
        historyScope="minigame", splits=summary, splitSeed=42, splitMethod="Original immutable learner assignments and ordering",
        observationsSha256=digest(source / "observations.jsonl"), originalSplitSha256=digest(source / "learner-splits.json"),
        originalMetadataSha256=digest(source / "dataset.json"), questionEncoderSha256=digest(bubble_task_types.__file__),
        candidateCoverage=coverage, questionTypes=len(qv),
        inputProvenanceCounts=dict(Counter(row["inputProvenance"] for row in rows)),
        limitations=["Previously inspected test is retrospective.", "Non-QA accounts are not verified study participants.",
                     "Minigame responses do not establish supplementary-practice effectiveness."])
    write(output / "dataset.json", report)
    write(output / "vocab.json", vocab)
    write(output / "learner-splits.json", assignments)
    write(output / "catalog.json", dict(schemaVersion=1, encodingVersion="bubble-board-v1", exercises=candidate_rows()))
    return report, vocab, prepared


def predict(model, rows, vocab):
    result = []
    model.eval()
    with torch.inference_mode():
        for row in rows:
            feed = tensors(row, vocab, 200)
            probability = model(feed)[0, 1:].numpy().astype(float)
            if len(probability) != len(row["responses"]) - 1 or not np.isfinite(probability).all():
                raise ValueError("Invalid model probabilities")
            result.append(dict(learnerId=row["learnerId"], labels=row["responses"][1:], probabilities=probability.tolist()))
    return result


def metrics(labels, probability):
    y, p = np.asarray(labels, dtype=int), np.asarray(probability, dtype=float)
    if len(y) != len(p) or not len(y) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid evaluation inputs")
    clipped = np.clip(p, 1e-7, 1 - 1e-7)
    positive, negative = y == 1, y == 0
    correct_recall = float((p[positive] >= .5).mean()) if positive.any() else None
    incorrect_recall = float((p[negative] < .5).mean()) if negative.any() else None
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(float((bins == k).mean()) * abs(float(p[bins == k].mean() - y[bins == k].mean()))
              for k in range(10) if (bins == k).any())
    brier = float(np.mean((p - y) ** 2))
    return dict(targets=len(y), correctTargets=int(y.sum()), incorrectTargets=int((1 - y).sum()),
        bce=float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))), brier=brier,
        rmse=float(np.sqrt(brier)), auc=float(roc_auc_score(y, p)) if positive.any() and negative.any() else None,
        incorrectAveragePrecision=float(average_precision_score(1 - y, 1 - p)) if negative.any() else None,
        accuracy=float(((p >= .5) == y).mean()), correctRecall=correct_recall, incorrectRecall=incorrect_recall,
        balancedAccuracy=(correct_recall + incorrect_recall) / 2 if correct_recall is not None and incorrect_recall is not None else None,
        ece10=ece, predictionMinimum=float(p.min()), predictionMaximum=float(p.max()), predictionMean=float(p.mean()))


def aggregate(predictions):
    return metrics([y for row in predictions for y in row["labels"]], [p for row in predictions for p in row["probabilities"]])


def baseline(rows, prior, causal):
    result = []
    for row in rows:
        responses = row["responses"]
        probability = [(sum(responses[:i]) + 5 * prior) / (i + 5) if causal else prior for i in range(1, len(responses))]
        result.append(dict(learnerId=row["learnerId"], labels=responses[1:], probabilities=probability))
    return result


def learner_bootstrap(predictions, reference):
    if [r["learnerId"] for r in predictions] != [r["learnerId"] for r in reference]:
        raise ValueError("Bootstrap baseline learners differ")
    rng = np.random.default_rng(PROTOCOL["bootstrapSeed"])
    draws = {key: [] for key in ("bce", "brier", "auc", "bceDeltaVsTrainPrior")}
    for _ in range(PROTOCOL["bootstrapReplicates"]):
        indices = rng.integers(0, len(predictions), size=len(predictions))
        sampled = [predictions[i] for i in indices]
        current, base = aggregate(sampled), aggregate([reference[i] for i in indices])
        for key in ("bce", "brier", "auc"):
            if current[key] is not None:
                draws[key].append(current[key])
        draws["bceDeltaVsTrainPrior"].append(current["bce"] - base["bce"])
    return dict(unit="learner", learners=len(predictions), replicates=PROTOCOL["bootstrapReplicates"],
        scope="Exploratory conditional percentile intervals; only three reused test learners; not a quality gate",
        intervals={key: dict(low=float(np.quantile(values, .025)), high=float(np.quantile(values, .975)), validDraws=len(values))
                   for key, values in draws.items()})


def train_one(cls, dataset, vocab, output, seed):
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    train_rows, validation_rows = records(dataset / "train.jsonl"), records(dataset / "validation.jsonl")
    feeds = [tensors(row, vocab, 200) for row in train_rows]
    model = cls(n_question=vocab["numConcepts"], n_pid=vocab["numQuestions"], **CONFIG)
    optimizer = torch.optim.Adam(model.parameters(), lr=PROTOCOL["learningRate"], weight_decay=PROTOCOL["weightDecay"])
    history, best, last_material, steps = [], float("inf"), float("inf"), 0
    stale = 0
    checkpoint = output / "experimental-simplekt.pt"
    for epoch in range(1, PROTOCOL["maxEpochs"] + 1):
        model.train(); order = list(range(len(feeds))); random.shuffle(order)
        train_loss = []
        for index in order:
            feed = feeds[index]; optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.binary_cross_entropy(model(feed)[:, 1:], feed["shft_rseqs"].float())
            if not torch.isfinite(loss): raise ValueError("Non-finite training loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step(); steps += 1; train_loss.append(float(loss.detach()))
        score = aggregate(predict(model, validation_rows, vocab))["bce"]
        history.append(dict(epoch=epoch, trainingMeanSequenceBce=float(np.mean(train_loss)), validationBce=score))
        if score < best:
            best, best_epoch = score, epoch; torch.save(model.state_dict(), checkpoint)
        if score < last_material - PROTOCOL["earlyStopMinDelta"]:
            last_material, stale = score, 0
        else:
            stale += 1
        print(json.dumps(dict(seed=seed, epoch=epoch, validationBce=score)), flush=True)
        if stale >= PROTOCOL["earlyStopPatience"]: break
    write(output / "model-config.json", CONFIG); write(output / "vocab.json", vocab)
    run = dict(status="completed", architecture="simplekt", purpose="experimental game adaptation",
        encodingVersion="bubble-board-v1", questionEncodingVersion=QUESTION_ENCODING,
        predictionTarget="first_swap_opportunity", historyScope="minigame", evaluationStatus="deferred", deploymentReady=False,
        seed=seed, epochsCompleted=epoch, selectedEpoch=best_epoch, bestValidationLoss=best,
        optimizerSteps=steps, trainingSequences=len(train_rows), validationSequences=len(validation_rows),
        checkpointSha256=digest(checkpoint), sourceArchiveSha256=ARCHIVE_SHA,
        questionEncoderSha256=digest(bubble_task_types.__file__), torchVersion=torch.__version__,
        datasetFilesSha256={name: digest(dataset / name) for name in
                           ("train.jsonl", "validation.jsonl", "vocab.json", "dataset.json", "learner-splits.json")})
    write(output / "run.json", run); write(output / "training-history.json", history)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Existing immutable enriched game snapshot")
    parser.add_argument("--archive", type=Path, required=True, help="Pinned simpleKT source archive")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    args = parser.parse_args()
    if digest(args.archive) != ARCHIVE_SHA: raise ValueError("Pinned source archive hash mismatch")
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "protocol.json", {**PROTOCOL, "recordedAt": datetime.now(timezone.utc).isoformat(),
        "sourceObservationsSha256": digest(args.source / "observations.jsonl"),
        "questionEncoderSha256": digest(bubble_task_types.__file__), "trainerSha256": digest(__file__)})
    data, vocab, _ = prepare(args.source, args.output / "dataset")
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    with zipfile.ZipFile(args.archive) as archive:
        cls = source_model(archive, args.output / "pinned_source")
    runs = [train_one(cls, args.output / "dataset", vocab, args.output / f"seed-{seed}", seed) for seed in SEEDS]
    selected = min(runs, key=lambda run: (run["bestValidationLoss"], run["seed"]))
    selection = dict(selectedSeed=selected["seed"], selectedEpoch=selected["selectedEpoch"],
        checkpointSha256=selected["checkpointSha256"], selectedValidationBce=selected["bestValidationLoss"],
        calibration="none", criterion=PROTOCOL["selection"], testUsedForSelection=False,
        frozenAt=datetime.now(timezone.utc).isoformat(), seeds=runs)
    write(args.output / "selection.json", selection)
    # Read test sequences only after writing the frozen selection.
    test_rows = records(args.output / "dataset" / "test.jsonl")
    train_rows = records(args.output / "dataset" / "train.jsonl")
    labels = [y for row in train_rows for y in row["responses"][1:]]
    prior = sum(labels) / len(labels)
    model = cls(n_question=vocab["numConcepts"], n_pid=vocab["numQuestions"], **CONFIG)
    model.load_state_dict(torch.load(args.output / f"seed-{selected['seed']}" / "experimental-simplekt.pt", map_location="cpu", weights_only=True))
    actual = predict(model, test_rows, vocab)
    fixed, causal = baseline(test_rows, prior, False), baseline(test_rows, prior, True)
    evaluation = dict(status="completed", scope="Retrospective game-only evaluation; existing public research unchanged",
        selectedSeed=selected["seed"], selectedEpoch=selected["selectedEpoch"], checkpointSha256=selected["checkpointSha256"],
        selectionSha256=digest(args.output / "selection.json"), testLearners=len(test_rows), model=aggregate(actual),
        trainPrior=prior, trainPriorBaseline=aggregate(fixed), causalHistoryBaseline=aggregate(causal),
        learnerBootstrap=learner_bootstrap(actual, fixed), classificationThreshold=.5, calibration="none",
        validationSelectionOnly=True, testPreviouslyExposed=True, qualityValidated=False,
        limitations=["Three test learners and eight incorrect targets give weak uncertainty estimates.",
                     "Task encoding redesign followed earlier test inspection; this is not a new independent test.",
                     "Counterfactual recommendation outcomes and learning gains are not identified by these logs.",
                     "Model support is restricted to distinct-value Bubble boards of lengths 5, 7, 8."])
    write(args.output / "evaluation.json", evaluation)
    write(args.output / "test-predictions.json", actual)
    print(json.dumps(dict(selectedSeed=selected["seed"], selectedValidationBce=selected["bestValidationLoss"],
                         test=evaluation["model"], output=str(args.output.resolve())), indent=2), flush=True)


if __name__ == "__main__":
    main()
