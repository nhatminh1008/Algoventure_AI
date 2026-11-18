"""Evaluate a frozen game model on newly observed learner IDs without fitting.

The caller must provide the immutable training source and current read-only export.
Extra responses from old learners are excluded from the new-learner evaluation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bubble_task_types
from bubble_task_types import question_id
from export_game_observations import question_id as raw_question_id
from prepare_game_dataset import validate_rows
from train_game_task_simplekt import aggregate, baseline, digest, read, records, write


def identity(row):
    return row["learnerId"], row["attemptId"], row["sequence"]


def split_new_learners(old, current):
    """Exclude every known learner, even if their newly logged response is novel."""
    old_by_id = {identity(row): row for row in old}
    old_learners = {row["learnerId"] for row in old}
    current_by_id = {identity(row): row for row in current}
    if not old_by_id.keys() <= current_by_id.keys():
        raise ValueError("Current snapshot is missing original events or uses a different pseudonym key")
    for event_id, before in old_by_id.items():
        after = current_by_id[event_id]
        if any(before[field] != after[field] for field in ("response", "questionId", "kcId", "before")):
            raise ValueError("Previously frozen event content changed")
    grouped = defaultdict(list)
    extra_old_events = 0
    for row in current:
        if row["learnerId"] in old_learners:
            extra_old_events += identity(row) not in old_by_id
        else:
            grouped[row["learnerId"]].append(row)
    return grouped, old_learners, extra_old_events


def score_learner(session, rows, manifest):
    questions, responses = [], []
    predictions, labels = [], []
    unsupported = 0
    qv = manifest["questionVocab"]
    for row in rows:
        try:
            qid = question_id(row["before"])
        except ValueError:
            unsupported += 1
            continue
        if qid not in qv:
            unsupported += 1
            continue
        if questions:
            hq = np.asarray([questions[-199:]], dtype=np.int64)
            hr = np.asarray([responses[-199:]], dtype=np.int64)
            hc = np.zeros_like(hq)
            tq = np.asarray([[qv[qid]]], dtype=np.int64)
            feed = dict(qseqs=hq, cseqs=hc, rseqs=hr,
                shft_qseqs=np.concatenate((hq[:, 1:], tq), axis=1),
                shft_cseqs=hc, shft_rseqs=np.concatenate((hr[:, 1:], np.zeros((1, 1), dtype=np.int64)), axis=1))
            prediction = session.run([manifest["outputName"]], feed)[0]
            predictions.append(float(prediction[0, -1]))
            labels.append(row["response"])
        questions.append(qv[qid]); responses.append(row["response"])
    return dict(learnerId=rows[0]["learnerId"], labels=labels, probabilities=predictions), responses, unsupported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True, help="Original enriched observations used by train/val/test")
    parser.add_argument("--current", type=Path, required=True, help="New read-only export with the same pseudonym key")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New report file; never overwritten")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Evaluation output already exists")
    old, current = records(args.original), records(args.current)
    manifest, selection = read(args.manifest), read(args.training / "selection.json")
    data = read(args.training / "dataset/dataset.json")
    model_path = args.manifest.parent / manifest["modelFile"]
    if (digest(args.original) != data["observationsSha256"]
            or digest(bubble_task_types.__file__) != manifest["questionEncoderSha256"]
            or digest(model_path) != manifest["modelSha256"]
            or manifest["architecture"] != "simplekt" or manifest["historyScope"] != "minigame"
            or selection["testUsedForSelection"] is not False):
        raise ValueError("Frozen model/source mismatch")
    validate_rows(current, "bubble-board-v1")
    for row in current:
        if (row["activity"] != "minigame" or row["lessonId"] != "bubble"
                or row["kcId"] != "bubble.next_swap.v1"
                or raw_question_id(row["before"]) != row["questionId"]):
            raise ValueError("Current export has incompatible or changed board provenance")
    grouped, old_learners, extra_old_events = split_new_learners(old, current)
    settings = ort.SessionOptions(); settings.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model_path), sess_options=settings, providers=["CPUExecutionProvider"])
    predictions, baseline_rows, excluded = [], [], 0
    for learner in sorted(grouped):
        prediction, responses, unsupported = score_learner(session, grouped[learner], manifest)
        excluded += unsupported
        if prediction["labels"]:
            predictions.append(prediction)
            baseline_rows.append(dict(learnerId=learner, responses=responses))
    train = records(args.training / "dataset/train.jsonl")
    training_labels = [y for row in train for y in row["responses"][1:]]
    prior = sum(training_labels) / len(training_labels)
    result = dict(status="completed", scope="New-learner game diagnostic of frozen model; no fitting or selection",
        evaluatedAt=datetime.now(timezone.utc).isoformat(), modelVersion=manifest["modelVersion"],
        manifestSha256=digest(args.manifest), modelSha256=manifest["modelSha256"],
        selectionSha256=digest(args.training / "selection.json"), originalObservationsSha256=digest(args.original),
        currentObservationsSha256=digest(args.current), newLearners=len(grouped), scoredLearners=len(predictions),
        newLearnerObservations=sum(map(len, grouped.values())), unsupportedObservations=excluded,
        oldLearnersExcluded=len({row["learnerId"] for row in current if row["learnerId"] in old_learners}),
        additionalOldLearnerObservationsExcluded=extra_old_events,
        model=aggregate(predictions) if predictions else None,
        trainPriorBaseline=aggregate(baseline(baseline_rows, prior, False)) if predictions else None,
        causalHistoryBaseline=aggregate(baseline(baseline_rows, prior, True)) if predictions else None,
        modelChanged=False, selectedUsingTheseLearners=False, qualityValidated=False,
        uncertainty="Too few new learners for a reliable learner-level quality assessment",
        limitations=["A new pseudonymous account is not proof of an independent, unassisted study participant.",
            "Results do not establish causal learning gains or TC superiority.",
            "Unsupported board types are excluded and reported, never remapped to trained IDs."])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
