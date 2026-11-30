"""Train an offline probability-of-completion model on verified learner attempts."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from completion_features import (ACTION_HISTORY_FEATURES, CONTEXT_FEATURES, HISTORY_FEATURES,
                                 LESSONS, LEVELS, SELECTABLE, TARGET, action_features, features)
from completion_holdout import evaluate_holdout
from prepare_game_dataset import learner_split


SEED = 42
FOLD_COUNT = 3
REGULARIZATION_C = 0.3
NEAR_TARGET = (0.65, 0.75)


def examples(attempts, *, action_history=False):
    by_learner = defaultdict(list)
    for row in attempts:
        if row["playUnit"] == "selectable_difficulty" and row["lessonId"] in SELECTABLE:
            by_learner[row["learnerId"]].append(row)
    result = []
    for learner, rows in sorted(by_learner.items()):
        verified = []
        for row in rows:
            if type(row["verifiedPassed"]) is bool and row["terminalAt"] and row["terminalReceivedAt"]:
                if action_history and any(type(row.get(key)) is not int or row[key] < 0
                                          for key in ("verifiedFirstCorrect", "verifiedFirstIncorrect")):
                    raise ValueError("--action-history requires nonnegative integer verifiedFirstCorrect and "
                                     "verifiedFirstIncorrect on verified attempts; re-export the snapshot")
                # Both playing and server receipt must precede the decision.
                finished = datetime.fromisoformat(row["terminalAt"])
                received = datetime.fromisoformat(row["terminalReceivedAt"])
                verified.append((max(finished, received), row))
        verified.sort(key=lambda pair: pair[0])
        seen_choice = set()
        for row in sorted(rows, key=lambda r: (datetime.fromisoformat(r["startedAt"]), r["attemptId"])):
            lesson, candidate = row["lessonId"], row["difficulty"]
            if candidate not in LEVELS or not row["afterEasyPass"]:
                continue
            first_choice = lesson not in seen_choice
            seen_choice.add(lesson)
            if type(row["verifiedPassed"]) is not bool:
                continue
            decision_at = datetime.fromisoformat(row["startedAt"])
            available = [(at, prior) for at, prior in verified
                         if at < decision_at and prior["attemptId"] != row["attemptId"]]
            easy = [(at, prior) for at, prior in available if prior["lessonId"] == lesson
                    and prior["difficulty"] == "easy" and prior["verifiedPassed"]]
            if not easy:
                continue
            easy_at, easy_attempt = easy[0] if first_choice else easy[-1]
            # Score the first choice with the history available when Easy was confirmed.
            history = [prior for at, prior in available if not first_choice or at <= easy_at]
            game_history = [prior for prior in history if prior["lessonId"] == lesson]
            actions = action_features(history, easy_attempt) if action_history else []
            result.append({
                "learner": learner, "lesson": lesson, "difficulty": candidate, "source": row["source"],
                "passed": int(row["verifiedPassed"]), "firstChoice": first_choice,
                "features": [features(history, game_history, easy_attempt, lesson, level) + actions for level in LEVELS],
            })
    return result


def learner_folds(rows):
    learners = {row["learner"] for row in rows}
    failed = {row["learner"] for row in rows if not row["passed"]}
    if len(failed) < FOLD_COUNT or not any(row["passed"] for row in rows):
        raise ValueError(f"Cross-validation needs both outcomes and at least {FOLD_COUNT} learners with failures")
    rng = random.Random(SEED)
    folds = [set() for _ in range(FOLD_COUNT)]
    for group in (failed, learners - failed):
        ordered = sorted(group)
        rng.shuffle(ordered)
        for index, learner in enumerate(ordered):
            folds[index % FOLD_COUNT].add(learner)
    return folds


def counts(rows):
    return {
        "attempts": len(rows), "learners": len({r["learner"] for r in rows}),
        "passed": sum(r["passed"] for r in rows), "failed": sum(not r["passed"] for r in rows),
        "learnersWithFailure": len({r["learner"] for r in rows if not r["passed"]}),
    }


def losses(labels, probabilities):
    bounded = np.clip(probabilities, 1e-9, 1 - 1e-9)
    bce = -(labels * np.log(bounded) + (1 - labels) * np.log1p(-bounded))
    return np.column_stack((bce, (probabilities - labels) ** 2))


def metrics(rows, labels, probabilities):
    if not len(labels):
        return counts(rows)
    bce, brier = losses(labels, probabilities).mean(axis=0)
    near = (NEAR_TARGET[0] <= probabilities) & (probabilities <= NEAR_TARGET[1])
    near_rows = [row for row, include in zip(rows, near) if include]
    both_outcomes = len(np.unique(labels)) == 2
    return {
        **counts(rows), "logLoss": float(bce), "brier": float(brier),
        "rocAuc": float(roc_auc_score(labels, probabilities)) if both_outcomes else None,
        "failureAveragePrecision": float(average_precision_score(1 - labels, 1 - probabilities))
        if both_outcomes else None,
        "meanPredictedPass": float(probabilities.mean()), "observedPass": float(labels.mean()),
        "near70": {**counts(near_rows), "meanPredictedPass": float(probabilities[near].mean()) if near.any() else None,
                   "observedPass": float(labels[near].mean()) if near.any() else None},
    }


def paired_intervals(rows, deltas):
    positions = defaultdict(list)
    for position, row in enumerate(rows):
        positions[row["learner"]].append(position)
    by_learner = [deltas[indices] for indices in positions.values()]
    totals = np.array([delta.sum(axis=0) for delta in by_learner])
    sizes = np.array([len(delta) for delta in by_learner])
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(sizes), size=(2000, len(sizes)))
    estimates = totals[samples].sum(axis=1) / sizes[samples].sum(axis=1)[:, np.newaxis]
    return dict(zip(("logLoss", "brier"), np.quantile(estimates, [0.025, 0.975], axis=0).T.tolist()))


def fit(values, labels):
    return LogisticRegression(C=REGULARIZATION_C, max_iter=1000).fit(values, labels)


def run(rows, *, action_history=False):
    labels = np.array([r["passed"] for r in rows])
    candidates = np.array([r["features"] for r in rows])
    feature_names = CONTEXT_FEATURES + HISTORY_FEATURES + (ACTION_HISTORY_FEATURES if action_history else [])
    if candidates.ndim != 3 or candidates.shape[1:] != (len(LEVELS), len(feature_names)):
        raise ValueError("Missing examples or feature dimensions do not match the selected action-history mode")
    played = np.array([LEVELS.index(r["difficulty"]) for r in rows])
    values = candidates[np.arange(len(rows)), played]
    cut = len(CONTEXT_FEATURES)
    predictions = {key: np.full(len(rows), np.nan) for key in ("prior", "lessonAndDifficulty", "personalized")}
    pairs = np.full((len(rows), len(LEVELS)), np.nan)
    reports = []
    for fold in learner_folds(rows):
        test = np.array([r["learner"] in fold for r in rows])
        train_rows = [r for r, held_out in zip(rows, test) if not held_out]
        test_rows = [r for r, held_out in zip(rows, test) if held_out]
        if not np.isnan(pairs[test]).all():
            raise RuntimeError("Learner appeared in more than one held-out fold")
        if len(np.unique(labels[~test])) != 2:
            raise ValueError("Both outcomes must be present in each training fold")
        predictions["prior"][test] = (labels[~test].sum() + 1) / ((~test).sum() + 2)
        context = fit(values[~test, :cut], labels[~test])
        predictions["lessonAndDifficulty"][test] = context.predict_proba(values[test, :cut])[:, 1]
        model = fit(values[~test], labels[~test])
        pairs[test] = model.predict_proba(candidates[test].reshape(-1, values.shape[1]))[:, 1].reshape(-1, len(LEVELS))
        predictions["personalized"][test] = pairs[test, played[test]]
        reports.append({
            "train": counts(train_rows), "heldOut": counts(test_rows),
            "heldOutByDifficulty": {level: counts([r for r in test_rows if r["difficulty"] == level])
                                    for level in LEVELS},
        })
    if not np.isfinite(pairs).all():
        raise RuntimeError("Missing held-out scores")
    first = np.array([r["firstChoice"] for r in rows])
    first_rows = [r for r in rows if r["firstChoice"]]
    chosen = np.abs(pairs - TARGET).argmin(axis=1)
    selected_probs = pairs[np.arange(len(rows)), chosen]
    near = (NEAR_TARGET[0] <= selected_probs) & (selected_probs <= NEAR_TARGET[1])
    personalized_loss = losses(labels, predictions["personalized"])
    evaluation = {
        "folds": reports,
        "results": {key: metrics(rows, labels, probs) for key, probs in predictions.items()},
        "firstChoiceResults": {key: metrics(first_rows, labels[first], probs[first])
                               for key, probs in predictions.items()},
        "personalizedMinusBaseline95PctBootstrap": {
            key: paired_intervals(rows, personalized_loss - losses(labels, predictions[key]))
            for key in ("prior", "lessonAndDifficulty")
        },
        "firstChoiceRecommendations": {
            "rule": "Minimize absolute distance to 0.70, prefer Medium on a tie.",
            "decisions": int(first.sum()),
            "medium": int(((chosen == 0) & first).sum()),
            "hard": int(((chosen == 1) & first).sum()),
            "near70": int((near & first).sum()),
            "matchedActualDifficulty": int(((chosen == played) & first).sum()),
            "minPredictedPass": float(selected_probs[first].min()) if first.any() else None,
            "maxPredictedPass": float(selected_probs[first].max()) if first.any() else None,
        },
        "byDifficulty": {level: counts([r for r in rows if r["difficulty"] == level]) for level in LEVELS},
        "byLesson": {lesson: counts([r for r in rows if r["lesson"] == lesson]) for lesson in LESSONS},
        "bySource": {source: counts([r for r in rows if r["source"] == source])
                     for source in sorted({r["source"] for r in rows})},
    }
    model = fit(values, labels)
    artifact = {
        "schemaVersion": 1, "predictionTarget": "attempt_pass", "status": "offline_research",
        "architecture": "l2-logistic-regression",
        "featureNames": feature_names,
        "intercept": float(model.intercept_[0]), "coefficients": model.coef_[0].tolist(),
        "targetProbability": TARGET, "candidates": list(LEVELS), "lessons": LESSONS,
    }
    weights = np.asarray(artifact["coefficients"])
    restored = 1 / (1 + np.exp(-(values @ weights + artifact["intercept"])))
    np.testing.assert_allclose(restored, model.predict_proba(values)[:, 1], rtol=0, atol=1e-12)
    return evaluation, artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Outcome export directory")
    parser.add_argument("--output", type=Path, required=True, help="New experiment directory")
    parser.add_argument("--action-history", action="store_true",
                        help="Include verified first-response counts and accuracy from Easy and earlier history")
    parser.add_argument("--holdout-test", action="store_true",
                        help="Reserve the exporter's stable test learners for evaluating the final weights")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output directory already exists")
    source = args.source / "attempts.jsonl"
    snapshot = json.loads((args.source / "summary.json").read_text(encoding="utf-8"))
    if snapshot["schemaVersion"] != 1 or snapshot["predictionTarget"] != "attempt_pass":
        parser.error("Unsupported outcome export")
    with source.open(encoding="utf-8") as records:
        rows = examples((json.loads(line) for line in records if line.strip()), action_history=args.action_history)
    development, test = rows, []
    if args.holdout_test:
        development = []
        for row in rows:
            if learner_split(SEED, row["learner"]) == "test":
                test.append(row)
            else:
                development.append(row)
    report, model = run(development, action_history=args.action_history)
    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report.update(
        snapshotAt=snapshot["snapshotAt"], sourceSha256=source_hash,
        runnerSha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        verifiedAfterEasyInExport=snapshot["afterEasyVerified"], evaluated=counts(development),
        excludedBecauseEasyUnavailable=snapshot["afterEasyVerified"]["attempts"] - len(rows),
        protocol={"splitBy": "learner", "folds": FOLD_COUNT, "seed": SEED, "l2C": REGULARIZATION_C,
                  "numpy": np.__version__, "scikitLearn": sklearn.__version__, "near70": list(NEAR_TARGET),
                  "outcome": "verifiedPassed", "history": "verified terminal received before target start",
                  "firstChoiceHistory": "stopped when the first verified Easy pass became available"},
    )
    if args.holdout_test:
        report["eligible"] = counts(rows)
        report["holdout"] = evaluate_holdout(development, test, model, fit, metrics, len(CONTEXT_FEATURES))
        report["protocol"]["holdout"] = {
            "partition": "Stable exporter learner_split with seed 42; test bucket held out",
            "development": "train and validation buckets; all cross-validation and the final fit use only these learners",
            "test": "Score the final exported weights on the test bucket",
        }
        model["trainingLearners"] = len({r["learner"] for r in development})
        model["trainingAttempts"] = len(development)
        model["trainingSplit"] = "train+validation"
    if args.action_history:
        report["protocol"]["actionHistory"] = {
            "features": ACTION_HISTORY_FEATURES,
            "counts": ["verifiedFirstCorrect", "verifiedFirstIncorrect"],
            "historyScope": "verified terminal attempts from the 13 selectable lessons available at the decision",
            "easyReference": "first available verified Easy pass for the first choice; latest available Easy pass for later choices",
            "accuracy": "(correct + 1) / (correct + incorrect + 2)",
        }
    model["sourceSha256"] = source_hash
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        folder = Path(temporary) / "result"
        folder.mkdir()
        for name, content in (("evaluation.json", report), ("model.json", model)):
            (folder / name).write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        folder.rename(args.output)
    print(json.dumps({"output": str(args.output), "evaluated": report["evaluated"],
                      "results": report["results"]}, indent=2))


if __name__ == "__main__":
    main()
