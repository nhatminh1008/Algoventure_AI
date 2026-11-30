"""Evaluate a frozen completion model on learners excluded from development."""

import numpy as np


def _arrays(rows, levels):
    candidates = np.asarray([row["features"] for row in rows], dtype=float)
    played = np.asarray([levels.index(row["difficulty"]) for row in rows])
    values = candidates[np.arange(len(rows)), played]
    labels = np.asarray([row["passed"] for row in rows], dtype=int)
    return candidates, played, values, labels


def _counts(rows):
    return {
        "learners": len({row["learner"] for row in rows}),
        "attempts": len(rows),
        "passed": sum(int(row["passed"]) for row in rows),
        "failed": sum(not row["passed"] for row in rows),
    }


def evaluate_holdout(development, test, model, fit, metrics, context_size):
    """Fit the two baselines on development and score the exported model as is."""
    if len(development) == 0 or len(test) == 0:
        raise ValueError("Completion evaluation needs nonempty development and test sets")
    if {r["learner"] for r in development}.intersection(r["learner"] for r in test):
        raise ValueError("Development and test learners overlap")
    levels = model["candidates"]
    if list(levels) != ["medium", "hard"] or model["targetProbability"] != 0.70:
        raise ValueError("Expected Medium and Hard candidates with target probability 0.70")
    _, _, train_values, train_labels = _arrays(development, levels)
    candidates, played, values, labels = _arrays(test, levels)
    if len(np.unique(train_labels)) != 2:
        raise ValueError("Development needs both completion outcomes for the baseline")

    scores = candidates @ np.asarray(model["coefficients"]) + model["intercept"]
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite completion scores")
    pairs = np.exp(-np.logaddexp(0, -scores))
    actual = pairs[np.arange(len(test)), played]
    prior = (train_labels.sum() + 1) / (len(train_labels) + 2)
    context = fit(train_values[:, :context_size], train_labels)
    predictions = {
        "prior": np.full(len(test), prior),
        "lessonAndDifficulty": context.predict_proba(values[:, :context_size])[:, 1],
        "personalized": actual,
    }

    first = np.asarray([r["firstChoice"] for r in test], dtype=bool)
    first_rows = [r for r in test if r["firstChoice"]]
    first_pairs = pairs[first]
    recommended = np.abs(first_pairs - model["targetProbability"]).argmin(axis=1)
    selected = first_pairs[np.arange(len(first_rows)), recommended]
    matched = recommended == played[first]
    matched_rows = [row for row, same in zip(first_rows, matched) if same]
    return {
        "development": _counts(development),
        "test": _counts(test),
        "results": {key: metrics(test, labels, p) for key, p in predictions.items()},
        "firstChoiceResults": {key: metrics(first_rows, labels[first], p[first]) for key, p in predictions.items()},
        "firstChoiceRecommendations": {
            "decisions": len(first_rows),
            "medium": int((recommended == 0).sum()),
            "hard": int((recommended == 1).sum()),
            "actualDifficulty": {level: int((played[first] == i).sum()) for i, level in enumerate(levels)},
            "matchedActualDifficulty": int(matched.sum()),
            "matchedResults": metrics(matched_rows, labels[first][matched], selected[matched]),
            "near70": int(((selected >= 0.65) & (selected <= 0.75)).sum()),
            "minPredictedPass": float(selected.min()) if selected.size else None,
            "maxPredictedPass": float(selected.max()) if selected.size else None,
        },
    }
