"""Stable question types for offline training on server-issued game logs."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SOURCE_ENCODING = "game-state-v1"
TRAINING_ENCODING = "game-task-v1"
TARGET = "next_action"
BUBBLE_CONTRACT = ("bubble-board-v1", "first_swap_opportunity")
BUBBLE_DESCENDING_CONTRACT = ("bubble-board-descending-v1", "first_swap_opportunity")
DECK_SIZES = {"easy": 4, "medium": 6, "hard": 8}
ORDERS = ("ascending", "descending")
MIXED_LESSONS = {"stack-mixed", "queue-mixed"}
TREE_ORDERS = {
    "tree-dfs": ("preorder", "inorder", "postorder"),
    "tree-bfs": ("left-first", "right-first"),
}
TREE_DIFFICULTIES = ("easy", "medium", "hard")


def tree_sizes(stage):
    return range(5 + 3 * (stage - 1), 8 + 3 * (stage - 1))


def curriculum_lessons(path: Path, *, collections_only=False):
    topics = json.loads(path.read_text(encoding="utf-8"))
    lessons = [lesson[0] for topic in topics if not collections_only or topic["id"] in {"stack", "queue"}
               for lesson in topic["lessons"]]
    required = MIXED_LESSONS if collections_only else MIXED_LESSONS | {"bubble"}
    if len(lessons) != len(set(lessons)) or not required.issubset(lessons) or (collections_only and "bubble" in lessons):
        raise ValueError("Invalid backend curriculum for this dataset")
    return lessons


def task(lesson, difficulty, **state):
    descriptor = dict(lessonId=lesson, difficulty=difficulty, **state)
    canonical = json.dumps(descriptor, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return dict(id="-".join(str(value) for value in descriptor.values()),
                questionId=f"{TRAINING_ENCODING}:{digest}", kcId=f"{lesson}.next_action.v1",
                **descriptor)


def game_catalog(lessons):
    exercises = []
    for lesson in lessons:
        if lesson == "bubble":
            continue
        for difficulty, size in DECK_SIZES.items():
            if lesson in MIXED_LESSONS:
                exercises.extend(task(lesson, difficulty, sortOrder=order, cardsInPlay=count)
                                 for order in ORDERS for count in range(size + 1))
            else:
                exercises.append(task(lesson, difficulty))
        if lesson in TREE_ORDERS:
            for stage, difficulty in enumerate(TREE_DIFFICULTIES, 1):
                exercises.extend(task(lesson, difficulty, order=order, nodeCount=size)
                                 for order in TREE_ORDERS[lesson] for size in tree_sizes(stage))
    return dict(schemaVersion=1, encodingVersion=TRAINING_ENCODING, predictionTarget=TARGET,
                exercises=exercises)


def collection_context(snapshot):
    """Extract non-answer features from the server's board before a move."""
    if not isinstance(snapshot, dict) or "sortOrder" not in snapshot:
        return None
    deck, cards = snapshot.get("input"), snapshot.get("cards")
    return dict(sortOrder=snapshot["sortOrder"],
                deckSize=len(deck) if isinstance(deck, list) else None,
                cardsInPlay=len(cards) if isinstance(cards, list) else None)


def task_type(row):
    """Return a catalog entry and the reason when a log cannot be classified."""
    lesson, difficulty = row["lessonId"], row.get("difficulty")
    if not isinstance(difficulty, str) or difficulty not in DECK_SIZES:
        return None, "unknown_difficulty"
    if lesson in TREE_ORDERS and "treeTraversal" in row:
        state = row["treeTraversal"]
        if not isinstance(state, dict):
            return None, "invalid_tree_traversal_state"
        stage, order, count = state.get("stage"), state.get("order"), state.get("nodeCount")
        if (type(stage) is not int or not 1 <= stage <= len(TREE_DIFFICULTIES)
                or order not in TREE_ORDERS[lesson] or type(count) is not int or count not in tree_sizes(stage)):
            return None, "invalid_tree_traversal_state"
        return task(lesson, TREE_DIFFICULTIES[stage - 1], order=order, nodeCount=count), None
    if lesson not in MIXED_LESSONS:
        return task(lesson, difficulty), None
    state = row.get("mixedOrdering")
    if state is None:
        return None, "legacy_mixed_rule"
    if not isinstance(state, dict):
        return None, "invalid_mixed_state"
    order, count = state.get("sortOrder"), state.get("cardsInPlay")
    size = DECK_SIZES[difficulty]
    if order not in ORDERS or state.get("deckSize") != size or type(count) is not int or not 0 <= count <= size:
        return None, "invalid_mixed_state"
    return task(lesson, difficulty, sortOrder=order, cardsInPlay=count), None
