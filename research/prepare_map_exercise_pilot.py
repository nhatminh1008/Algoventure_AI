"""Prepare the map exercise pilot, keeping verified logs and simulated labels distinct."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

ENCODING = "game-exercise-v1"
TARGET = "next_action"
LEGACY = {"bubble": range(3), "stack-push": range(1), "stack-pop": range(1),
          "queue-enqueue": range(1), "queue-dequeue": range(1)}
LEVELS = ("easy", "medium", "hard")


def history_question(lesson, level):
    return ENCODING + ":" + hashlib.sha256(f"{lesson}:{level}".encode()).hexdigest()


def concept(lesson):
    return f"{lesson}.next_action.v1"


def board_burden(lesson, board):
    """Heuristic prior for simulated opening choices on a specific native board."""
    if lesson in {"selection", "insertion", "merge", "quick", "stack-mixed", "queue-mixed"}:
        values = board["input"]
        direction = 1 if board["sortOrder"] == "ascending" else -1
        return 0.04 * sum(direction * (a - b) > 0 for i, a in enumerate(values) for b in values[i + 1:])
    if lesson in {"linear", "binary", "linked-search"}:
        values = board["values"]
        index = values.index(board["target"])
        return 0.13 * (index if lesson != "binary" else abs(index - len(values) // 2))
    if "edges" in board:
        return 0.18 * sum(edge["from"] == 0 or edge["to"] == 0 for edge in board["edges"]) + 0.08 * len(board["edges"])
    if "nodes" in board:
        return 0.13 * len(board["nodes"]) + 0.25 * (board.get("order") in ("postorder", "right-first"))
    if "rows" in board:
        graph = board.get("graph") or {}
        return (0.075 * len(board["values"]) + 0.08 * sum(board["holes"])
                + 0.04 * sum(board["targets"]) + 0.025 * len(graph.get("edges", [])))
    values = board.get("values", board.get("input", []))
    return 0.04 * len(values) + 0.025 * sum(abs(a - b) for a, b in zip(values[:4], values[1:4]))


def verified_rows(path, groups, candidates):
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            lesson = row.get("lessonId")
            if (row.get("isQa") is not False or row.get("source") != "map" or row.get("activity") != "minigame"
                    or row.get("inputProvenance") != "server_challenge" or row.get("serverVerified") is not True
                    or row.get("inputVerified") is not True or row.get("difficulty") not in LEVELS):
                continue
            level = LEVELS.index(row["difficulty"])
            stage = row.get("stage") or (row.get("treeTraversal") or {}).get("stage")
            if (lesson.startswith(("linked-", "tree-", "bst-", "matrix")) and type(stage) is int):
                level = stage - 1
            if (lesson, level) not in groups:
                continue
            exact = candidates.get(row.get("mapExerciseId")) if row.get("opportunity") == 1 else None
            question = exact["questionId"] if exact and (lesson, level) == (exact["lessonId"], exact["level"]) else history_question(lesson, level)
            yield {**row, "encodingVersion": ENCODING, "predictionTarget": TARGET,
                   "questionId": question, "kcId": concept(lesson)}


def simulated_rows(boards, groups, seed=1646, learners=112):
    rng = random.Random(seed)
    for learner in range(learners):
        competence = rng.gauss(0.0, 1.0)
        sequence = [(lesson, level, None) for lesson, level in groups for _ in range(2)]
        sequence += [(row["lessonId"], row["level"], row) for row in boards]
        rng.shuffle(sequence)
        confidence = defaultdict(lambda: rng.gauss(0.0, 0.55))
        for index, (lesson, level, row) in enumerate(sequence, 1):
            burden = row["burden"] if row else 0.66
            logit = 1.12 + competence + confidence[lesson] - 0.48 * level - burden
            score = 1 / (1 + math.exp(-logit))
            answer = int(rng.random() < score)
            yield dict(learnerId=f"map-simulation-{learner}", attemptId=f"map-sim-{learner}",
                       sequence=index, lessonId=lesson, difficulty=LEVELS[level], kcId=concept(lesson),
                       questionId=row["questionId"] if row else history_question(lesson, level),
                       response=answer, activity="minigame", source="map", isQa=False,
                       encodingVersion=ENCODING, predictionTarget=TARGET, inputProvenance="simulated_map_exercise",
                       serverVerified=False, inputVerified=False)
            confidence[lesson] += 0.045


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boards", type=Path, required=True)
    parser.add_argument("--verified", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    input_boards = json.loads(args.boards.read_text(encoding="utf-8-sig"))
    boards = [{**row, "burden": board_burden(row["lessonId"], row["board"])} for row in input_boards]
    candidates = [{key: row[key] for key in ("id", "lessonId", "questionId", "level")}
                  | {"kcId": concept(row["lessonId"])} for row in boards]
    by_id = {row["id"]: row for row in candidates}
    groups = sorted({(row["lessonId"], row["level"]) for row in boards}
                    | {(lesson, level) for lesson, levels in LEGACY.items() for level in levels})
    args.output.mkdir(parents=True, exist_ok=False)
    lines = [*verified_rows(args.verified, set(groups), by_id), *simulated_rows(boards, groups)]
    (args.output / "observations.jsonl").write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in lines), encoding="utf-8")
    (args.output / "catalog.json").write_text(json.dumps(dict(schemaVersion=1, encodingVersion=ENCODING,
        predictionTarget=TARGET, exercises=candidates), indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(lines)} observations for {len(candidates)} exact boards.")


if __name__ == "__main__":
    main()

