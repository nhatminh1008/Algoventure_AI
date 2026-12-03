"""Build a local Dequeue pilot dataset with separate real and simulated provenance."""
import argparse
import hashlib
import json
from math import exp, log
from pathlib import Path
from random import Random

LESSON = "queue-dequeue"
ENCODING = "game-state-v1"
TARGET = "next_action"
KC = LESSON + ".next_action.v1"


def question(size, step):
    state = dict(lessonId=LESSON, stage=1, collectionRulesVersion=1, inputSize=size, step=step)
    payload = json.dumps(state, separators=(",", ":"), sort_keys=True).encode()
    return ENCODING + ":" + hashlib.sha256(payload).hexdigest()


def simulations(sizes, learners, seed):
    random = Random(seed)
    for learner in range(learners):
        # Equal weight for the front card models guessing. Higher weights model more reliable front selection.
        front_weight = exp(random.uniform(0, log(24)))
        sizes_in_order = sizes * 3
        random.shuffle(sizes_in_order)
        for attempt, size in enumerate(sizes_in_order):
            for step in range(size):
                distractors = size - step - 1
                weight = front_weight * (1 + attempt * 0.025)
                response = int(random.random() < weight / (weight + distractors))
                yield dict(learnerId=f"simulated-queue-{learner}", attemptId=f"simulated-queue-{learner}-{attempt}",
                           sequence=step + 1, questionId=question(size, step), kcId=KC, response=response,
                           lessonId=LESSON, encodingVersion=ENCODING, predictionTarget=TARGET,
                           activity="minigame", source="map", isQa=False, serverVerified=False,
                           inputVerified=False, inputProvenance="simulated_queue")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercises", type=Path, required=True)
    parser.add_argument("--observations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--learners", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    exercises = json.loads(args.exercises.read_text(encoding="utf-8"))
    sizes = sorted({len(row["input"]) for row in exercises})
    known = {question(size, step) for size in sizes for step in range(size)}
    candidates = [dict(id=row["id"], lessonId=LESSON, kcId=KC, questionId=question(len(row["input"]), 0))
                  for row in exercises]
    with args.observations.open(encoding="utf-8-sig") as stream:
        observed = [row for row in map(json.loads, stream) if row.get("lessonId") == LESSON
                    and row.get("questionId") in known and row.get("isQa") is False
                    and row.get("serverVerified") is True and row.get("inputVerified") is True
                    and row.get("inputProvenance") == "server_challenge"]
    rows = observed + list(simulations(sizes, args.learners, args.seed))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "catalog.json").write_text(json.dumps(dict(schemaVersion=1, encodingVersion=ENCODING,
        predictionTarget=TARGET, exercises=candidates), indent=2) + "\n", encoding="utf-8")
    (args.output / "observations.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(f"{len(observed)} recorded responses and {len(rows) - len(observed)} simulated responses across deck sizes {sizes}")


if __name__ == "__main__":
    main()
