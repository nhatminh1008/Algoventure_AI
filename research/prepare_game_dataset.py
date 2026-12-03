"""Prepare learner-disjoint simpleKT data; vocab is fitted on training only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

from export_game_observations import question_id
from game_training_catalog import (BUBBLE_CONTRACT, DECK_SIZES, MIXED_LESSONS, ORDERS, SOURCE_ENCODING, TARGET,
                                   TRAINING_ENCODING, curriculum_lessons, game_catalog, task_type)

KC = "bubble.next_swap.v1"
SPLITS = ("train", "validation", "test")
IDENTIFIER = re.compile(r"[a-z][a-z0-9._-]*")
BUBBLE_CATALOG = Path(__file__).with_name("bubble-candidates.json")


def learner_split(seed, learner_id):
    """Stable split: adding learners never moves an existing learner."""
    bucket = int.from_bytes(hashlib.sha256(f"{seed}:{learner_id}".encode()).digest()[:8], "big") % 10
    return "train" if bucket < 6 else "validation" if bucket < 8 else "test"


def validate_rows(rows, encoding_version, *, qa_smoke=False, simulated_queue=False, simulated_map_exercise=False):
    seen, previous = set(), {}
    for row in rows:
        provenance = row.get("inputProvenance")
        simulated = provenance in {"simulated_queue", "simulated_map_exercise"}
        permitted_simulation = (simulated_queue and provenance == "simulated_queue" and encoding_version == "game-state-v1"
                                and row.get("lessonId") == "queue-dequeue"
                                and row.get("kcId") == "queue-dequeue.next_action.v1"
                                and row.get("serverVerified") is False and row.get("inputVerified") is False)
        permitted_simulation |= (simulated_map_exercise and provenance == "simulated_map_exercise"
                                 and encoding_version == "game-exercise-v1"
                                 and row.get("kcId") == f'{row.get("lessonId")}.next_action.v1'
                                 and row.get("serverVerified") is False and row.get("inputVerified") is False)
        if (not isinstance(row.get("learnerId"), str) or not row["learnerId"]
                or not isinstance(row.get("attemptId"), str) or not row["attemptId"]
                or type(row.get("sequence")) is not int or row["sequence"] < 1
                or type(row.get("response")) is not int or row["response"] not in (0, 1)
                or not isinstance(row.get("kcId"), str) or not IDENTIFIER.fullmatch(row["kcId"])
                or not re.fullmatch(re.escape(encoding_version) + r":[0-9a-f]{64}", row.get("questionId", ""))
                or row.get("activity") not in ("minigame", "supplementary")
                or row.get("source") not in ("map", "classroom")
                or row.get("isQa") is not qa_smoke
                or (simulated and not permitted_simulation)
                or (encoding_version != "bubble-board-v1" and row.get("serverVerified") is not True and not permitted_simulation)
                or (row["activity"] == "supplementary" and not row.get("exerciseId"))):
            raise ValueError("Invalid observation or QA data included")
        attempt = row["learnerId"], row["attemptId"]
        identity = (*attempt, row["sequence"])
        if identity in seen or row["sequence"] <= previous.get(attempt, 0):
            raise ValueError("Duplicate or out-of-order observation")
        seen.add(identity)
        previous[attempt] = row["sequence"]


def candidate_questions(catalog):
    encoding = catalog.get("encodingVersion")
    if (catalog.get("schemaVersion") != 1 or not isinstance(encoding, str)
            or not IDENTIFIER.fullmatch(encoding)):
        raise ValueError("Incompatible catalog")
    result = []
    for exercise in catalog["exercises"]:
        kc = exercise.get("kcId")
        if not isinstance(kc, str) or not IDENTIFIER.fullmatch(kc):
            raise ValueError("Incompatible exercise KC")
        supplied = exercise.get("questionId")
        if supplied is not None:
            if not re.fullmatch(re.escape(encoding) + r":[0-9a-f]{64}", supplied):
                raise ValueError("Incompatible exercise question ID")
            qid = supplied
        else:
            values = exercise["input"]
            if (encoding != "bubble-board-v1" or kc != KC or not 2 <= len(values) <= 8
                    or any(type(v) is not int or not -99 <= v <= 99 for v in values)):
                raise ValueError("Incompatible exercise")
            # BubbleTrace skips automatic keeps before the first required swap.
            pair = next((i for i in range(len(values) - 1) if values[i] > values[i + 1]), None)
            if pair is None:
                raise ValueError("Exercise has no learner swap opportunity")
            board = dict(items=[dict(value=v) for v in values], pair=pair, end=len(values) - 1, **{"pass": 1})
            qid = question_id(board)
        lesson = exercise.get("lessonId", "bubble" if encoding == "bubble-board-v1" else None)
        if lesson is not None and (not isinstance(lesson, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,49}", lesson)):
            raise ValueError("Invalid candidate lesson ID")
        candidate = dict(id=exercise["id"], questionId=qid, kcId=kc, lessonId=lesson)
        candidate.update({key: exercise[key] for key in ("difficulty", "sortOrder", "cardsInPlay") if key in exercise})
        result.append(candidate)
    if not result or len({r["id"] for r in result}) != len(result):
        raise ValueError("Empty or duplicate catalog")
    return result


def prepare(rows, catalog, seed=42, sequence_length=200, *, qa_smoke=False, simulated_queue=False, simulated_map_exercise=False):
    if not 2 <= sequence_length <= 200:
        raise ValueError("Sequence length must be 2..200")
    candidates = candidate_questions(catalog)
    encoding = catalog["encodingVersion"]
    target = catalog.get("predictionTarget", "first_swap_opportunity" if encoding == "bubble-board-v1" else None)
    if not isinstance(target, str) or not IDENTIFIER.fullmatch(target):
        raise ValueError("Missing prediction target")
    all_rows = rows
    rows = [r for r in rows if r.get("encodingVersion", encoding) == encoding
            and r.get("predictionTarget", target) == target]
    validate_rows(rows, encoding, qa_smoke=qa_smoke, simulated_queue=simulated_queue,
                  simulated_map_exercise=simulated_map_exercise)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["learnerId"]].append(row)
    learners = sorted(grouped)
    assignment = {uid: learner_split(seed, uid) for uid in learners}
    train_rows = [r for r in rows if assignment[r["learnerId"]] == "train"]
    qv = {qid: i for i, qid in enumerate(sorted({r["questionId"] for r in train_rows}))}
    cv = {cid: i for i, cid in enumerate(sorted({r["kcId"] for r in train_rows}))}
    vocab = dict(questionVocab=qv, kcVocab=cv, questionOovId=len(qv), kcOovId=len(cv),
                 numQuestions=len(qv) + 1, numConcepts=len(cv) + 1)
    sequences = {split: [] for split in SPLITS}
    counts = {split: Counter(dict.fromkeys(("learners", "observations", "questionOov", "kcOov", "correct", "scoredTargets"), 0))
              for split in SPLITS}
    for uid in learners:
        history = grouped[uid]
        split = assignment[uid]
        count = counts[split]
        count["learners"] += 1
        count["observations"] += len(history)
        count["questionOov"] += sum(r["questionId"] not in qv for r in history)
        count["kcOov"] += sum(r["kcId"] not in cv for r in history)
        count["correct"] += sum(r["response"] for r in history)
        # Sliding windows score every response after the first exactly once.
        # Short windows are not padded here; batching is the trainer's responsibility.
        for start in range(0, len(history) - 1, sequence_length - 1):
            window = history[start:start + sequence_length]
            sequences[split].append(dict(
                learnerId=uid, start=start,
                questions=[qv.get(r["questionId"], len(qv)) for r in window],
                concepts=[cv.get(r["kcId"], len(cv)) for r in window],
                responses=[r["response"] for r in window]))
            count["scoredTargets"] += len(window) - 1
    coverage = []
    for candidate in candidates:
        matching = [r for r in train_rows if r["questionId"] == candidate["questionId"]]
        coverage.append(dict(**candidate, inTrainVocab=candidate["questionId"] in qv,
                             trainObservations=len(matching),
                             trainLearners=len({r["learnerId"] for r in matching})))
    report = dict(schemaVersion=1, encodingVersion=encoding,
                  predictionTarget=target, sequenceLength=sequence_length,
                  splitSeed=seed, splitMethod="learner-disjoint stable hash bucket; approximately 60/20/20",
                  splits={split: {**dict(counts[split]), "sequences": len(sequences[split])} for split in SPLITS},
                  candidateCoverage=coverage, datasetPrepared=bool(sequences["train"]),
                  qaSmoke=qa_smoke,
                  excludedOtherContracts=len(all_rows) - len(rows),
                  inputProvenanceCounts=dict(Counter(r.get("inputProvenance", "not_recorded") for r in rows)),
                  evaluationDeferred=True, deploymentReady=False,
                  warnings=[])
    lesson_ids = {r.get("lessonId") for r in rows + candidates if r.get("lessonId")}
    report["lessonCoverage"] = []
    for lesson in sorted(lesson_ids):
        observations = [r for r in rows if r.get("lessonId") == lesson]
        eligible = [r for r in coverage if r.get("lessonId") == lesson]
        report["lessonCoverage"].append(dict(lessonId=lesson, observations=len(observations),
            learners=len({r["learnerId"] for r in observations}), candidates=len(eligible),
            candidatesInTrainVocab=sum(r["inTrainVocab"] for r in eligible),
            inputProvenanceCounts=dict(Counter(r.get("inputProvenance", "not_recorded") for r in observations)),
            deploymentReady=False, reasonCode="quality_evaluation_required" if observations else "no_verified_observations"))
    if not all(counts[split]["learners"] for split in SPLITS):
        report["warnings"].append("At least one learner split is empty; evaluation is unavailable.")
    if any(not c["inTrainVocab"] for c in coverage):
        report["warnings"].append("Some practice candidates are missing from training vocabulary.")
    if any(r.get("inputProvenance") == "validated_client_snapshot" for r in rows):
        report["warnings"].append("Some inputs were client supplied and server graded; they were not server-issued challenges.")
    if any(r.get("inputProvenance") in {"simulated_queue", "simulated_map_exercise"} for r in rows):
        report["trainingInputProvenanceCounts"] = dict(Counter(r["inputProvenance"] for r in train_rows))
    if any(r.get("inputProvenance") == "simulated_map_exercise" for r in rows):
        report["warnings"].append("Experimental fixed-board labels include simulated first responses. They do not measure learner performance.")
    if any(r.get("inputProvenance") == "simulated_queue" for r in rows):
        report["warnings"].append("Simulated Queue responses test the pipeline; they do not measure learner performance.")
    report["warnings"].append("Prepared data does not certify participant identity, calibration or model quality.")
    return sequences, vocab, assignment, report


def select_training_rows(rows, lessons, *, qa_smoke=False):
    selected, excluded = defaultdict(list), Counter()
    scope = set(lessons)
    for row in rows:
        lesson = row.get("lessonId")
        if lesson not in scope:
            excluded["lesson_out_of_scope"] += 1
            continue
        if row.get("isQa") is not qa_smoke:
            excluded["qa_out_of_scope"] += 1
            continue
        if (row.get("serverVerified") is not True or row.get("inputVerified") is not True
                or row.get("inputProvenance") != "server_challenge"):
            excluded["input_not_server_verified"] += 1
            continue
        contract = BUBBLE_CONTRACT if lesson == "bubble" else (SOURCE_ENCODING, TARGET)
        kc_id = KC if lesson == "bubble" else f"{lesson}.next_action.v1"
        question = row.get("questionId")
        if ((row.get("encodingVersion"), row.get("predictionTarget")) != contract or row.get("kcId") != kc_id
                or not isinstance(question, str) or not re.fullmatch(re.escape(contract[0]) + r":[0-9a-f]{64}", question)):
            excluded["unsupported_contract"] += 1
            continue
        if lesson == "bubble":
            selected[BUBBLE_CONTRACT].append(row)
            continue
        entry, reason = task_type(row)
        if reason is not None:
            excluded[reason] += 1
            continue
        selected[(TRAINING_ENCODING, TARGET)].append(
            {**row, "encodingVersion": TRAINING_ENCODING, "questionId": entry["questionId"],
             "difficulty": entry["difficulty"]})
    return selected, dict(excluded)


def write_dataset(output, observations, catalog_raw, args, observations_hash, excluded=None):
    catalog = json.loads(catalog_raw)
    sequences, vocab, assignment, report = prepare(
        observations, catalog, args.seed, args.sequence_length, qa_smoke=args.qa_smoke, simulated_queue=args.simulated_queue,
        simulated_map_exercise=args.simulated_map_exercise)
    report["observationsSha256"] = observations_hash
    report["catalogSha256"] = hashlib.sha256(catalog_raw).hexdigest()
    if excluded is not None:
        report["excludedObservations"] = excluded
    if catalog["encodingVersion"] == TRAINING_ENCODING and (args.all_lessons or args.collections):
        mixed = Counter((row["lessonId"], row["difficulty"], row["mixedOrdering"]["sortOrder"])
                        for row in observations if row["lessonId"] in MIXED_LESSONS)
        lessons = sorted({e["lessonId"] for e in catalog["exercises"]} & MIXED_LESSONS)
        report["mixedOrderingCoverage"] = [
            dict(lessonId=lesson, difficulty=difficulty, sortOrder=order, observations=mixed[lesson, difficulty, order])
            for lesson in lessons for difficulty in DECK_SIZES for order in ORDERS
        ]
    output.mkdir(parents=True, exist_ok=True)
    (output / "catalog.json").write_bytes(catalog_raw)
    for split, records in sequences.items():
        (output / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    for name, obj in (("vocab.json", vocab), ("learner-splits.json", assignment), ("dataset.json", report)):
        (output / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", type=Path, required=True)
    catalog_option = parser.add_mutually_exclusive_group()
    catalog_option.add_argument("--catalog", type=Path)
    catalog_option.add_argument("--collections", action="store_true",
                                help="Prepare server-issued Stack and Queue decisions using game task types")
    catalog_option.add_argument("--all-lessons", action="store_true",
                                help="Prepare server-issued observations from the entire backend curriculum")
    parser.add_argument("--curriculum", type=Path, help="Backend curriculum.json used by --all-lessons or --collections")
    parser.add_argument("--qa-smoke", action="store_true", help="Prepare an isolated dataset from QA logs for pipeline checks")
    parser.add_argument("--simulated-queue", action="store_true", help="Allow explicitly labeled experimental Queue simulation")
    parser.add_argument("--simulated-map-exercise", action="store_true",
                        help="Allow labeled experimental map exercise simulation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sequence-length", type=int, default=200)
    args = parser.parse_args()
    curriculum_mode = args.all_lessons or args.collections
    if args.simulated_queue and (curriculum_mode or not args.catalog):
        parser.error("--simulated-queue requires an explicit Queue catalog")
    if args.simulated_map_exercise and (curriculum_mode or not args.catalog):
        parser.error("--simulated-map-exercise requires an explicit map exercise catalog")
    if (args.curriculum or args.qa_smoke) and not curriculum_mode:
        parser.error("--curriculum and --qa-smoke require --all-lessons or --collections")
    raw = args.observations.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    observations_hash = hashlib.sha256(raw).hexdigest()
    if not curriculum_mode:
        report = write_dataset(args.output, rows, (args.catalog or BUBBLE_CATALOG).read_bytes(), args, observations_hash)
        print(json.dumps(report, indent=2))
        return

    backend = Path(os.environ.get("ALGOVENTURE_BACKEND_ROOT", Path(__file__).resolve().parents[2] / "AlgoVenture_Backend"))
    lessons = curriculum_lessons(args.curriculum or backend / "src/main/resources/curriculum.json",
                                 collections_only=args.collections)
    selected, excluded = select_training_rows(rows, lessons, qa_smoke=args.qa_smoke)
    game_contract = TRAINING_ENCODING, TARGET
    game_catalog_bytes = (json.dumps(game_catalog(lessons), indent=2) + "\n").encode()
    if args.collections:
        report = write_dataset(args.output, selected[game_contract], game_catalog_bytes, args, observations_hash, excluded)
    else:
        contracts, coverage = [], []
        for contract, catalog in ((BUBBLE_CONTRACT, BUBBLE_CATALOG.read_bytes()), (game_contract, game_catalog_bytes)):
            folder = "--".join(contract)
            dataset = write_dataset(args.output / folder, selected[contract], catalog, args, observations_hash)
            coverage.extend(dataset["lessonCoverage"])
            contracts.append(dict(path=folder, encodingVersion=contract[0], predictionTarget=contract[1],
                                  observations=len(selected[contract]), datasetPrepared=dataset["datasetPrepared"]))
        report = dict(schemaVersion=1, qaSmoke=args.qa_smoke, lessonCount=len(lessons),
                      observations=sum(item["observations"] for item in contracts),
                      observationsSha256=observations_hash, excludedObservations=excluded,
                      lessonCoverage=sorted(coverage, key=lambda item: item["lessonId"]), contracts=contracts,
                      deploymentReady=False)
        (args.output / "dataset.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
