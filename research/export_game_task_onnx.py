"""Package the validation-selected Bubble task-type simpleKT without promotion."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import types
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bubble_task_types
from audit_csedm import ARCHIVE_SHA, INPUTS, TOLERANCE, SixTensorModel, max_error, portable_attention_layer, source_model
from export_game_onnx import feed_for
from train_game_task_simplekt import candidate_rows, digest, read, records, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New package directory; does not activate it")
    args = parser.parse_args()
    selection = read(args.training / "selection.json")
    experiment = args.training / f"seed-{selection['selectedSeed']}"
    dataset = args.training / "dataset"
    run, data, vocab = read(experiment / "run.json"), read(dataset / "dataset.json"), read(dataset / "vocab.json")
    config = read(experiment / "model-config.json")
    checkpoint = experiment / "experimental-simplekt.pt"
    if (run["status"] != "completed" or run["architecture"] != "simplekt"
            or run["checkpointSha256"] != selection["checkpointSha256"] or digest(checkpoint) != run["checkpointSha256"]
            or digest(args.archive) != ARCHIVE_SHA
            or digest(bubble_task_types.__file__) != run["questionEncoderSha256"]
            or run["questionEncoderSha256"] != data["questionEncoderSha256"]
            or data["questionEncodingVersion"] != bubble_task_types.QUESTION_ENCODING
            or selection["testUsedForSelection"] is not False):
        raise ValueError("Incompatible or changed checkpoint/protocol/encoder")
    for name, expected in run["datasetFilesSha256"].items():
        if name not in {"train.jsonl", "validation.jsonl", "vocab.json", "dataset.json", "learner-splits.json"}:
            raise ValueError("Unexpected dataset file reference")
        if digest(dataset / name) != expected:
            raise ValueError("Dataset changed after training")
    candidates = [{**row, "questionId": row["modelQuestionId"]} for row in candidate_rows()]
    if any(row["questionId"] not in vocab["questionVocab"] for row in candidates):
        raise ValueError("Candidate type is absent from training vocabulary")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    with zipfile.ZipFile(args.archive) as archive:
        cls = source_model(archive, args.output / "pinned_source")
    native = cls(n_question=vocab["numConcepts"], n_pid=vocab["numQuestions"], **config)
    native.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    native.eval()
    portable = copy.deepcopy(native)
    for layer in portable.model.blocks_2:
        layer.forward = types.MethodType(portable_attention_layer, layer)
    wrapper = SixTensorModel(portable).eval()
    all_rows = [row for split in ("train", "validation", "test") for row in records(dataset / f"{split}.jsonl")]
    example = feed_for(all_rows[0], candidates, vocab, 200)
    model_path = args.output / "simplekt-game-task-v2.onnx"
    torch.onnx.export(wrapper, tuple(torch.from_numpy(example[n]) for n in INPUTS), str(model_path),
        input_names=list(INPUTS), output_names=["probabilities"], opset_version=17, dynamo=False,
        dynamic_axes={**{name: {0: "batch", 1: "history"} for name in INPUTS}, "probabilities": {0: "batch", 1: "steps"}})
    onnx.checker.check_model(str(model_path))
    options = ort.SessionOptions(); options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    errors, cases, tc_checks = [], [], 0
    with torch.inference_mode():
        feeds = [("observed_history", feed_for(row, candidates, vocab, 200)) for row in all_rows]
        for length in (1, 2, 17, 199):
            trace = {key: (all_rows[0][key] * (length // len(all_rows[0][key]) + 1))[:length]
                     for key in ("questions", "concepts", "responses")}
            for count in (1, 3):
                feeds.append(("technical_shape_fixture", feed_for(trace, candidates[:count], vocab, 200)))
        for kind, feed in feeds:
            expected = native({name: torch.from_numpy(value) for name, value in feed.items()}).numpy()
            converted = wrapper(*(torch.from_numpy(feed[name]) for name in INPUTS)).numpy()
            actual = session.run(None, feed)[0]
            errors.extend((max_error(expected, converted), max_error(expected, actual)))
            changed = {name: value.copy() for name, value in feed.items()}
            changed["shft_rseqs"][:, -1] = 1 - changed["shft_rseqs"][:, -1]
            errors.append(max_error(actual, session.run(None, changed)[0]))
            count = actual.shape[0]
            choose = lambda values: min(range(count), key=lambda i: (round(abs(float(values[i, -1]) - .70), 12), candidates[i]["id"]))
            if choose(expected) != choose(actual):
                raise ValueError("TC candidate selection changed during export")
            tc_checks += 1
            cases.append(dict(kind=kind, candidates=count, historyLength=feed["qseqs"].shape[1]))
    evidence = dict(status="passed", scope="Technical numerical parity and input coverage only",
        architecture="simplekt", checkpointSha256=run["checkpointSha256"], modelSha256=digest(model_path),
        sourceArchiveSha256=ARCHIVE_SHA, questionEncoderSha256=digest(bubble_task_types.__file__),
        questionEncodingVersion=bubble_task_types.QUESTION_ENCODING, protocolSha256=digest(args.training / "protocol.json"),
        selectionSha256=digest(args.training / "selection.json"), maxProbabilityError=max(errors), probabilityTolerance=TOLERANCE,
        currentResponseInvariant=True, targetCorrectnessSelectionParity=True, targetCorrectnessChecks=tc_checks,
        candidateCoverage=data["candidateCoverage"], cases=cases)
    write(args.output / "technical-validation.json", evidence)
    evaluation = read(args.training / "evaluation.json")
    if evaluation["selectionSha256"] != evidence["selectionSha256"]:
        raise ValueError("Evaluation does not describe the selected checkpoint")
    write(args.output / "game-evaluation.json", evaluation)
    training = data["splits"]["train"]
    manifest = dict(schemaVersion=1, architecture="simplekt", deploymentMode="experimental",
        deploymentPurpose="experimental_game_training", modelVersion="game-simplekt-task-v2-" + run["checkpointSha256"][:12],
        encodingVersion="bubble-board-v1", questionEncodingVersion=bubble_task_types.QUESTION_ENCODING,
        questionEncoderSha256=digest(bubble_task_types.__file__), predictionTarget="first_swap_opportunity",
        lessonIds=["bubble"], historyScope="minigame", sequenceLength=200,
        modelFile=model_path.name, modelSha256=digest(model_path), outputName="probabilities",
        questionVocab=vocab["questionVocab"], kcVocab=vocab["kcVocab"],
        trainingSummary=dict(learners=training["learners"], observations=training["observations"],
            sequences=training["sequences"], optimizerSteps=run["selectedEpoch"] * training["sequences"],
            trainingStepsCompleted=run["optimizerSteps"], selectedSeed=run["seed"], selectedEpoch=run["selectedEpoch"],
            seedsEvaluated=3, validationLearners=data["splits"]["validation"]["learners"],
            testLearners=data["splits"]["test"]["learners"]),
        candidateCoverage=data["candidateCoverage"], calibration=dict(method="none"),
        supportedDomain=dict(lengths=[5, 7, 8], distinctValues=True, valueMinimum=-99, valueMaximum=99),
        validation=dict(status="deferred", evidence=""),
        technicalValidation=dict(status="passed", evidence="technical-validation.json",
            evidenceSha256=digest(args.output / "technical-validation.json")),
        evaluation=dict(evidence="game-evaluation.json", evidenceSha256=digest(args.output / "game-evaluation.json"),
            design="retrospective_reused_test", qualityValidated=False),
        limitations=evaluation["limitations"] + ["Pre-action task types group multiple boards; probabilities are type-level estimates.",
            "TC selects nearest available probability, not guaranteed 70% performance.",
            "Only minigame history is supported; supplementary-practice outcomes were not in this training dataset."])
    write(args.output / "manifest.json", manifest)
    print(json.dumps(dict(manifest=str((args.output / "manifest.json").resolve()), modelVersion=manifest["modelVersion"],
        maxProbabilityError=max(errors), parityCases=len(cases), qualityValidated=False), indent=2))


if __name__ == "__main__":
    main()
