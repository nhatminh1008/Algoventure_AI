"""Internal simpleKT inference. Never substitute synthetic scores for a missing artifact."""
from __future__ import annotations

from collections import deque
import hashlib
import json
import math
from pathlib import Path

TARGET_CORRECTNESS = 0.70
POLICY = "target-correctness-v1:0.70"
TARGET = "first_swap_opportunity"
INPUTS = ("qseqs", "cseqs", "rseqs", "shft_qseqs", "shft_cseqs", "shft_rseqs")


def unavailable(status: str, reason: str) -> dict:
    return dict(status=status, exerciseId=None, predictedCorrectness=None,
                modelVersion=None, policyVersion=POLICY, reasonCode=reason)


def choose_target_correctness(scores: dict[str, float], target: float = TARGET_CORRECTNESS) -> str:
    if not scores or any(not math.isfinite(p) or not 0 <= p <= 1 for p in scores.values()):
        raise ValueError("Invalid candidate probabilities")
    # Numerical ties within 1e-12 use the stable exercise ID.
    return min(scores, key=lambda key: (round(abs(scores[key] - target), 12), key))


class Tutor:
    @property
    def inference_ready(self):
        return self.session is not None

    def __init__(self, manifest_path: str | None = None, *, allow_experimental: bool = False,
                 allow_test_artifacts: bool = False):
        self.session = None
        self.manifest = None
        self.reason = "model_not_configured"
        self.question_encoder = None
        self.experimental = False
        self.allow_experimental = allow_experimental
        self.allow_test_artifacts = allow_test_artifacts
        self.test_only = False
        if manifest_path:
            try:
                self._load(Path(manifest_path))
            except Exception:
                # Health exposes a reason code, never file paths, weights or exception text.
                self.reason = "artifact_invalid"

    def _load(self, path: Path):
        import onnxruntime as ort

        manifest = json.loads(path.read_text(encoding="utf-8"))
        test_only = manifest.get("artifactPurpose") == "synthetic_transport_test"
        expected_architecture = "synthetic-simplekt-contract" if test_only else "simplekt"
        if (manifest["schemaVersion"] != 1 or manifest["architecture"] != expected_architecture
                or not isinstance(manifest.get("predictionTarget"), str)
                or not manifest["predictionTarget"]
                or not isinstance(manifest.get("encodingVersion"), str)
                or not manifest["encodingVersion"]
                or not manifest["modelVersion"]):
            raise ValueError("Unverified or incompatible artifact")
        mode = manifest.get("deploymentMode", "validated")
        if test_only and (not self.allow_test_artifacts or mode != "experimental"):
            raise ValueError("Synthetic transport artifacts require a separate test-only opt-in")
        experimental = mode == "experimental"
        if experimental:
            if not self.allow_experimental or manifest["validation"]["status"] != "deferred":
                raise ValueError("Experimental mode requires explicit opt-in")
            validation = manifest["technicalValidation"]
            evidence = path.parent / validation["evidence"]
            if (validation["status"] != "passed" or evidence.resolve().parent != path.parent.resolve()
                    or hashlib.sha256(evidence.read_bytes()).hexdigest() != validation["evidenceSha256"]
                    or json.loads(evidence.read_text(encoding="utf-8"))["status"] != "passed"):
                raise ValueError("Missing technical validation")
        elif (mode != "validated" or manifest["validation"]["status"] != "passed"
                or not manifest["validation"]["evidence"]):
            raise ValueError("Unverified artifact")
        sequence_length = manifest["sequenceLength"]
        if type(sequence_length) is not int or not 2 <= sequence_length <= 512:
            raise ValueError("Invalid sequence length")
        for vocab in (manifest["questionVocab"], manifest["kcVocab"]):
            values = list(vocab.values())
            if not values or any(type(v) is not int or v < 0 for v in values) or len(set(values)) != len(values):
                raise ValueError("Invalid vocabulary")
        model_path = path.parent / manifest["modelFile"]
        if model_path.resolve().parent != path.parent.resolve():
            raise ValueError("Artifact must be adjacent to manifest")
        if hashlib.sha256(model_path.read_bytes()).hexdigest() != manifest["modelSha256"]:
            raise ValueError("Artifact checksum mismatch")
        question_encoding = manifest.get("questionEncodingVersion")
        if question_encoding is not None:
            import bubble_task_types
            if (question_encoding != bubble_task_types.QUESTION_ENCODING
                    or hashlib.sha256(Path(bubble_task_types.__file__).read_bytes()).hexdigest()
                    != manifest.get("questionEncoderSha256")):
                raise ValueError("Question encoder does not match the trained artifact")
            self.question_encoder = bubble_task_types.question_id
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        inputs = session.get_inputs()
        if {item.name for item in inputs} != set(INPUTS) or any(item.type != "tensor(int64)" for item in inputs):
            raise ValueError("Incompatible ONNX inputs")
        if manifest["outputName"] not in {item.name for item in session.get_outputs()}:
            raise ValueError("Missing ONNX probability output")
        self.manifest, self.session = manifest, session
        self.experimental = experimental
        self.test_only = test_only
        self.reason = "experimental_ready" if experimental else "ready"

    def recommend(self, history: list[dict], candidates: list[dict],
                  *, prediction_target: str = TARGET, encoding_version: str = "bubble-board-v1",
                  lesson_id: str | None = None, history_scope: str | None = None,
                  allow_unmapped_candidates: bool = False) -> dict:
        if not history:
            return unavailable("insufficient_history", "no_observations")
        if self.session is None:
            return unavailable("model_not_ready", self.reason)
        if (prediction_target != self.manifest.get("predictionTarget", TARGET)
                or encoding_version != self.manifest.get("encodingVersion", "bubble-board-v1")):
            return unavailable("model_not_ready", "incompatible_model_contract")
        supported = self.manifest.get("lessonIds", ["bubble"] if encoding_version == "bubble-board-v1" else [])
        if lesson_id is not None and supported and lesson_id not in supported:
            return unavailable("model_not_ready", "unsupported_lesson")
        expected_scope = self.manifest.get("historyScope")
        if expected_scope is not None and history_scope != expected_scope:
            return unavailable("model_not_ready", "incompatible_history_scope")
        if not candidates:
            return unavailable("model_not_ready", "no_eligible_exercises")
        if allow_unmapped_candidates and (self.question_encoder is None or self.test_only
                or encoding_version != "bubble-board-v1" or prediction_target != TARGET
                or history_scope != "minigame"):
            return unavailable("model_not_ready", "candidate_filter_not_supported")
        manifest = self.manifest
        qv, cv = manifest["questionVocab"], manifest["kcVocab"]
        original_candidates = candidates
        skipped = 0
        if self.question_encoder is not None:
            from bubble_linear_tutor import board_question_id

            def encode(row):
                before = row.get("before")
                if before is None or board_question_id(before) != row["questionId"]:
                    raise ValueError("Missing board or board hash mismatch")
                return {**row, "questionId": self.question_encoder(before)}

            try:
                candidates = [encode(row) for row in candidates]
            except (ValueError, TypeError, KeyError, AttributeError):
                return unavailable("model_not_ready", "unsupported_candidate_board")
        if allow_unmapped_candidates:
            supported_candidates = [(raw, row) for raw, row in zip(original_candidates, candidates, strict=True)
                                    if row["questionId"] in qv and row["kcId"] in cv]
            if not supported_candidates:
                return unavailable("model_not_ready", "no_supported_focus_exercises")
            original_candidates, candidates = zip(*supported_candidates)
        limit = manifest["sequenceLength"] - 1
        if self.question_encoder is not None or self.experimental:
            # Validate the entire history, but retain only the newest usable
            # observations. Truncation is distinct from skipping unknown items.
            recent = deque(maxlen=limit)
            for row in history:
                if self.question_encoder is not None:
                    try:
                        row = encode(row)
                    except (ValueError, TypeError, KeyError, AttributeError):
                        if not self.experimental:
                            return unavailable("model_not_ready", "unsupported_history_board")
                        skipped += 1
                        continue
                if self.experimental and (row["questionId"] not in qv or row["kcId"] not in cv):
                    skipped += 1
                    continue
                recent.append(row)
            history = recent
            if not history:
                return unavailable("insufficient_history", "no_known_history")
        else:
            history = history[-limit:]
        if any(row["questionId"] not in qv or row["kcId"] not in cv
               for group in (history, candidates) for row in group):
            return unavailable("model_not_ready", "unmapped_game_items")
        try:
            import numpy as np

            count = len(candidates)
            hq = np.tile([qv[row["questionId"]] for row in history], (count, 1)).astype(np.int64)
            hc = np.tile([cv[row["kcId"]] for row in history], (count, 1)).astype(np.int64)
            hr = np.tile([row["response"] for row in history], (count, 1)).astype(np.int64)
            tq = np.array([[qv[row["questionId"]]] for row in candidates], dtype=np.int64)
            tc = np.array([[cv[row["kcId"]]] for row in candidates], dtype=np.int64)
            feed = dict(qseqs=hq, cseqs=hc, rseqs=hr,
                        shft_qseqs=np.concatenate((hq[:, 1:], tq), axis=1),
                        shft_cseqs=np.concatenate((hc[:, 1:], tc), axis=1),
                        # Placeholder is never a real learner answer. Artifact validation must check causal invariance.
                        shft_rseqs=np.concatenate((hr[:, 1:], np.zeros((count, 1), dtype=np.int64)), axis=1))
            output = np.asarray(self.session.run([manifest["outputName"]], feed)[0])
            if output.shape != (count, len(history) + 1):
                raise ValueError("Expected simpleKT full sequence probabilities")
            scores = {row["id"]: float(output[i, -1]) for i, row in enumerate(candidates)}
            selected = choose_target_correctness(scores)
            result = dict(status="ready", exerciseId=selected, predictedCorrectness=scores[selected],
                        modelVersion=manifest["modelVersion"], modelArchitecture=manifest["architecture"],
                        policyVersion=POLICY,
                        reasonCode="experimental_target_correctness" if self.experimental else "target_correctness",
                        predictionTarget=prediction_target, encodingVersion=encoding_version,
                        candidatePredictions=[dict(exerciseId=row["id"], questionId=row["questionId"],
                            kcId=row["kcId"], predictedCorrectness=scores[row["id"]])
                            for row in original_candidates])
            if self.experimental:
                result.update(historyUsed=len(history), historySkipped=skipped)
            if self.test_only:
                result.update(testOnly=True, reasonCode="synthetic_transport_test")
            return result
        except Exception:
            return unavailable("temporarily_unavailable", "inference_failed")
