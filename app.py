from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from model_registry import ModelRegistry
from bubble_completion import CompletionPredictor, CompletionRequest
from game_completion import CompletionRecommendationRequest, GameCompletionPredictor
from research.completion_features import LESSONS
from tutor import POLICY, TARGET_CORRECTNESS


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BoardItem(StrictModel):
    value: Annotated[StrictInt, Field(ge=-99, le=99)]


class BubbleBoard(StrictModel):
    items: Annotated[list[BoardItem], Field(min_length=2, max_length=8)]
    pair: Annotated[StrictInt, Field(ge=0)]
    end: Annotated[StrictInt, Field(ge=1)]
    pass_number: Annotated[StrictInt, Field(alias="pass", ge=1)]

    @model_validator(mode="after")
    def valid_position(self):
        if not self.pair < self.end < len(self.items):
            raise ValueError("Invalid Bubble position")
        return self


class Observation(StrictModel):
    questionId: Annotated[str, Field(min_length=1, max_length=160)]
    kcId: Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[a-z][a-z0-9._-]*$")]
    response: Annotated[StrictInt, Field(ge=0, le=1)]
    before: BubbleBoard | None = None


class Candidate(StrictModel):
    id: Annotated[str, Field(min_length=1, max_length=80)]
    questionId: Annotated[str, Field(min_length=1, max_length=160)]
    kcId: Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[a-z][a-z0-9._-]*$")]
    before: BubbleBoard | None = None


class Recommend(StrictModel):
    schemaVersion: Literal[1]
    lessonId: Annotated[str | None, Field(min_length=1, max_length=50, pattern=r"^[a-z][a-z0-9-]*$")] = None
    predictionTarget: Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[a-z][a-z0-9._-]*$")] = "first_swap_opportunity"
    encodingVersion: Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[a-z][a-z0-9._-]*$")] = "bubble-board-v1"
    history: Annotated[list[Observation], Field(max_length=2000)]
    candidates: Annotated[list[Candidate], Field(max_length=100)]
    historyScope: Literal["minigame", "all_verified_bubble"] | None = None
    allowUnmappedCandidates: StrictBool = False

    @model_validator(mode="after")
    def distinct_candidates(self):
        if len({row.id for row in self.candidates}) != len(self.candidates):
            raise ValueError("Duplicate candidate IDs")
        return self


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.tutor = ModelRegistry.from_environment()
    app.state.bubble_completion = CompletionPredictor.from_environment()
    app.state.game_completion = GameCompletionPredictor.from_environment()
    yield


app = FastAPI(title="AlgoVenture Adaptive Learning", lifespan=lifespan)


@app.get("/health")
def health():
    tutor = app.state.tutor
    return {"status": "ok", "modelStatus": tutor.reason,
            "experimental": tutor.experimental,
            "policyVersion": POLICY, "targetCorrectness": TARGET_CORRECTNESS,
            "models": tutor.coverage() if isinstance(tutor, ModelRegistry) else [],
            "bubbleCompletionModelStatus": app.state.bubble_completion.status,
            "completionModelStatus": app.state.game_completion.status,
            "completionModelVersion": app.state.game_completion.version,
            "completionModelSha256": app.state.game_completion.digest,
            "completionLessonIds": LESSONS if app.state.game_completion.model is not None else []}


@app.post("/v1/recommendations")
def recommend(body: Recommend):
    return app.state.tutor.recommend([row.model_dump(by_alias=True, exclude_none=True) for row in body.history],
                                     [row.model_dump(by_alias=True, exclude_none=True) for row in body.candidates],
                                     prediction_target=body.predictionTarget,
                                     encoding_version=body.encodingVersion,
                                     lesson_id=body.lessonId, history_scope=body.historyScope,
                                     allow_unmapped_candidates=body.allowUnmappedCandidates)


@app.post("/v1/bubble/pass-probabilities")
def bubble_pass_probabilities(body: CompletionRequest):
    return app.state.bubble_completion.predict(body)


@app.post("/v1/completion/recommendation")
def completion_recommendation(body: CompletionRecommendationRequest):
    return app.state.game_completion.recommend(body)
