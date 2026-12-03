from typing import Literal
from pydantic import BaseModel, Field, model_validator


class Score(BaseModel):
    label: str
    score: float = Field(ge=0, le=1, allow_inf_nan=False)


class Region(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def in_frame(self):
        if self.x + self.width > 1.00001 or self.y + self.height > 1.00001:
            raise ValueError("Region is outside image")
        return self


class ResearchModel(BaseModel):
    id: str
    title: str
    domain: str
    model_version: str
    data_version: str
    license: str
    limitations: list[str]
    expected_state_ids: list[str]
    context_label: str = "기대 단계"
    can_advance: Literal[False] = False
    evaluation_scope: Literal["public_dataset_research_only"]


class ResearchModelList(BaseModel):
    enabled: bool
    items: list[ResearchModel]


class ResearchPrediction(BaseModel):
    preview_model_key: Literal["candidate-21340"] | None = None
    correction_ready: Literal[False] = False
    source: Literal["model"]
    model_id: str
    model_version: str
    data_version: str
    domain: str
    expected_state_id: str | None
    predicted_label: str
    scores: list[Score]
    decision: Literal["suspected_error", "normal_candidate", "uncertain"]
    reason: str
    regions: list[Region]
    can_advance: Literal[False] = False
    evaluation_scope: Literal["public_dataset_research_only"]
    limitations: list[str]
    coordinate_system: Literal["normalized_top_left_after_exif_orientation"]
