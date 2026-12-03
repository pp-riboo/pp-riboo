"""Versioned wire schemas shared by OpenAPI and the Unity JSON DTOs."""
from typing import Literal
from pydantic import BaseModel, Field, model_validator


class GuideSummary(BaseModel):
    id: str
    title: str
    category: Literal["origami", "lego"]
    product_number: str | None
    content_status: Literal["technical_demo", "planned", "ready"]
    content_version: str
    step_count: int


class GuideList(BaseModel):
    items: list[GuideSummary]


class GuideStep(BaseModel):
    id: str
    index: int
    title: str
    instruction: str
    normal_image_url: str | None
    video_url: str | None
    model_key: str
    animation_key: str


class GuideDetail(GuideSummary):
    steps: list[GuideStep]


class SessionResponse(BaseModel):
    id: str
    guide_id: str
    mode: Literal["step_by_step", "on_demand"]
    analysis_mode: Literal["real", "fixture"]
    progression: Literal['verified','model_trial']
    model_trial_verified_step_ids: list[str]
    model_trial_completed: bool
    current_step_id: str
    content_version: str
    verified_step_ids: list[str]
    fixture_verified_step_ids: list[str]
    completed: bool
    fixture_completed: bool


class StepCandidate(BaseModel):
    step_id: str
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)


class BBox(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def in_frame(self):
        if self.x + self.width > 1.00001 or self.y + self.height > 1.00001:
            raise ValueError("Issue region is outside image")
        return self


class Issue(BaseModel):
    code: str
    message: str
    bbox: BBox
    normal_image_url: str | None
    correction_text: str
    model_key: str
    animation_key: str
    part_ids: list[str]


class InspectionResponse(BaseModel):
    id: str
    session_id: str
    capture_id: str
    parent_inspection_id: str | None
    step_id: str | None
    source: Literal["unavailable", "fixture", "model"]
    status: Literal["unavailable", "needs_correction", "passed", "uncertain", "needs_step_confirmation"]
    can_trial_advance: bool = False
    reason: str
    step_candidates: list[StepCandidate]
    issues: list[Issue]
    model_version: str | None
    data_version: str | None
    can_advance: bool
    coordinate_system: Literal["normalized_top_left_after_exif_orientation"]
