"""Explicit boundary between test fixtures and a future validated model adapter.

No pretrained generic classifier is claimed to understand assembly errors. A
production adapter needs the trained step/error heads, calibration, a content
mapping and a held-out evaluation report before this boundary can be enabled.
"""
from dataclasses import asdict, dataclass, field
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .schemas import Issue, StepCandidate


@dataclass
class Analysis:
    source: str
    status: str
    reason: str
    step_id: str | None
    step_candidates: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    model_version: str | None = None
    data_version: str | None = None
    approval_eligible: bool = False


class InvalidAnalysis(ValueError):
    """An adapter violated the contract; no result may be persisted/approved."""


class AnalysisContract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    source: Literal["unavailable", "fixture", "model"]
    status: Literal["unavailable", "needs_correction", "passed", "uncertain", "needs_step_confirmation"]
    reason: str = Field(min_length=1)
    step_id: str | None
    step_candidates: list[StepCandidate]
    issues: list[Issue]
    model_version: str | None
    data_version: str | None
    approval_eligible: bool = Field(strict=True)


def validate_analysis(analysis, requested_step, steps, analysis_mode):
    """Check adapter output before storage, rather than after the DB commit.

    This validates structure and session binding, not scientific model quality.
    Production eligibility still requires a separately validated adapter.
    """
    if not isinstance(analysis, Analysis):
        raise InvalidAnalysis("Expected an Analysis result")
    try:
        value = AnalysisContract.model_validate(asdict(analysis))
    except (ValidationError, TypeError, ValueError) as exc:
        raise InvalidAnalysis("Invalid analysis schema") from exc
    known = {s.id for s in steps}
    candidates = [c.step_id for c in value.step_candidates]
    if value.step_id is not None and value.step_id not in known:
        raise InvalidAnalysis("Result refers to another guide")
    if len(candidates) != len(set(candidates)) or any(s not in known for s in candidates):
        raise InvalidAnalysis("Invalid step candidates")
    if requested_step is not None and value.step_id not in {None, requested_step}:
        raise InvalidAnalysis("Adapter changed the requested step")
    if (analysis_mode == "fixture") != (value.source == "fixture"):
        raise InvalidAnalysis("Analysis source differs from session mode")
    if value.status == "needs_step_confirmation":
        if value.step_id is not None or not candidates or value.issues:
            raise InvalidAnalysis("Candidate selection must precede error guidance")
    elif candidates:
        raise InvalidAnalysis("Candidates require confirmation status")
    if value.status in {"passed", "needs_correction"} and value.step_id is None:
        raise InvalidAnalysis("Passing and correction results require a step")
    if bool(value.issues) != (value.status == "needs_correction"):
        raise InvalidAnalysis("Correction status and issues disagree")
    if value.source == "unavailable" and value.status != "unavailable":
        raise InvalidAnalysis("Unavailable analyzer cannot judge an image")
    if value.source == "model" and (not value.model_version or not value.data_version):
        raise InvalidAnalysis("Model results require model and data versions")
    if value.approval_eligible and not (value.source == "model" and value.status == "passed"
                                        and value.step_id and value.model_version and value.data_version):
        raise InvalidAnalysis("Approval eligibility conflicts with result")
    return Analysis(**value.model_dump())


class UnavailableAnalyzer:
    def analyze(self, image: bytes, step_id: str | None, steps: list):
        return Analysis(
            source="unavailable", status="unavailable", step_id=step_id,
            reason="학습 데이터와 검증된 작품별 모델이 준비되지 않았습니다. 사진은 저장했지만 판정·승인하지 않습니다.",
        )


class FixtureAnalyzer:
    def analyze(self, image: bytes, step_id: str | None, steps: list, scenario: str):
        reason = "[TEST FIXTURE] 사진 내용을 분석하지 않는 명시적 흐름 테스트 결과입니다. 실제 조립 승인이 아닙니다."
        if step_id is None:
            return Analysis(source="fixture", status="needs_step_confirmation", reason=reason,
                            step_id=None, step_candidates=[{"step_id": s.id, "confidence": 0.5} for s in steps])
        if scenario == "uncertain":
            return Analysis(source="fixture", status="uncertain", reason=reason + " 다른 각도로 재촬영하세요.", step_id=step_id)
        if scenario == "pass":
            return Analysis(source="fixture", status="passed", reason=reason, step_id=step_id)
        step = next(s for s in steps if s.id == step_id)
        return Analysis(source="fixture", status="needs_correction", reason=reason, step_id=step_id,
                        issues=[{
                            "code": "demo_alignment", "message": "[TEST] 정렬 오류 안내 예시",
                            "bbox": {"x": 0.25, "y": 0.25, "width": 0.5, "height": 0.5},
                            "normal_image_url": step.normal_image_url,
                            "correction_text": "[TEST] 중앙선과 모서리를 맞추는 3D 동작을 확인한 뒤 다시 촬영하세요.",
                            "model_key": step.model_key, "animation_key": "fold", "part_ids": ["paper-flap"],
                        }])
