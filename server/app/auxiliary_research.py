"""Progress and video research tasks have separate contracts from photo errors.

Normal folding progress must never be represented as an error prediction. A
video-trained model must receive a real video clip, not a duplicated still.
"""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel, Field, model_validator
from starlette.concurrency import run_in_threadpool

from .research_inference import ResearchRegistry, ResearchUnavailable
from .research_schemas import Score
from .storage import normalize_image


AUXILIARY_ADAPTERS = {
    "origamitrace-progress-v1": ("origamitrace", "results"),
    "egooops-video-v1": ("video_errors", "results"),
    "egooops-video-v2": ("video_errors_v2", "results"),
}
TASKS = {
    "origamitrace-progress-v1": ("image", "relative_progress"),
    "egooops-video-v1": ("video", "clip_error_classification"),
    "egooops-video-v2": ("video", "clip_error_classification"),
}
MAX_VIDEO_BYTES = 64 * 1024 * 1024


class AuxiliaryModel(BaseModel):
    id: str
    title: str
    domain: str
    input_type: Literal["image", "video"]
    task_kind: Literal["relative_progress", "clip_error_classification"]
    context_ids: list[str]
    model_version: str
    data_version: str
    license: str
    limitations: list[str]
    can_advance: Literal[False] = False


class AuxiliaryList(BaseModel):
    enabled: bool
    items: list[AuxiliaryModel]


class AuxiliaryResult(BaseModel):
    source: Literal["model"] = "model"
    model_id: str
    domain: str
    model_version: str
    data_version: str
    limitations: list[str]
    evaluation_scope: Literal["public_dataset_research_only"] = "public_dataset_research_only"
    can_advance: Literal[False] = False


class ProgressResult(AuxiliaryResult):
    task_kind: Literal["relative_progress"] = "relative_progress"
    relative_progress: float = Field(ge=0, le=1, allow_inf_nan=False)
    reason: str
    error_assessed: Literal[False] = False
    exact_step_assessed: Literal[False] = False


class VideoResult(AuxiliaryResult):
    task_kind: Literal["clip_error_classification"] = "clip_error_classification"
    context_id: str
    predicted_label: str
    scores: list[Score]
    decision: Literal["suspected_error", "normal_candidate", "uncertain"]
    reason: str
    frames_used: int = Field(ge=1, le=32)
    frame_timestamps_seconds: list[Annotated[float, Field(ge=0, le=30, allow_inf_nan=False)]] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def matching_frame_metadata(self):
        if len(self.frame_timestamps_seconds) != self.frames_used:
            raise ValueError("Frame count does not match timestamps")
        if self.frame_timestamps_seconds != sorted(self.frame_timestamps_seconds):
            raise ValueError("Frame timestamps are not ordered")
        return self


class AuxiliaryRegistry(ResearchRegistry):
    adapters = AUXILIARY_ADAPTERS

    def list_models(self):
        if not self.enabled:
            return []
        records = []
        for model_id, task in TASKS.items():
            try:
                _, manifest, _ = self._manifest(model_id)
                if (manifest.get("input_type"), manifest.get("task_kind")) != task:
                    continue
                records.append({key: manifest[key] for key in
                    ("id", "title", "domain", "model_version", "data_version", "license", "limitations", "input_type", "task_kind")}
                    | {"context_ids": manifest.get("context_ids", []), "can_advance": False})
            except ResearchUnavailable:
                continue
        return records

    def _request_model(self, model_id, domain, task):
        if not self.enabled:
            raise ResearchUnavailable("연구 모델이 비활성화되어 있습니다.")
        if model_id not in TASKS:
            raise KeyError(model_id)
        if TASKS[model_id][1] != task:
            raise ValueError("선택한 모델은 이 입력·작업용 모델이 아닙니다.")
        bundle, manifest, checkpoint = self._manifest(model_id)
        if domain != manifest["domain"] or manifest.get("task_kind") != task:
            raise ValueError("모델 지원 영역 또는 작업 종류가 맞지 않습니다.")
        return bundle, manifest, checkpoint

    @staticmethod
    def _envelope(model_id, manifest):
        return {"source": "model", "model_id": model_id,
                **{k: manifest[k] for k in ("domain", "model_version", "data_version", "limitations")},
                "can_advance": False, "evaluation_scope": "public_dataset_research_only"}

    def predict_progress(self, model_id, raw, domain):
        bundle, manifest, checkpoint = self._request_model(model_id, domain, "relative_progress")
        with self._lock:
            predictor = self._load_predictor(model_id, bundle, manifest, checkpoint)
            with Image.open(BytesIO(raw)) as image:
                prediction = predictor.predict(image.convert("RGB"))
        return self._envelope(model_id, manifest) | {
            "relative_progress": prediction["relative_progress"], "reason": prediction["reason"],
            "task_kind": "relative_progress", "error_assessed": False, "exact_step_assessed": False}

    def predict_video(self, model_id, path, domain, context_id):
        bundle, manifest, checkpoint = self._request_model(model_id, domain, "clip_error_classification")
        if context_id not in manifest.get("context_ids", []):
            raise ValueError("목록에 있는 작업/절차 context_id가 필요합니다.")
        with self._lock:
            predictor = self._load_predictor(model_id, bundle, manifest, checkpoint)
            prediction = predictor.predict_video(Path(path), context_id=context_id)
        return self._envelope(model_id, manifest) | {
            "context_id": context_id, "task_kind": "clip_error_classification",
            **{key: prediction[key] for key in ("predicted_label", "scores", "decision", "reason", "frames_used", "frame_timestamps_seconds")}}


def router(registry, settings, dependencies):
    routes = APIRouter(prefix="/v1/research", dependencies=dependencies)

    def require_enabled():
        if not settings.enable_research_models:
            raise HTTPException(503, "ENABLE_RESEARCH_MODELS=true is required")

    async def invoke(fn, *args):
        try:
            return await run_in_threadpool(fn, *args)
        except KeyError as exc:
            raise HTTPException(404, "Research model not found") from exc
        except ResearchUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @routes.get("/auxiliary-models", response_model=AuxiliaryList)
    def catalog():
        return {"enabled": settings.enable_research_models, "items": registry.list_models()}

    @routes.post("/progress", response_model=ProgressResult)
    async def progress(model_id: Annotated[str, Form()], declared_domain: Annotated[str, Form()],
                       image: Annotated[UploadFile, File()]):
        require_enabled()
        try:
            raw = await image.read(settings.max_upload_bytes + 1)
        finally:
            await image.close()
        if len(raw) > settings.max_upload_bytes:
            raise HTTPException(413, "Image exceeds upload size limit")
        normalized, _, _ = normalize_image(raw, image.content_type or "", settings.max_image_pixels)
        return ProgressResult.model_validate(await invoke(registry.predict_progress, model_id, normalized, declared_domain))

    @routes.post("/video-errors", response_model=VideoResult)
    async def video_errors(model_id: Annotated[str, Form()], declared_domain: Annotated[str, Form()],
                           context_id: Annotated[str, Form()], video: Annotated[UploadFile, File()]):
        require_enabled()
        if video.content_type != "video/mp4":
            await video.close()
            raise HTTPException(415, "Only real MP4 video clips are supported")
        scratch = settings.data_dir / "research-tmp"
        scratch.mkdir(parents=True, exist_ok=True)
        # A caller-provided filename is never used as a filesystem path.
        with TemporaryDirectory(prefix="video-", dir=scratch) as folder:
            path = Path(folder) / "clip.mp4"
            count = 0
            prefix = b""
            try:
                with path.open("wb") as stream:
                    while chunk := await video.read(1024 * 1024):
                        count += len(chunk)
                        if count > MAX_VIDEO_BYTES:
                            raise HTTPException(413, "Video exceeds 64 MiB upload limit")
                        if not prefix:
                            prefix = chunk[:16]
                        stream.write(chunk)
            finally:
                await video.close()
            if count < 12 or prefix[4:8] != b"ftyp":
                raise HTTPException(422, "Invalid MP4 container header")
            result = await invoke(registry.predict_video, model_id, path, declared_domain, context_id)
            return VideoResult.model_validate(result)

    return routes
