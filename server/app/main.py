from contextlib import asynccontextmanager
from hashlib import sha256
from secrets import compare_digest
from typing import Annotated, Literal
from uuid import uuid4
import logging

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict
from sqlalchemy import create_engine, event, select, inspect as inspect_db, text as sql_text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.exc import OperationalError
from starlette.concurrency import run_in_threadpool

from .catalog import guide_dict, guide_steps, seed_catalog
from .config import Settings
from .inference import FixtureAnalyzer, InvalidAnalysis, UnavailableAnalyzer, validate_analysis
from .models import Base, Capture, Guide, GuideSession, Inspection, Step
from .storage import LocalStorage, S3Storage, normalize_image
from .schemas import GuideDetail, GuideList, InspectionResponse, SessionResponse
from .research_inference import ResearchRegistry, ResearchUnavailable
from .research_schemas import ResearchModelList, ResearchPrediction
from .auxiliary_research import AuxiliaryRegistry, MAX_VIDEO_BYTES, router as auxiliary_router
from .upload_limits import UploadBodyLimit
from .comet_fixture import CometFixtureAnalyzer, ROOT as COMET_MEDIA
from .comet_ai import CometAIAnalyzer
from .car_ai import CarAIAnalyzer
from fastapi.responses import FileResponse
import re

logger = logging.getLogger(__name__)


class StrictBody(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionCreate(StrictBody):
    guide_id: str
    mode: Literal["step_by_step", "on_demand"] = "step_by_step"
    analysis_mode: Literal["real", "fixture"] = "real"
    progression: Literal['verified','model_trial'] = 'verified'


class StepRequest(StrictBody):
    step_id: str


class AdvanceRequest(StrictBody):
    inspection_id: str


def session_dict(row):
    return {k: getattr(row, k) for k in (
        "id", "guide_id", "mode", "analysis_mode", "current_step_id", "content_version",
        "verified_step_ids", "fixture_verified_step_ids", "completed", "fixture_completed", "progression", "model_trial_verified_step_ids", "model_trial_completed",
    )}


def inspection_dict(row, session, current_content=True):
    result = {k: getattr(row, k) for k in (
        "id", "session_id", "parent_inspection_id", "step_id", "source", "status", "reason",
        "step_candidates", "issues", "model_version", "data_version",
    )}
    result["can_advance"] = bool(row.can_advance and not row.consumed and current_content
                                 and session.latest_inspection_id == row.id
                                 and session.current_step_id == row.step_id
                                 and not session.completed and not session.fixture_completed)
    result["capture_id"] = row.capture_id
    result['can_trial_advance'] = bool(session.progression=='model_trial' and session.analysis_mode=='real' and row.source=='model' and row.status=='passed' and row.model_version and row.data_version and not row.consumed and current_content and session.latest_inspection_id==row.id and session.current_step_id==row.step_id and not session.model_trial_completed)
    result["coordinate_system"] = "normalized_top_left_after_exif_orientation"
    return result


def create_app(settings: Settings | None = None):
    settings = settings or Settings.from_env()
    settings.validate()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
    engine = create_engine(settings.database_url, connect_args=connect_args, pool_pre_ping=True)
    if settings.database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def sqlite_foreign_keys(dbapi_connection, connection_record):
            dbapi_connection.execute("PRAGMA foreign_keys=ON")
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    storage = None
    if settings.allow_capture_retention:
        storage = LocalStorage(settings.data_dir / "uploads") if settings.storage_backend == "local" else S3Storage(settings.s3_bucket, settings.aws_region)

    @asynccontextmanager
    async def lifespan(app):
        Base.metadata.create_all(engine)
        # Additive migration for project-owned local development databases only.
        # Existing sessions retain verified progression; no old approvals change.
        if engine.dialect.name=='sqlite' and settings.environment!='production':
            columns={c['name'] for c in inspect_db(engine).get_columns('guide_sessions')}
            additions={'progression':"VARCHAR(24) NOT NULL DEFAULT 'verified'",'model_trial_verified_step_ids':"JSON NOT NULL DEFAULT '[]'",'model_trial_completed':'BOOLEAN NOT NULL DEFAULT 0'}
            with engine.begin() as connection:
                for name,definition in additions.items():
                    if name not in columns:connection.execute(sql_text(f'ALTER TABLE guide_sessions ADD COLUMN {name} {definition}'))
        with session_factory() as db:
            seed_catalog(db)
        yield
        engine.dispose()

    app = FastAPI(title="야 너도 할수있어!", version="0.2.0", lifespan=lifespan,
                  description="가이드 흐름 및 공개 데이터 연구 모델. 작품별 승인 모델은 미준비이며 fixture와 연구 추론을 구분합니다.")
    app.add_middleware(UploadBodyLimit, image_bytes=settings.max_upload_bytes, video_bytes=MAX_VIDEO_BYTES)
    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.real_analyzer = CometAIAnalyzer() if settings.enable_comet_ai else UnavailableAnalyzer()
    app.state.car_analyzer = CarAIAnalyzer(version=settings.car_ai_version) if settings.enable_car_ai else UnavailableAnalyzer()
    app.state.research_registry = ResearchRegistry(settings.enable_research_models, experimental_omr=settings.enable_experimental_omr)
    app.state.auxiliary_registry = AuxiliaryRegistry(settings.enable_research_models)
    app.state.storage = storage

    def get_db():
        with session_factory() as db:
            yield db

    def authorized(x_api_key: Annotated[str | None, Header()] = None):
        if settings.api_key and not compare_digest(x_api_key or "", settings.api_key):
            raise HTTPException(401, "A valid X-API-Key is required")

    Db = Annotated[Session, Depends(get_db)]
    auth = [Depends(authorized)]
    app.include_router(auxiliary_router(app.state.auxiliary_registry, settings, auth))
    from .guide39 import router as guide_router39
    app.include_router(guide_router39(settings,auth))
    if settings.enable_photo_alignment:
        from .photo_alignment import router as photo_router
        app.include_router(photo_router(settings,auth))

    def require_session(db, sid, lock=False):
        if lock and engine.dialect.name == "sqlite":
            # SQLite ignores SELECT FOR UPDATE. Acquire its write reservation
            # before reading state, so an inspection cannot overwrite a newer
            # skip/advance. All mutation paths run in worker threads; inference
            # stays in the same worker while this transaction is held.
            try:
                db.connection().exec_driver_sql("BEGIN IMMEDIATE")
            except OperationalError as exc:
                db.rollback()
                raise HTTPException(503, "Database is busy; retry the session update") from exc
        stmt = select(GuideSession).where(GuideSession.id == sid)
        if lock:
            stmt = stmt.with_for_update()
        row = db.scalar(stmt)
        if row is None:
            raise HTTPException(404, "Session not found")
        if lock:
            guide = db.get(Guide, row.guide_id)
            if guide is None or guide.content_version != row.content_version or guide.content_status == "planned":
                raise HTTPException(409, "Guide content changed; create a new session")
        return row

    def require_inspection(db, iid):
        row = db.get(Inspection, iid)
        if row is None:
            raise HTTPException(404, "Inspection not found")
        return row

    def require_step(db, guide_id, step_id):
        row = db.get(Step, step_id)
        if row is None or row.guide_id != guide_id:
            raise HTTPException(422, "Step does not belong to selected guide")
        return row

    def latest_inspection(db, sid):
        session = require_session(db, sid)
        return db.get(Inspection, session.latest_inspection_id) if session.latest_inspection_id else None

    @app.get("/health")
    def health():
        return {"status": "ok", "analysis": "experimental_guide_ai" if settings.enable_comet_ai or settings.enable_car_ai else "unavailable", "fixtures_enabled": settings.enable_fixtures,
                "car_ai_version": settings.car_ai_version if settings.enable_car_ai else None,
                "research_models_enabled": settings.enable_research_models,
                "storage": settings.storage_backend, "environment": settings.environment,
                "capture_retention_available": settings.allow_capture_retention,
                "database": "sqlite_development" if settings.database_url.startswith("sqlite") else "mariadb"}

    @app.get("/v1/research/models", dependencies=auth, response_model=ResearchModelList)
    def research_models():
        return {"enabled": settings.enable_research_models, "items": app.state.research_registry.list_models()}

    @app.post("/v1/research/assembly-errors", dependencies=auth, response_model=ResearchPrediction)
    async def research_inspect(
        model_id: Annotated[str, Form()],
        declared_domain: Annotated[str, Form()],
        image: Annotated[UploadFile, File()],
        expected_state_id: Annotated[str | None, Form()] = None,
    ):
        if not settings.enable_research_models:
            raise HTTPException(503, "Research models are disabled; ENABLE_RESEARCH_MODELS=true is required")
        try:
            raw = await image.read(settings.max_upload_bytes + 1)
        finally:
            await image.close()
        if not raw:
            raise HTTPException(422, "An image is required")
        if len(raw) > settings.max_upload_bytes:
            raise HTTPException(413, "Image exceeds upload size limit")
        normalized, _, _ = normalize_image(raw, image.content_type or "", settings.max_image_pixels)
        try:
            result = await run_in_threadpool(app.state.research_registry.predict, model_id,
                                            normalized, declared_domain, expected_state_id or None)
            return ResearchPrediction.model_validate(result)
        except KeyError as exc:
            raise HTTPException(404, "Research model not found") from exc
        except ResearchUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get('/v1/guide-media/comet/{filename}', dependencies=auth)
    def comet_media(filename: str):
        if not re.fullmatch(r'step-0[1-6]-(normal\.png|missing\.png|repair\.mp4)', filename):
            raise HTTPException(404, 'Guide asset not found')
        path = COMET_MEDIA / filename
        if not path.is_file(): raise HTTPException(404, 'Guide asset not ready')
        return FileResponse(path)

    @app.get('/v1/guide-media/car33/{filename}', dependencies=auth)
    def car_media(filename: str):
        if not re.fullmatch(r'step-(0[1-9]|1[0-9]|2[01])-(normal\.png|missing\.png|repair\.mp4)', filename):
            raise HTTPException(404, 'Guide asset not found')
        path = COMET_MEDIA.parent / 'car33' / filename
        if not path.is_file(): raise HTTPException(404, 'Guide asset not ready')
        return FileResponse(path)

    @app.get("/v1/guides", dependencies=auth, response_model=GuideList)
    def guides(db: Db, product_number: str | None = None):
        stmt = select(Guide).order_by(Guide.id)
        if product_number is not None:
            stmt = stmt.where(Guide.product_number == product_number.strip())
        return {"items": [guide_dict(db, g) for g in db.scalars(stmt)]}

    @app.get("/v1/guides/{guide_id}", dependencies=auth, response_model=GuideDetail)
    def guide(guide_id: str, db: Db):
        row = db.get(Guide, guide_id)
        if row is None:
            raise HTTPException(404, "Guide not found")
        return guide_dict(db, row, detailed=True)

    @app.post("/v1/sessions", status_code=201, dependencies=auth, response_model=SessionResponse)
    def new_session(body: SessionCreate, db: Db):
        guide = db.get(Guide, body.guide_id)
        if guide is None:
            raise HTTPException(404, "Guide not found")
        steps = guide_steps(db, guide.id)
        if guide.content_status == "planned" or not steps:
            raise HTTPException(409, "Guide selection and source material are pending")
        if body.analysis_mode == "fixture" and not settings.enable_fixtures:
            raise HTTPException(403, "Fixture engine is disabled; explicitly enable it for development")
        if guide.id == 'lego-31040-car' and body.analysis_mode == 'fixture':
            raise HTTPException(403, 'Car guide uses actual experimental inference only')
        trial_enabled = (guide.id == 'lego-21340-comet' and settings.enable_comet_ai) or (guide.id == 'lego-31040-car' and settings.enable_car_ai)
        if body.progression == 'model_trial' and (body.analysis_mode != 'real' or not trial_enabled or settings.environment == 'production'):
            raise HTTPException(403, 'Model trial progression is available only for an enabled local experimental model')
        row = GuideSession(id=str(uuid4()), guide_id=guide.id, mode=body.mode,
                           analysis_mode=body.analysis_mode, current_step_id=steps[0].id,
                           content_version=guide.content_version, verified_step_ids=[], fixture_verified_step_ids=[],
                           progression=body.progression, model_trial_verified_step_ids=[], model_trial_completed=False)
        db.add(row)
        db.commit()
        return session_dict(row)

    @app.get("/v1/sessions/{session_id}", dependencies=auth, response_model=SessionResponse)
    def get_session(session_id: str, db: Db):
        return session_dict(require_session(db, session_id))

    @app.post("/v1/sessions/{session_id}/skip", dependencies=auth, response_model=SessionResponse)
    def skip(session_id: str, body: StepRequest, db: Db):
        row = require_session(db, session_id, lock=True)
        require_step(db, row.guide_id, body.step_id)
        row.current_step_id = body.step_id
        row.completed = False
        row.fixture_completed = False
        row.model_trial_completed = False
        row.latest_inspection_id = None
        db.commit()
        return session_dict(row)

    def perform_inspection(db, session_id, step_id, parent_inspection_id, fixture_scenario, normalized, width, height, input_origin='camera', retain_photo=False):
        if retain_photo and storage is None:
            raise HTTPException(403, "Photo retention is disabled")
        session = require_session(db, session_id, lock=True)
        if session.completed or session.fixture_completed or session.model_trial_completed:
            raise HTTPException(409, "Session is complete; select a step before another inspection")
        steps = guide_steps(db, session.guide_id)
        step_id = step_id or None
        parent_inspection_id = parent_inspection_id or None
        if session.mode == "step_by_step" and step_id is None:
            step_id = session.current_step_id
        if step_id is not None:
            require_step(db, session.guide_id, step_id)
            if session.mode == "step_by_step" and step_id != session.current_step_id:
                raise HTTPException(409, "Select or skip to the requested step before inspection")
        if session.analysis_mode == "real" and fixture_scenario is not None:
            raise HTTPException(422, "Fixture scenarios cannot be used in a real-analysis session")
        if session.analysis_mode == "fixture" and not settings.enable_fixtures:
            raise HTTPException(403, "Fixture engine is disabled")
        if parent_inspection_id:
            parent = require_inspection(db, parent_inspection_id)
            if parent.session_id != session.id:
                raise HTTPException(409, "Reinspection parent belongs to another session")
            latest = latest_inspection(db, session.id)
            if latest is None or latest.id != parent.id or parent.consumed:
                raise HTTPException(409, "Reinspect the latest unconsumed inspection")
            if parent.step_id is None:
                raise HTTPException(409, "Confirm the parent inspection's candidate step first")
            if step_id != parent.step_id:
                raise HTTPException(409, "Reinspection must target the same confirmed step")
        if session.analysis_mode == "fixture":
            if session.guide_id == 'lego-21340-comet':
                analysis = CometFixtureAnalyzer().analyze(normalized, step_id, steps)
            else:
                analysis = FixtureAnalyzer().analyze(normalized, step_id, steps, fixture_scenario or "correction")
        else:
            try:
                analyzer = app.state.car_analyzer if session.guide_id == 'lego-31040-car' else app.state.real_analyzer
                analysis = analyzer.analyze(normalized, step_id, steps)
            except (OSError, RuntimeError, ValueError) as exc:
                # Adapter exceptions can contain local paths or image details.
                # Keep those out of the client response and persistent logs.
                logger.error("Guide analyzer failed (%s)", type(exc).__name__)
                raise HTTPException(503, "Analyzer is temporarily unavailable; no approval or capture was saved") from exc
        try:
            analysis = validate_analysis(analysis, step_id, steps, session.analysis_mode)
            if input_origin == 'diagnostic_synthetic' and session.analysis_mode == 'real':
                analysis.reason = '[합성 입력 AI 시험] ' + analysis.reason
                analysis.approval_eligible = False
            if parent_inspection_id and analysis.step_id != step_id:
                raise InvalidAnalysis("Reinspection must preserve the confirmed step")
        except InvalidAnalysis as exc:
            raise HTTPException(503, "Analyzer returned an invalid result; no approval or capture was saved") from exc
        capture_id = str(uuid4())
        # Keep existing capture IDs and foreign keys for reinspection. Without
        # explicit retention the row contains no object locator or photo fingerprint.
        key = f"captures/{session.id}/{capture_id}.jpg" if retain_photo else ""
        capture = Capture(id=capture_id, session_id=session.id, storage_key=key,
                          storage_backend=settings.storage_backend if retain_photo else "none",
                          sha256=sha256(normalized).hexdigest() if retain_photo else "",
                          width=width, height=height, byte_count=len(normalized))
        can_advance = bool(analysis.approval_eligible and analysis.source == "model" and analysis.status == "passed" and
                           analysis.model_version and analysis.data_version and analysis.step_id)
        result = Inspection(id=str(uuid4()), session_id=session.id, capture_id=capture_id,
                            parent_inspection_id=parent_inspection_id, step_id=analysis.step_id,
                            source=analysis.source, status=analysis.status, reason=analysis.reason,
                            step_candidates=analysis.step_candidates, issues=analysis.issues,
                            model_version=analysis.model_version, data_version=analysis.data_version,
                            can_advance=can_advance)
        try:
            if retain_photo:
                storage.put(key, normalized)
            db.add(capture)
            db.flush()
            db.add(result)
            session.latest_inspection_id = result.id
            if session.mode == "on_demand" and analysis.step_id is not None:
                session.current_step_id = analysis.step_id
            db.commit()
        except Exception:
            db.rollback()
            if retain_photo:
                try:
                    storage.delete(key)
                except Exception:
                    logger.exception("Unable to clean up failed capture write")
            logger.exception("Unable to persist inspection")
            raise HTTPException(503, "Capture storage or database is temporarily unavailable")
        return inspection_dict(result, session)

    @app.post("/v1/inspections", status_code=201, dependencies=auth, response_model=InspectionResponse)
    async def inspect(
        db: Db,
        session_id: Annotated[str, Form()],
        image: Annotated[UploadFile, File()],
        step_id: Annotated[str | None, Form()] = None,
        parent_inspection_id: Annotated[str | None, Form()] = None,
        fixture_scenario: Annotated[Literal["correction", "pass", "uncertain"] | None, Form()] = None,
        input_origin: Annotated[Literal['camera','gallery','diagnostic_synthetic'], Form()] = 'camera',
        retain_photo: Annotated[bool, Form(description="Store this normalized photo only with explicit consent and server retention enabled.")] = False,
    ):
        try:
            raw = await image.read(settings.max_upload_bytes + 1)
        finally:
            await image.close()
        if not raw:
            raise HTTPException(422, "An image is required")
        if len(raw) > settings.max_upload_bytes:
            raise HTTPException(413, "Image exceeds upload size limit")
        normalized, width, height = await run_in_threadpool(normalize_image, raw, image.content_type or "", settings.max_image_pixels)
        return await run_in_threadpool(perform_inspection, db, session_id, step_id, parent_inspection_id,
                                       fixture_scenario, normalized, width, height, input_origin, retain_photo)

    @app.get("/v1/inspections/{inspection_id}", dependencies=auth, response_model=InspectionResponse)
    def get_inspection(inspection_id: str, db: Db):
        row = require_inspection(db, inspection_id)
        session = require_session(db, row.session_id)
        guide = db.get(Guide, session.guide_id)
        current_content = guide is not None and guide.content_version == session.content_version and guide.content_status != "planned"
        return inspection_dict(row, session, current_content)

    @app.post("/v1/inspections/{inspection_id}/confirm-step", dependencies=auth, response_model=InspectionResponse)
    def confirm_step(inspection_id: str, body: StepRequest, db: Db):
        inspection = require_inspection(db, inspection_id)
        session = require_session(db, inspection.session_id, lock=True)
        db.refresh(inspection)  # it may have changed while waiting for the lock
        latest = latest_inspection(db, session.id)
        if inspection.status != "needs_step_confirmation" or latest is None or latest.id != inspection.id:
            raise HTTPException(409, "Only the latest pending candidate selection can be confirmed")
        if body.step_id not in {c["step_id"] for c in inspection.step_candidates}:
            raise HTTPException(422, "Choose one of the returned step candidates")
        require_step(db, session.guide_id, body.step_id)
        inspection.step_id = body.step_id
        inspection.status = "uncertain"
        inspection.can_advance = False
        inspection.reason += " 단계 선택을 저장했습니다. 선택한 단계에서 새 사진으로 다시 검사해야 합니다."
        session.current_step_id = body.step_id
        db.commit()
        return inspection_dict(inspection, session)

    def advance_session(session_id, body, db, fixture, trial=False):
        session = require_session(db, session_id, lock=True)
        if trial and (session.progression != 'model_trial' or not ((session.guide_id=='lego-21340-comet' and settings.enable_comet_ai) or (session.guide_id=='lego-31040-car' and settings.enable_car_ai)) or settings.environment == 'production'):
            raise HTTPException(403, 'This session does not allow experimental model progression')
        inspection = require_inspection(db, body.inspection_id)
        if inspection.session_id != session.id:
            raise HTTPException(409, "Inspection belongs to another session")
        latest = latest_inspection(db, session.id)
        if latest is None or latest.id != inspection.id or inspection.consumed:
            raise HTTPException(409, "Only the latest unconsumed inspection can advance")
        if inspection.step_id != session.current_step_id or inspection.status != "passed":
            raise HTTPException(409, "Current step needs a passing inspection")
        if trial:
            if not inspection_dict(inspection, session)['can_trial_advance']:
                raise HTTPException(409, 'Model trial progression requires the latest normal model prediction')
            verified = list(session.model_trial_verified_step_ids)
        elif fixture:
            if not settings.enable_fixtures or session.analysis_mode != "fixture" or inspection.source != "fixture":
                raise HTTPException(403, "Only explicit fixture sessions support fixture advancement")
            verified = list(session.fixture_verified_step_ids)
        else:
            if session.analysis_mode != "real" or inspection.source != "model" or not inspection.can_advance:
                raise HTTPException(409, "Real advancement requires a validated model result; fixtures never approve")
            if not inspection.model_version or not inspection.data_version:
                raise HTTPException(409, "Model and dataset versions are required for approval")
            verified = list(session.verified_step_ids)
        if inspection.step_id not in verified:
            verified.append(inspection.step_id)
        if trial:
            session.model_trial_verified_step_ids = verified
        elif fixture:
            session.fixture_verified_step_ids = verified
        else:
            session.verified_step_ids = verified
        steps = guide_steps(db, session.guide_id)
        current_index = next(i for i, s in enumerate(steps) if s.id == session.current_step_id)
        all_verified = all(s.id in verified for s in steps)
        if trial:
            session.model_trial_completed = all_verified
        elif fixture:
            session.fixture_completed = all_verified
        else:
            session.completed = all_verified
        if current_index + 1 < len(steps):
            session.current_step_id = steps[current_index + 1].id
        inspection.consumed = True
        db.commit()
        return session_dict(session)

    @app.post("/v1/sessions/{session_id}/advance", dependencies=auth, response_model=SessionResponse)
    def advance(session_id: str, body: AdvanceRequest, db: Db):
        return advance_session(session_id, body, db, fixture=False)

    @app.post("/v1/sessions/{session_id}/fixture-advance", dependencies=auth, response_model=SessionResponse)
    def fixture_advance(session_id: str, body: AdvanceRequest, db: Db):
        return advance_session(session_id, body, db, fixture=True)

    @app.post("/v1/sessions/{session_id}/trial-advance", dependencies=auth, response_model=SessionResponse)
    def trial_advance(session_id: str, body: AdvanceRequest, db: Db):
        return advance_session(session_id, body, db, fixture=False, trial=True)

    return app


app = create_app()
