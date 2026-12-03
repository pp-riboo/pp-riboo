from datetime import datetime, timezone
from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def utcnow():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Guide(Base):
    __tablename__ = "guides"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    category: Mapped[str] = mapped_column(String(32))
    product_number: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    content_status: Mapped[str] = mapped_column(String(32))
    content_version: Mapped[str] = mapped_column(String(64))


class Step(Base):
    __tablename__ = "guide_steps"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    guide_id: Mapped[str] = mapped_column(ForeignKey("guides.id"), index=True)
    index: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(String(200))
    instruction: Mapped[str] = mapped_column(Text)
    normal_image_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    video_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    model_key: Mapped[str] = mapped_column(String(128))
    animation_key: Mapped[str] = mapped_column(String(128))


class GuideSession(Base):
    __tablename__ = "guide_sessions"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    guide_id: Mapped[str] = mapped_column(ForeignKey("guides.id"), index=True)
    mode: Mapped[str] = mapped_column(String(32))
    analysis_mode: Mapped[str] = mapped_column(String(16))
    progression: Mapped[str] = mapped_column(String(24), default='verified')
    model_trial_verified_step_ids: Mapped[list] = mapped_column(JSON, default=list)
    model_trial_completed: Mapped[bool] = mapped_column(Boolean, default=False)
    current_step_id: Mapped[str] = mapped_column(ForeignKey("guide_steps.id"))
    content_version: Mapped[str] = mapped_column(String(64))
    verified_step_ids: Mapped[list] = mapped_column(JSON, default=list)
    fixture_verified_step_ids: Mapped[list] = mapped_column(JSON, default=list)
    completed: Mapped[bool] = mapped_column(Boolean, default=False)
    fixture_completed: Mapped[bool] = mapped_column(Boolean, default=False)
    # Stored explicitly: MariaDB timestamps can share one-second precision and
    # UUID sorting must never choose which inspection authorizes progression.
    latest_inspection_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Capture(Base):
    __tablename__ = "captures"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("guide_sessions.id"), index=True)
    storage_key: Mapped[str] = mapped_column(String(512))
    storage_backend: Mapped[str] = mapped_column(String(16))
    sha256: Mapped[str] = mapped_column(String(64))
    width: Mapped[int] = mapped_column(Integer)
    height: Mapped[int] = mapped_column(Integer)
    byte_count: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Inspection(Base):
    __tablename__ = "inspections"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("guide_sessions.id"), index=True)
    capture_id: Mapped[str] = mapped_column(ForeignKey("captures.id"))
    parent_inspection_id: Mapped[str | None] = mapped_column(ForeignKey("inspections.id"), nullable=True)
    step_id: Mapped[str | None] = mapped_column(ForeignKey("guide_steps.id"), nullable=True)
    source: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(32))
    reason: Mapped[str] = mapped_column(Text)
    step_candidates: Mapped[list] = mapped_column(JSON, default=list)
    issues: Mapped[list] = mapped_column(JSON, default=list)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    data_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    can_advance: Mapped[bool] = mapped_column(Boolean, default=False)
    consumed: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
