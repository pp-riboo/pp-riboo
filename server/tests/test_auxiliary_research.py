"""Explicit test doubles verify task boundaries; these are not learned results."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.auxiliary_research import AuxiliaryRegistry, VideoResult
from app.config import Settings
from app.main import create_app


def png():
    output = BytesIO()
    Image.new("RGB", (64, 64), "blue").save(output, "PNG")
    return output.getvalue()


@pytest.fixture
def settings(tmp_path):
    return Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}", data_dir=tmp_path,
                    enable_research_models=True)


def install_double(registry, model_id, predictor):
    area, directory = registry.adapters[model_id]
    bundle = registry.project / "research" / area / directory
    bundle.mkdir(parents=True)
    blob = b"TEST DOUBLE; NEVER TRAINED DATA"
    (bundle / "test.bin").write_bytes(blob)
    is_video = model_id.startswith("egooops")
    manifest = {"id": model_id, "title": "TEST ONLY", "domain": "test-only",
                "input_type": "video" if is_video else "image",
                "task_kind": "clip_error_classification" if is_video else "relative_progress",
                "model_version": "test", "data_version": "test", "license": "TEST ONLY",
                "checkpoint": "test.bin", "checkpoint_sha256": sha256(blob).hexdigest(),
                "limitations": ["Test double"], "context_ids": ["toy/0"] if is_video else []}
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    registry._models[model_id] = predictor
    registry._signatures[model_id] = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def request_progress(c, **fields):
    return c.post("/v1/research/progress", data={"model_id": "origamitrace-progress-v1", "declared_domain": "test-only", **fields},
                  files={"image": ("test.png", png(), "image/png")})


def test_progress_cannot_claim_error_or_approval(settings, tmp_path):
    class TestOnlyProgress:
        def predict(self, image):
            return {"relative_progress": .9, "reason": "TEST ONLY", "can_advance": True, "error_assessed": True}
    app = create_app(settings)
    # Router holds this same registry reference, so change its project/test cache only.
    registry = app.state.auxiliary_registry
    registry.project = tmp_path
    install_double(registry, "origamitrace-progress-v1", TestOnlyProgress())
    with TestClient(app) as c:
        r = request_progress(c)
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["relative_progress"] == .9
        assert data["can_advance"] is False and data["error_assessed"] is False
        assert data["exact_step_assessed"] is False and "decision" not in data
        assert request_progress(c, model_id="egooops-video-v1").status_code == 422
        assert request_progress(c, declared_domain="lego").status_code == 422
        assert c.get("/v1/research/auxiliary-models").json()["items"][0]["input_type"] == "image"


def test_auxiliary_endpoints_require_opt_in_and_auth(settings):
    with TestClient(create_app(replace(settings, enable_research_models=False))) as c:
        assert c.get("/v1/research/auxiliary-models").json() == {"enabled": False, "items": []}
        assert request_progress(c).status_code == 503
    with TestClient(create_app(replace(settings, api_key="test-key"))) as c:
        assert request_progress(c).status_code == 401
        assert c.get("/v1/research/auxiliary-models").status_code == 401


def test_video_type_header_context_and_cleanup(settings, tmp_path):
    received_paths = []
    class TestOnlyVideo:
        def predict_video(self, path, context_id):
            received_paths.append(Path(path))
            assert Path(path).is_file()
            raise ValueError("TEST ONLY decoder failure")
    app = create_app(settings)
    registry = app.state.auxiliary_registry
    registry.project = tmp_path
    install_double(registry, "egooops-video-v1", TestOnlyVideo())
    fields = {"model_id": "egooops-video-v1", "declared_domain": "test-only", "context_id": "toy/0"}
    with TestClient(app) as c:
        r = c.post("/v1/research/video-errors", data=fields, files={"video": ("x.png", png(), "image/png")})
        assert r.status_code == 415
        r = c.post("/v1/research/video-errors", data=fields, files={"video": ("x.mp4", b"not a video", "video/mp4")})
        assert r.status_code == 422
        # Only transport is faked here; production decoder still verifies actual MP4s.
        transport = b"\x00\x00\x00\x18ftypisomTEST ONLY"
        r = c.post("/v1/research/video-errors", data={**fields, "context_id": "unsupported"},
                   files={"video": ("../../outside.mp4", transport, "video/mp4")})
        assert r.status_code == 422 and not received_paths
        r = c.post("/v1/research/video-errors", data=fields,
                   files={"video": ("../../outside.mp4", transport, "video/mp4")})
        assert r.status_code == 422
    assert received_paths and all(not p.exists() for p in received_paths)
    assert list((settings.data_dir / "research-tmp").iterdir()) == []


def test_video_frame_metadata_must_match():
    values = dict(model_id="test", domain="test", model_version="test", data_version="test",
                  limitations=[], context_id="toy/0", predicted_label="normal", scores=[],
                  decision="uncertain", reason="TEST ONLY", frames_used=2, frame_timestamps_seconds=[0.0])
    with pytest.raises(ValueError):
        VideoResult(**values)
    with pytest.raises(ValueError):
        VideoResult(**(values | {"frame_timestamps_seconds": [0.1, float("nan")]}))
