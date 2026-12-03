"""Boundary tests use explicitly injected test doubles, never model metrics."""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.config import Settings
from app.main import create_app
from app.inference import Analysis
from app.models import Capture, Inspection
from app.research_inference import ResearchRegistry, ResearchUnavailable
from sqlalchemy import select


def image():
    b = BytesIO()
    Image.new("RGB", (64, 64), "red").save(b, "JPEG")
    return b.getvalue()


@pytest.fixture
def config(tmp_path):
    return Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}", data_dir=tmp_path,
                    enable_research_models=True)


def upload(client, **fields):
    return client.post("/v1/research/assembly-errors", data={
        "model_id": "industreal-errors-v1", "declared_domain": "test-only-domain", **fields},
        files={"image": ("photo.jpg", image(), "image/jpeg")})


def make_registry(tmp_path):
    bundle = tmp_path / "research/assembly_errors/results"
    bundle.mkdir(parents=True)
    (bundle / "test-only.bin").write_bytes(b"TEST ONLY; NOT TRAINED WEIGHTS")
    manifest = dict(id="industreal-errors-v1", title="TEST ONLY", domain="test-only-domain",
                    model_version="test", data_version="test", license="TEST ONLY",
                    checkpoint="test-only.bin", checkpoint_sha256=sha256((bundle / "test-only.bin").read_bytes()).hexdigest(),
                    limitations=["Test double; not a model"], expected_state_ids=["1", "2"])
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    registry = ResearchRegistry(True, project=tmp_path)

    class TestOnlyPredictor:
        def predict(self, photo, expected_state_id=None):
            return {"predicted_label": "normal", "scores": [{"label": "normal", "score": 1.0}],
                    "decision": "normal_candidate", "reason": "TEST ONLY", "regions": [],
                    "can_advance": True, "source": "fixture"}  # adapter cannot override envelope

    registry._models[manifest["id"]] = TestOnlyPredictor()
    registry._signatures[manifest["id"]] = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return registry, bundle


def test_research_is_opt_in_and_key_protected(config):
    with TestClient(create_app(replace(config, enable_research_models=False))) as c:
        assert c.get("/v1/research/models").json() == {"enabled": False, "items": []}
        assert upload(c).status_code == 503
    with TestClient(create_app(replace(config, api_key="key"))) as c:
        assert c.get("/v1/research/models").status_code == 401
        assert upload(c).status_code == 401


def test_research_domain_and_stage_are_explicit(config, tmp_path):
    registry, _ = make_registry(tmp_path)
    with TestClient(create_app(config)) as c:
        c.app.state.research_registry = registry
        assert c.get("/v1/research/models").json()["items"][0]["expected_state_ids"] == ["1", "2"]
        assert upload(c).status_code == 422
        assert upload(c, expected_state_id="999").status_code == 422
        assert upload(c, expected_state_id="1", declared_domain="origami").status_code == 422
        assert upload(c, expected_state_id="1", model_id="../../anywhere").status_code == 404


def test_research_never_creates_guide_approval_or_capture(config, tmp_path):
    registry, _ = make_registry(tmp_path)
    with TestClient(create_app(config)) as c:
        c.app.state.research_registry = registry
        response = upload(c, expected_state_id="1")
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["can_advance"] is False
        assert result["source"] == "model"
        assert result["evaluation_scope"] == "public_dataset_research_only"
        assert "id" not in result  # cannot be used as an inspection ID
        with c.app.state.session_factory() as db:
            assert list(db.scalars(select(Capture))) == []
            assert list(db.scalars(select(Inspection))) == []


def test_checkpoint_tampering_and_path_escape_fail_closed(tmp_path):
    registry, bundle = make_registry(tmp_path)
    registry._models.clear()
    (bundle / "test-only.bin").write_bytes(b"tampered")
    with pytest.raises(ResearchUnavailable, match="SHA-256"):
        registry.predict("industreal-errors-v1", image(), "test-only-domain", "1")
    path = bundle / "manifest.json"
    record = json.loads(path.read_text())
    record["checkpoint"] = "../../../../outside.pt"
    path.write_text(json.dumps(record))
    assert registry.list_models() == []


def test_manifest_change_cannot_relabel_a_cached_predictor(tmp_path):
    registry, bundle = make_registry(tmp_path)
    assert registry.predict("industreal-errors-v1", image(), "test-only-domain", "1")["model_version"] == "test"
    path = bundle / "manifest.json"
    record = json.loads(path.read_text())
    record["model_version"] = "changed"
    record["checkpoint_sha256"] = "0" * 64
    path.write_text(json.dumps(record))
    with pytest.raises(ResearchUnavailable, match="SHA-256"):
        registry.predict("industreal-errors-v1", image(), "test-only-domain", "1")


def test_research_models_not_allowed_in_production(config):
    with pytest.raises(ValueError, match="research models"):
        replace(config, environment="production", api_key="x" * 32,
                database_url="mysql+pymysql://unused", storage_backend="s3", s3_bucket="unused").validate()


def test_versioned_but_unqualified_model_cannot_advance(config):
    class TestOnlyUnqualifiedModel:
        def analyze(self, image, step_id, steps):
            return Analysis(source="model", status="passed", reason="TEST ONLY", step_id=step_id,
                            model_version="test", data_version="test")
    with TestClient(create_app(config)) as c:
        c.app.state.real_analyzer = TestOnlyUnqualifiedModel()
        session = c.post("/v1/sessions", json={"guide_id": "demo-fold"}).json()
        result = c.post("/v1/inspections", data={"session_id": session["id"]},
                        files={"image": ("photo.jpg", image(), "image/jpeg")}).json()
        assert result["can_advance"] is False
        assert c.post(f"/v1/sessions/{session['id']}/advance", json={"inspection_id": result["id"]}).status_code == 409
