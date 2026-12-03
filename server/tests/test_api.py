from io import BytesIO
from dataclasses import replace
from pathlib import Path
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import Settings
from app.inference import Analysis
from app.main import create_app
from app.models import Capture, Guide, GuideSession, Inspection


@pytest.fixture
def settings(tmp_path):
    return Settings(database_url=f"sqlite:///{tmp_path / 'test.sqlite3'}", data_dir=tmp_path,
                    enable_fixtures=True)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as client:
        yield client


def picture(color="white", image_format="JPEG"):
    output = BytesIO()
    Image.new("RGB", (128, 96), color=color).save(output, format=image_format)
    return output.getvalue()


def session(client, mode="step_by_step", analysis_mode="fixture"):
    response = client.post("/v1/sessions", json={"guide_id": "demo-fold", "mode": mode,
                                               "analysis_mode": analysis_mode})
    assert response.status_code == 201, response.text
    return response.json()


def inspect(client, sid, scenario=None, **fields):
    data = {"session_id": sid, **fields}
    if scenario is not None:
        data["fixture_scenario"] = scenario
    return client.post("/v1/inspections", data=data,
                       files={"image": ("photo.jpg", picture(), "image/jpeg")})


def test_catalog_keeps_four_unselected_production_slots(client):
    items = client.get("/v1/guides").json()["items"]
    planned = [i for i in items if i["content_status"] == "planned"]
    assert len(planned) == 4
    assert sum(i["category"] == "lego" for i in planned) == 2
    assert all(i["step_count"] == 0 and i["product_number"] is None for i in planned)
    assert client.post("/v1/sessions", json={"guide_id": planned[0]["id"]}).status_code == 409
    assert client.get("/v1/guides", params={"product_number": "NOT-REGISTERED"}).json() == {"items": []}


def test_real_mode_is_explicitly_unavailable_and_cannot_approve(client):
    state = session(client, analysis_mode="real")
    response = inspect(client, state["id"])
    assert response.status_code == 201
    result = response.json()
    assert (result["source"], result["status"], result["can_advance"]) == ("unavailable", "unavailable", False)
    assert result["issues"] == []
    assert result["model_version"] is None
    assert client.post(f"/v1/sessions/{state['id']}/advance", json={"inspection_id": result["id"]}).status_code == 409
    assert client.get(f"/v1/sessions/{state['id']}").json()["verified_step_ids"] == []


def test_fixture_needs_explicit_server_opt_in(settings):
    with TestClient(create_app(replace(settings, enable_fixtures=False))) as c:
        assert c.post("/v1/sessions", json={"guide_id": "demo-fold", "analysis_mode": "fixture"}).status_code == 403
        assert c.get("/health").json()["fixtures_enabled"] is False


def test_fixture_correction_recapture_flow_never_creates_real_approval(client):
    state = session(client)
    first = inspect(client, state["id"], "correction").json()
    assert first["status"] == "needs_correction"
    assert first["issues"][0]["model_key"] == "demo-fold"
    assert first["coordinate_system"] == "normalized_top_left_after_exif_orientation"
    second = inspect(client, state["id"], "pass", step_id="fold-01", parent_inspection_id=first["id"]).json()
    assert second["source"] == "fixture"
    assert second["status"] == "passed"
    assert second["can_advance"] is False
    assert second["parent_inspection_id"] == first["id"]
    assert first["capture_id"] != second["capture_id"]
    assert client.post(f"/v1/sessions/{state['id']}/advance", json={"inspection_id": second["id"]}).status_code == 409
    progress = client.post(f"/v1/sessions/{state['id']}/fixture-advance", json={"inspection_id": second["id"]})
    assert progress.status_code == 200
    assert progress.json()["current_step_id"] == "fold-02"
    assert progress.json()["fixture_verified_step_ids"] == ["fold-01"]
    assert progress.json()["verified_step_ids"] == []
    assert client.post(f"/v1/sessions/{state['id']}/fixture-advance", json={"inspection_id": second["id"]}).status_code == 409


def test_on_demand_candidate_choice_requires_recapture(client):
    state = session(client, mode="on_demand")
    result = inspect(client, state["id"], "pass").json()
    assert result["status"] == "needs_step_confirmation"
    assert result["step_id"] is None
    assert client.post(f"/v1/inspections/{result['id']}/confirm-step", json={"step_id": "not-a-step"}).status_code == 422
    confirmed = client.post(f"/v1/inspections/{result['id']}/confirm-step", json={"step_id": "fold-02"})
    assert confirmed.status_code == 200
    assert confirmed.json()["status"] == "uncertain"
    assert confirmed.json()["can_advance"] is False
    assert client.post(f"/v1/sessions/{state['id']}/fixture-advance", json={"inspection_id": result["id"]}).status_code == 409
    recheck = inspect(client, state["id"], "pass", step_id="fold-02", parent_inspection_id=result["id"])
    assert recheck.status_code == 201
    state2 = client.post(f"/v1/sessions/{state['id']}/fixture-advance", json={"inspection_id": recheck.json()["id"]}).json()
    assert state2["fixture_verified_step_ids"] == ["fold-02"]
    assert state2["fixture_completed"] is False  # skipped work was never checked


def test_skipping_does_not_verify_steps(client):
    state = session(client)
    response = client.post(f"/v1/sessions/{state['id']}/skip", json={"step_id": "fold-02"})
    assert response.json()["current_step_id"] == "fold-02"
    assert response.json()["verified_step_ids"] == []
    assert response.json()["fixture_verified_step_ids"] == []
    assert inspect(client, state["id"], "pass", step_id="fold-01").status_code == 409


def test_skip_roundtrip_invalidates_old_inspection(client):
    state = session(client)
    previous = inspect(client, state["id"], "pass").json()
    for step in ("fold-02", "fold-01"):
        client.post(f"/v1/sessions/{state['id']}/skip", json={"step_id": step})
    assert client.post(f"/v1/sessions/{state['id']}/fixture-advance", json={"inspection_id": previous["id"]}).status_code == 409
    assert inspect(client, state["id"], "pass", parent_inspection_id=previous["id"]).status_code == 409


def test_out_of_order_checks_complete_only_when_all_steps_verified(client):
    state = session(client, mode="on_demand")
    for step in ("fold-02", "fold-01"):
        result = inspect(client, state["id"], "pass", step_id=step).json()
        progressed = client.post(f"/v1/sessions/{state['id']}/fixture-advance", json={"inspection_id": result["id"]})
        assert progressed.status_code == 200
        assert progressed.json()["fixture_completed"] is (step == "fold-01")
    assert progressed.json()["completed"] is False


def test_openapi_defines_inspection_response_contract(client):
    document = client.get("/openapi.json").json()
    response = document["paths"]["/v1/inspections"]["post"]["responses"]["201"]
    assert response["content"]["application/json"]["schema"]["$ref"].endswith("/InspectionResponse")
    assert "can_advance" in document["components"]["schemas"]["InspectionResponse"]["properties"]


def test_reinspection_rejects_other_session_and_wrong_step(client):
    a, b = session(client), session(client)
    previous = inspect(client, a["id"], "correction").json()
    assert inspect(client, b["id"], "pass", parent_inspection_id=previous["id"]).status_code == 409
    client.post(f"/v1/sessions/{a['id']}/skip", json={"step_id": "fold-02"})
    assert inspect(client, a["id"], "pass", parent_inspection_id=previous["id"], step_id="fold-02").status_code == 409


def test_stale_inspection_cannot_advance_or_be_rechecked(client):
    state = session(client)
    old = inspect(client, state["id"], "pass").json()
    inspect(client, state["id"], "correction")
    assert client.post(f"/v1/sessions/{state['id']}/fixture-advance", json={"inspection_id": old["id"]}).status_code == 409
    assert inspect(client, state["id"], "pass", parent_inspection_id=old["id"]).status_code == 409


def test_real_session_cannot_request_fixture_scenario(client):
    state = session(client, analysis_mode="real")
    assert inspect(client, state["id"], "pass").status_code == 422


@pytest.mark.parametrize("content,mime,status", [(b"not an image", "image/jpeg", 422), (b"", "image/jpeg", 422),
                                                 (b"<svg/>", "image/svg+xml", 415), (picture(image_format="PNG"), "image/jpeg", 422)])
def test_invalid_upload_is_rejected(client, content, mime, status):
    state = session(client)
    response = client.post("/v1/inspections", data={"session_id": state["id"]},
                           files={"image": ("photo.jpg", content, mime)})
    assert response.status_code == status
    with client.app.state.session_factory() as db:
        assert list(db.scalars(select(Capture))) == []


def test_upload_size_and_dimensions_limits(settings):
    with TestClient(create_app(replace(settings, max_upload_bytes=100))) as c:
        state = session(c)
        assert inspect(c, state["id"]).status_code == 413
    with TestClient(create_app(replace(settings, max_image_pixels=100))) as c:
        state = session(c)
        assert inspect(c, state["id"]).status_code == 422


@pytest.fixture
def retention_client(settings):
    with TestClient(create_app(replace(settings, allow_capture_retention=True))) as test_client:
        yield test_client


@pytest.mark.parametrize("retention_available", [False, True])
def test_default_inspection_keeps_result_without_photo(settings, retention_available):
    with TestClient(create_app(replace(settings, allow_capture_retention=retention_available))) as c:
        state = session(c)
        result = inspect(c, state["id"], "uncertain").json()
        assert c.get(f"/v1/inspections/{result['id']}").json()["status"] == "uncertain"
        with c.app.state.session_factory() as db:
            capture = db.get(Capture, result["capture_id"])
            assert (capture.storage_backend, capture.storage_key, capture.sha256) == ("none", "", "")
        assert not list((settings.data_dir / "uploads").rglob("*.jpg"))
        if not retention_available:
            assert inspect(c, state["id"], retain_photo=True).status_code == 403


def test_capture_persistence_and_metadata_stripping(retention_client):
    client = retention_client
    state = session(client)
    response = inspect(client, state["id"], "uncertain", retain_photo=True).json()
    with client.app.state.session_factory() as db:
        capture = db.get(Capture, response["capture_id"])
        stored = client.app.state.settings.data_dir / "uploads" / capture.storage_key
        assert stored.is_file()
        assert (capture.width, capture.height) == (128, 96)
        with Image.open(stored) as img:
            assert len(img.getexif()) == 0
    assert client.get(f"/v1/inspections/{response['id']}").json()["status"] == "uncertain"


def test_storage_failure_is_reported_without_record(retention_client, monkeypatch):
    client = retention_client
    state = session(client)
    def fail(*args):
        raise OSError("test failure")
    monkeypatch.setattr(client.app.state.storage, "put", fail)
    assert inspect(client, state["id"], retain_photo=True).status_code == 503
    with client.app.state.session_factory() as db:
        assert list(db.scalars(select(Capture))) == []
        assert list(db.scalars(select(Inspection))) == []


def test_api_key_protects_data_endpoints(settings):
    with TestClient(create_app(replace(settings, api_key="test-only-key"))) as c:
        assert c.get("/health").status_code == 200
        assert c.get("/v1/guides").status_code == 401
        assert c.get("/v1/guides", headers={"X-API-Key": "test-only-key"}).status_code == 200


def test_production_configuration_cannot_silently_use_fixture_or_sqlite(settings):
    with pytest.raises(ValueError):
        replace(settings, environment="production").validate()
    with pytest.raises(ValueError):
        replace(settings, environment="production", api_key="k" * 32, enable_fixtures=False).validate()


def test_approval_requires_versions_and_is_bound_to_session(client):
    # Dependency injection is test-only: production factory always uses UnavailableAnalyzer.
    class TestOnlyModel:
        def analyze(self, image, step_id, steps):
            return Analysis(source="model", status="passed", reason="TEST-ONLY injected model boundary",
                            step_id=step_id, model_version="unit-test-model", data_version="unit-test-data",
                            approval_eligible=True)
    client.app.state.real_analyzer = TestOnlyModel()
    a, b = session(client, analysis_mode="real"), session(client, analysis_mode="real")
    result = inspect(client, a["id"]).json()
    assert result["can_advance"] is True
    assert client.post(f"/v1/sessions/{b['id']}/advance", json={"inspection_id": result["id"]}).status_code == 409
    response = client.post(f"/v1/sessions/{a['id']}/advance", json={"inspection_id": result["id"]})
    assert response.status_code == 200
    assert response.json()["verified_step_ids"] == ["fold-01"]


def test_full_fixture_finish_is_still_not_real_completion(client):
    state = session(client)
    for step_id in ("fold-01", "fold-02"):
        result = inspect(client, state["id"], "pass", step_id=step_id).json()
        progress = client.post(f"/v1/sessions/{state['id']}/fixture-advance", json={"inspection_id": result["id"]})
        assert progress.status_code == 200
    assert progress.json()["fixture_completed"] is True
    assert progress.json()["completed"] is False
    assert progress.json()["verified_step_ids"] == []
    assert inspect(client, state["id"], "pass").status_code == 409


def install_result(client, **changes):
    class TestOnlyModel:
        def analyze(self, image, step_id, steps):
            value = Analysis(source="model", status="passed", reason="Injected test output",
                             step_id=step_id, model_version="test", data_version="test",
                             approval_eligible=True)
            return replace(value, **changes)
    client.app.state.real_analyzer = TestOnlyModel()


@pytest.mark.parametrize("changes", [
    {"step_id": "fold-02"},  # a valid step, but not the requested one
    {"step_id": "foreign-step"},
    {"source": "fixture", "approval_eligible": False},
    {"status": "uncertain"},  # claims eligibility without a pass
    {"model_version": None},
    {"data_version": "   "},
    {"step_candidates": [{"step_id": "foreign-step", "confidence": .9}]},
    {"status": "needs_correction", "approval_eligible": False, "issues": []},
    {"status": "needs_correction", "approval_eligible": False, "issues": [{
        "code": "test", "message": "test", "bbox": {"x": .8, "y": .1, "width": .5, "height": .2},
        "normal_image_url": None, "correction_text": "test", "model_key": "demo-fold",
        "animation_key": "fold", "part_ids": [],
    }]},
])
def test_invalid_adapter_output_is_rejected_before_capture_or_approval(client, changes):
    install_result(client, **changes)
    state = session(client, mode="on_demand", analysis_mode="real")
    response = inspect(client, state["id"], step_id="fold-01")
    assert response.status_code == 503, response.text
    with client.app.state.session_factory() as db:
        assert list(db.scalars(select(Capture))) == []
        assert list(db.scalars(select(Inspection))) == []
        assert db.get(GuideSession, state["id"]).current_step_id == "fold-01"
    assert not list((client.app.state.settings.data_dir / "uploads").rglob("*.jpg"))


def test_stale_model_pass_no_longer_advertises_approval(client):
    install_result(client)
    state = session(client, analysis_mode="real")
    old = inspect(client, state["id"]).json()
    assert old["can_advance"]
    fresh = inspect(client, state["id"]).json()
    assert not client.get(f"/v1/inspections/{old['id']}").json()["can_advance"]
    assert client.get(f"/v1/inspections/{fresh['id']}").json()["can_advance"]
    client.post(f"/v1/sessions/{state['id']}/skip", json={"step_id": "fold-02"})
    assert not client.get(f"/v1/inspections/{fresh['id']}").json()["can_advance"]


def test_updated_content_cannot_use_prior_session_or_passing_result(client):
    install_result(client)
    state = session(client, analysis_mode="real")
    result = inspect(client, state["id"]).json()
    with client.app.state.session_factory() as db:
        db.get(Guide, "demo-fold").content_version = "new-instructions"
        db.commit()
    assert not client.get(f"/v1/inspections/{result['id']}").json()["can_advance"]
    assert inspect(client, state["id"]).status_code == 409
    assert client.post(f"/v1/sessions/{state['id']}/skip", json={"step_id": "fold-02"}).status_code == 409
    assert client.post(f"/v1/sessions/{state['id']}/advance", json={"inspection_id": result['id']}).status_code == 409
    assert session(client, analysis_mode="real")["content_version"] == "new-instructions"


def test_analyzer_failure_does_not_store_capture_or_expose_exception(client):
    class BrokenAnalyzer:
        def analyze(self, *args):
            raise RuntimeError("TEST-PRIVATE-DETAIL")
    client.app.state.real_analyzer = BrokenAnalyzer()
    state = session(client, analysis_mode="real")
    response = inspect(client, state["id"])
    assert response.status_code == 503
    assert "TEST-PRIVATE-DETAIL" not in response.text
    with client.app.state.session_factory() as db:
        assert list(db.scalars(select(Capture))) == []


@pytest.mark.parametrize("env", ["Production", "prod", "production ", ""])
def test_environment_typo_cannot_bypass_production_guards(settings, env):
    with pytest.raises(ValueError, match="APP_ENV"):
        replace(settings, environment=env).validate()


def test_sqlite_skip_waits_for_inflight_inspection_and_invalidates_result(client):
    """Previously SQLite ignored FOR UPDATE and let an old check revive state."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    from threading import Event
    started, release = Event(), Event()

    class PausedModel:
        def analyze(self, image, step_id, steps):
            started.set()
            assert release.wait(5)
            return Analysis(source="model", status="passed", reason="TEST delayed model",
                            step_id=step_id, model_version="test", data_version="test",
                            approval_eligible=True)

    client.app.state.real_analyzer = PausedModel()
    state = session(client, mode="on_demand", analysis_mode="real")
    with ThreadPoolExecutor(max_workers=2) as pool:
        checking = pool.submit(inspect, client, state["id"], step_id="fold-01")
        assert started.wait(5)
        skipping = pool.submit(client.post, f"/v1/sessions/{state['id']}/skip", json={"step_id": "fold-02"})
        try:
            with pytest.raises(TimeoutError):
                skipping.result(timeout=.2)
            # Database waiting is confined to workers; the API loop still runs.
            assert client.get("/health").status_code == 200
        finally:
            release.set()
        result = checking.result(timeout=5)
        assert result.status_code == 201
        assert skipping.result(timeout=5).status_code == 200
    assert client.get(f"/v1/sessions/{state['id']}").json()["current_step_id"] == "fold-02"
    assert not client.get(f"/v1/inspections/{result.json()['id']}").json()["can_advance"]
    with client.app.state.session_factory() as db:
        assert db.get(GuideSession, state["id"]).latest_inspection_id is None


def test_sqlite_concurrent_advances_consume_a_result_once(client):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    install_result(client)
    state = session(client, analysis_mode="real")
    result = inspect(client, state["id"]).json()
    start = Barrier(2)

    def advance_once():
        start.wait(timeout=5)
        return client.post(f"/v1/sessions/{state['id']}/advance", json={"inspection_id": result["id"]}).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(advance_once) for _ in range(2)]
        assert sorted(f.result(timeout=5) for f in futures) == [200, 409]
    assert client.get(f"/v1/sessions/{state['id']}").json()["verified_step_ids"] == ["fold-01"]
