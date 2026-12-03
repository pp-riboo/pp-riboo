from pathlib import Path
import os

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app.config import Settings
from app.main import create_app

ROOT = Path(__file__).resolve().parents[2]
FRAMES = ROOT / "research/guide_v40/renders"
KEY = "truck31146-step-02"


def render(kind):
    return FRAMES / f"{KEY}-dev-01-{kind}.png"


def test_plate_motion_needs_independent_image_evidence():
    pytest.importorskip("cv2")
    from app.truck_step_geometry import attach_correction
    # Stub only the upstream classification to check the independent geometry gate.
    original = dict(model_key=KEY, model_version="guide-v40", source="model", category="missing",
                    can_advance=False, real_photo_validated=False, part_id=None)
    for kind in ("normal", "missing-0", "missing-1", "wrong_position-1"):
        with Image.open(render(kind)) as image:
            result = attach_correction(original, image)
            if kind == "missing-1":
                assert result["correction"] == dict(model_key=KEY, animation_key="assemble",
                    part_ids=["truck31146-part-002"], expected_part_id="91988", basis="stage_geometry_comparison")
                assert result["bbox_source"] == "expected_plate_footprint"
                assert result["bbox"]["width"] > 0 and result["bbox"]["height"] > 0
                assert attach_correction({**original, "category": "uncertain"}, image)["correction"] is None
            else:
                assert result["correction"] is None
            assert result["part_id"] is None and result["can_advance"] is False
    with Image.new("RGB", (224, 224), "white") as blank:
        assert attach_correction(original, blank)["correction"] is None


@pytest.mark.skipif(os.environ.get("YANEODO_TEST_TRUCK_GPU") != "1", reason="requires local frozen CUDA model")
def test_gpu_hint_recheck_and_other_part_through_http(tmp_path):
    # Exercise upload normalization, the real worker subprocess and temporary-file cleanup.
    settings = Settings("sqlite://", tmp_path, enable_guide_assist=True)
    with TestClient(create_app(settings)) as client:
        def post(kind):
            response = client.post("/v1/guide-assist",
                data=dict(model_key=KEY, input_origin="diagnostic_synthetic"),
                files={"image": ("input.png", render(kind).read_bytes(), "image/png")})
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["input_origin"] == "diagnostic_synthetic"
            assert result["model_key"] == KEY and result["model_version"] == "guide-v40"
            assert result["source"] == "model" and result["can_advance"] is False
            assert not result["real_photo_validated"] and not list(tmp_path.glob("guide39-*"))
            return result

        missing = post("missing-1")
        assert missing["category"] == "missing" and missing["correction"]["expected_part_id"] == "91988"
        repaired = post("normal")
        assert repaired["category"] == "normal" and repaired["correction"] is None
        other = post("missing-0")
        assert other["category"] == "missing" and other["correction"] is None
        assert not list(tmp_path.rglob("*.jpg")) and not list(tmp_path.rglob("*.png"))
