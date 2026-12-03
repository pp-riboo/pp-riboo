"""31146 HTTP acceptance checks using identified CAD renders and the local workers.

These are development-fixture workflow regressions, not a camera accuracy test.
"""
from io import BytesIO
import os
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from app import guide39
from app.config import Settings
from app.main import create_app


pytestmark = pytest.mark.skipif(os.getenv("YANEODO_TEST_TRUCK_GPU") != "1",
                                reason="requires offline 31146 assets and local CUDA worker")
RENDERS = Path(__file__).resolve().parents[2] / "research/guide_v40/renders"
ASSIST = "/v1/guide-assist"
FIND = "/v1/guide-parts/photo"
STEP_2 = "truck31146-step-02"
SYNTHETIC = "diagnostic_synthetic"


def render(step, kind):
    return (RENDERS / f"truck31146-step-{step:02}-dev-01-{kind}.png").read_bytes()


def png_with_test_metadata(pixels):
    # Input is rotated opposite to the EXIF orientation for a normalization check.
    payload = BytesIO()
    with Image.open(BytesIO(pixels)) as image:
        exif = Image.Exif()
        exif[274] = 6
        exif[270] = "synthetic-fixture-metadata"
        image.transpose(Image.Transpose.ROTATE_90).save(payload, "PNG", exif=exif)
    return payload.getvalue()


@pytest.fixture
def photo_post(tmp_path, monkeypatch):
    # Observe only the worker's input boundary, then execute the real subprocess.
    run = guide39.subprocess.run
    received = []

    def observe_worker(args, **kwargs):
        path = Path(args[args.index("--image") + 1])
        assert path.is_relative_to(tmp_path)
        with Image.open(path) as image:
            assert image.format == "JPEG" and not image.getexif()
        received.append(path)
        return run(args, **kwargs)

    monkeypatch.setattr(guide39.subprocess, "run", observe_worker)
    settings = Settings("sqlite://", tmp_path, enable_guide_assist=True)
    with TestClient(create_app(settings)) as client:
        def post(endpoint, pixels, **fields):
            count = len(received)
            response = client.post(endpoint, data={"input_origin": SYNTHETIC, **fields},
                                   files={"image": ("input.png", pixels, "image/png")})
            assert response.status_code == 200, response.text
            result = response.json()
            assert result["input_origin"] == SYNTHETIC
            assert result["can_advance"] is False and result["real_photo_validated"] is False
            assert len(received) == count + 1
            assert not received[-1].parent.exists()
            assert not any(p.is_file() for p in tmp_path.rglob("*"))
            return result

        yield post


def assert_location(match, evidence, design, step, page):
    assert (match["evidence"], match["design_id"]) == (evidence, design)
    assert len(match["manual_refs"]) == 1
    ref = match["manual_refs"][0]
    assert (ref["design_id"], ref["component"], ref["manual_step"], ref["pdf_page"]) == (
        design, "truck", step, page)
    assert ref["booklet_id"] == "6497655"
    assert ref["manual_url"] == f"https://www.lego.com/cdn/product-assets/product.bi.core.pdf/6497655.pdf#page={page}"
    assert ref["quantity"] == 1 and ref["color_name"]
    box = match["bbox"]
    assert 0 <= box["x"] < box["x"] + box["width"] <= 1.000001
    assert 0 <= box["y"] < box["y"] + box["height"] <= 1.000001


def test_missing_plate_and_repaired_assembly_lead_to_their_manual_steps(photo_post):
    missing = photo_post(ASSIST, render(2, "missing-1"), model_key=STEP_2)
    assert missing["model_key"] == STEP_2 and missing["category"] == "missing"
    assert missing["training_domain"] == "synthetic_render_only"
    assert missing["correction"]["part_ids"] == ["truck31146-part-002"]
    assert len(missing["part_matches"]) == 1
    assert_location(missing["part_matches"][0], "missing", "91988", 2, 5)

    repaired = photo_post(ASSIST, png_with_test_metadata(render(2, "normal")), model_key=STEP_2)
    assert repaired["category"] == "normal" and repaired["correction"] is None
    seen = {match["design_id"]: match for match in repaired["part_matches"]}
    assert set(seen) == {"4304", "91988"}
    assert_location(seen["4304"], "visible", "4304", 1, 4)
    assert_location(seen["91988"], "visible", "91988", 2, 5)


def test_unscoped_photo_returns_candidates_and_insufficient_photo_yields_no_part(photo_post):
    found = photo_post(FIND, render(2, "normal"), product_number="31146")
    assert found["status"] == "candidates" and found["product_number"] == "31146"
    assert {m["design_id"] for m in found["part_matches"]} == {"4304", "91988"}
    for match in found["part_matches"]:
        assert match["evidence"] == "visible" and not match["instance_id"]
        assert not match["color_name"]  # Instruction colour is attached to each reference.
    blank = BytesIO()
    Image.new("RGB", (224, 224), "white").save(blank, "PNG")
    uncertain = photo_post(FIND, blank.getvalue(), product_number="31146")
    assert uncertain["status"] == "uncertain" and uncertain["part_matches"] == []
    other = photo_post(ASSIST, render(2, "missing-0"), model_key=STEP_2)
    assert other["category"] == "missing" and other["part_matches"] == []
    assert other["correction"] is None


def test_first_step_never_returns_second_step_or_second_step_parts(photo_post):
    first = "truck31146-step-01"
    result = photo_post(ASSIST, render(1, "normal"), model_key=first)
    assert result["model_key"] == first
    assert result["category"] == "normal" and len(result["part_matches"]) == 1
    assert_location(result["part_matches"][0], "visible", "4304", 1, 4)
