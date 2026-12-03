from pathlib import Path
from types import SimpleNamespace
import json
import sys

from PIL import Image, ImageDraw
import pytest

pytest.importorskip("cv2")
from app.truck_step_geometry import attach_correction, find_visible_parts


ROOT=Path(__file__).resolve().parents[2]
RENDERS=ROOT/"research/guide_v40/renders"
KEY="truck31146-step-02"


def parent(category):
    return dict(category=category,model_key=KEY,model_version="guide-v40",
                source="model",can_advance=False,real_photo_validated=False)


def test_observed_parts_include_pixel_bounds_and_only_for_visible_features():
    with Image.open(RENDERS/f"{KEY}-train-00-normal.png") as im:
        result=attach_correction(parent("normal"),im)
        assert {(r["instance_id"],r["part_number"]) for r in result["visible_parts"]}=={
            ("truck31146-part-001","4304"),("truck31146-part-002","91988")}
        for part in result["visible_parts"]:
            box=part["bbox"]
            assert part["basis"]=="stage_visible_geometry"
            assert 0<=box["x"]<box["x"]+box["width"]<=1
            assert 0<=box["y"]<box["y"]+box["height"]<=1
        assert result["correction"] is None
        assert attach_correction(parent("uncertain"),im)["visible_parts"]==[]
    with Image.open(RENDERS/f"{KEY}-train-00-missing-1.png") as im:
        assert "91988" not in [r["part_number"] for r in find_visible_parts(im)]


def test_plain_colour_rectangle_and_blank_return_no_part_id():
    image=Image.new("RGB",(224,224),"white")
    assert find_visible_parts(image)==[]
    ImageDraw.Draw(image).rectangle((45,80,155,103),fill=(150,5,5))
    assert find_visible_parts(image)==[]
    assert attach_correction(parent("normal"),image)["visible_parts"]==[]
    with pytest.raises(ValueError):
        find_visible_parts(image,"unregistered")


@pytest.mark.parametrize("key",["truck31146-step-01","truck31146-step-02","truck31146-step-03"])
def test_entrypoint_preserves_requested_stage(monkeypatch,tmp_path,key):
    from app import truck_step_geometry
    def classified(image,requested_key):
        return {**parent("uncertain"),"model_key":requested_key}
    image=RENDERS/f"{key}-train-00-normal.png"
    output=tmp_path/"result.json"
    monkeypatch.setitem(sys.modules,"infer",SimpleNamespace(assist=classified))
    monkeypatch.setattr(sys,"argv",["worker","assist","--key",key,"--image",str(image),"--output",str(output)])
    truck_step_geometry.main()
    assert json.loads(output.read_text("utf-8"))["model_key"]==key
