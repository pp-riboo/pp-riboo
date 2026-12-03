import pytest
from app.truck_photo_parts import manual_matches


BOX = dict(x=.1, y=.2, width=.4, height=.2)
KEY = "truck31146-step-03"
PART = dict(part_number="2445", instance_id="truck31146-part-003",
            bbox=BOX, basis="stage_visible_geometry")
FRAME = dict(source="model", can_advance=False, model_key=KEY, category="normal")


def test_search_offers_repeated_design_without_inferring_installation_step():
    [match] = manual_matches(dict(FRAME, visible_parts=[PART, PART]))
    assert match["evidence"] == "visible" and match["instance_id"] == match["color_name"] == ""
    assert [(r["manual_step"], r["pdf_page"]) for r in match["manual_refs"]] == [(3,5),(46,31)]
    [selected] = manual_matches(dict(FRAME, visible_parts=[PART]), KEY)
    assert [r["manual_step"] for r in selected["manual_refs"]] == [3]


@pytest.mark.parametrize("part", [
    {**PART, "bbox": None}, {**PART,"bbox":{**BOX,"x":.9}}, {**PART,"bbox":{**BOX,"x":float("nan")}},
    {**PART,"part_number":"999999"}, {**PART,"basis":"manual_expected"}, {**PART,"part_number":"4304"},
])
def test_projection_or_invalid_id_is_not_visible_evidence(part):
    assert manual_matches(dict(FRAME, visible_parts=[part]), KEY) == []


def test_presence_needs_observation_in_current_stage():
    assert not manual_matches(FRAME, KEY)
    assert not manual_matches(dict(FRAME, visible_parts=[PART], category="uncertain"), KEY)
    assert not manual_matches(dict(FRAME, visible_parts=[PART], source="fixture"), KEY)
    earlier = "truck31146-step-01"
    assert not manual_matches(dict(FRAME, visible_parts=[PART], model_key=earlier), earlier)
    assert not manual_matches(dict(FRAME, visible_parts=[PART]), earlier)


def test_missing_names_only_supported_and_localized_instance():
    stage = "truck31146-step-02"
    correction = dict(model_key=stage, basis="stage_geometry_comparison", animation_key="assemble",
                      expected_part_id="91988", part_ids=["truck31146-part-002"])
    raw = dict(FRAME, model_key=stage, category="missing", correction=correction, bbox=BOX)
    [missing] = manual_matches(raw, stage)
    assert (missing["evidence"], missing["design_id"], missing["manual_refs"][0]["pdf_page"]) == ("missing","91988",5)
    assert not manual_matches(raw)
    assert not manual_matches(dict(raw, bbox=None), stage)
    assert not manual_matches(dict(raw, correction={**correction,"expected_part_id":"2445"}), stage)


def test_unavailable_worker_removes_request_files(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from app.guide39 import infer
    from app.config import Settings

    def unavailable(*args, **kwargs):
        raise FileNotFoundError()

    monkeypatch.setattr("app.guide39.subprocess.run", unavailable)
    with pytest.raises(HTTPException) as error:
        infer(Settings("sqlite://",tmp_path,enable_guide_assist=True), b"fixture", "parts", "31146")
    assert error.value.status_code == 503 and not list(tmp_path.iterdir())
