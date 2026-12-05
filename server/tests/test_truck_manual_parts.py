"""Original callout, number-of-copies and step/instance bindings for 31146."""
from collections import Counter
import hashlib
import json

import pytest

from app.truck_manual_parts import GUIDE, lookup_manual_parts


def test_verified_plate_has_two_uses_but_known_instance_has_one_introduction():
    both = lookup_manual_parts(" 2445.DAT ")
    assert [(r["component"], r["manual_step"], r["pdf_page"]) for r in both] == [
        ("truck", 3, 5), ("truck", 46, 31)]
    assert lookup_manual_parts("truck31146-part-003") == both[:1]
    assert both[1]["instance_id"] is None
    assert lookup_manual_parts("244526") == both
    assert lookup_manual_parts("91988", step=3) == []
    assert lookup_manual_parts("unmapped") == []
    assert lookup_manual_parts("truck31146-part-002.dat") == []


def test_color_quantity_and_component_only_narrow_verified_design_results():
    red = lookup_manual_parts("3023", color_code=4)
    assert [(r["manual_step"], r["quantity"]) for r in red] == [(4, 1), (5, 1), (16, 2)]
    assert red == lookup_manual_parts("302321")
    assert len(lookup_manual_parts("3023")) == 11
    assert len(lookup_manual_parts("3023", component="helicopter")) == 2
    assert lookup_manual_parts("3023", component="truck", step=7)[0]["color_name"] == "진한 회색"
    assert lookup_manual_parts("3023", component="helicopter", step=7)[0]["pdf_page"] == 49
    red[0]["quantity"] = 999
    assert lookup_manual_parts("302321")[0]["quantity"] == 1


def test_square_plate_in_the_main_truck_booklet():
    [row] = lookup_manual_parts("3031")
    assert row == lookup_manual_parts("4243819")[0]
    assert (row["component"],row["manual_step"],row["pdf_page"],row["color_code"],row["quantity"]) == ("truck",10,9,0,1)


def test_runtime_matches_reviewed_pilot_ldraw_files_instance_color_and_source():
    index = json.loads((GUIDE / "instruction-index.json").read_text("utf-8"))
    resources = GUIDE.parents[2] / "unity/Assets/Yaneodo/Resources/Lego"
    for row in index["steps"][:3]:
        instance, = row["added_part_ids"]
        ref, = lookup_manual_parts(instance)
        scene = json.loads((resources / (row["model_key"] + ".json")).read_text("utf-8"))
        part = next(p for p in scene["parts"] if p["id"] == instance)
        assert part["part_file"] == ref["design_id"] + ".dat"
        assert ref["color_code"] == int(part["colors"][0])
        assert ref["manual_url"] == f"{index['source_url']}#page={ref['pdf_page']}"


def test_each_original_pdf_callout_and_its_printed_quantity_matches_the_index():
    pdf = pytest.importorskip("pymupdf")
    parts = json.loads((GUIDE / "part-manual-map.json").read_text("utf-8"))
    path = GUIDE / "sources" / (parts["booklet_id"] + ".pdf")
    if not path.is_file():
        pytest.skip("Optional official booklet: place 6497655.pdf under assets/guides/truck31146/sources to check printed quantities.")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == parts["manual_sha256"]
    expected, observed = Counter(), Counter()
    references = {}
    for design in parts["designs"]:
        for colour in design["colours"]:
            ref = colour["callout_xref"]
            references[ref] = colour["element_id"]
            for row in lookup_manual_parts(colour["element_id"]):
                expected[(ref, row["pdf_page"], row["quantity"])] += 1
    with pdf.open(path) as manual:
        for idx in range(3, 65):
            page = manual[idx]
            if not references.keys() & {im[0] for im in page.get_images()}:
                continue
            for im in page.get_image_info(xrefs=True):
                ref = im["xref"]
                if ref not in references:
                    continue
                left, _, _, bottom = im["bbox"]
                quantity, = (w[4] for w in page.get_text("words") if w[4].endswith("x")
                             and abs(w[0] - left) < 6 and abs(w[1] - bottom) < 4)
                observed[(ref, idx + 1, int(quantity[:-1]))] += 1
    assert observed == expected
