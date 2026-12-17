"""Content regressions for the offline guide selection and part list screens."""
import json
from pathlib import Path

import pytest


RESOURCES = Path(__file__).resolve().parents[2] / "unity/Assets/Yaneodo/Resources"


def read(resource):
    return json.loads((RESOURCES / resource).read_text(encoding="utf-8"))


def test_catalog_has_selectable_previews_and_distinct_box_numbers():
    entries = read("catalog39.json")["items"]
    numbers = [item["product_number"] for item in entries if item["category"] == "lego"]
    assert len(numbers) == len(set(numbers)) and all(number.isdecimal() for number in numbers)
    assert all((RESOURCES / (item["cover"] + ".png")).is_file() for item in entries)


def test_square_paper_guides_start_from_a_complete_15cm_square():
    for entry in read("catalog39.json")["items"]:
        if entry["category"] != "origami":
            continue
        guide = read("Origami39/" + entry["id"] + ".json")
        stages = [read("Origami39/" + step["model_key"] + ".json") for step in guide["steps"]]
        points = [p for face in stages[0]["faces"]
                  for p in zip(*[iter(face["vertices"])] * 3)]
        for axis in (0, 1):
            span = max(p[axis] for p in points) - min(p[axis] for p in points)
            assert span == pytest.approx(.15)
        assert all(stage["units"] == "metres" and any(face["moving"] for face in stage["faces"])
                   for stage in stages)


def test_all_ten_basic_tutorials_have_offline_instructions_and_a_preview():
    items = read("PaperBasics/lessons.json")["items"]
    assert len(items) == len({item["id"] for item in items}) == 10
    for item in items:
        assert (RESOURCES / "PaperBasics" / (item["id"] + ".png")).is_file()
        assert item["title"] and len(item["steps"]) >= 3 and all(item["steps"])
        assert item["page"] in (17, 18)


@pytest.mark.parametrize("pack", ["Car33", "Guide30"])
def test_manual_part_buttons_can_resolve_every_added_instance(pack):
    for step in read(pack + "/guide.json")["steps"]:
        by_id = {part["id"]: part for part in read("Lego/" + step["model_key"] + ".json")["parts"]}
        ids = step["assembly_part_ids"]
        assert ids and len(ids) == len(set(ids))
        assert all(by_id[part]["part_file"].endswith(".dat") for part in ids)
