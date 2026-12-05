"""Check the shipped guide library and the full 31146 page order."""
import json
import runpy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESOURCES = ROOT / "unity/Assets/Yaneodo/Resources"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_public_library_rebuilds_and_contains_only_public_instruction_text():
    published = load(ROOT / "infra/guide-site/v1/guide-library.json")
    assert published == runpy.run_path(str(ROOT / "tools/build_guide_library.py"))["build"]()
    assert {book["product"]: len(book["steps"]) for book in published["books"]} == {
        "31040": 21, "21340": 6, "31146": 96,
    }
    for book in published["books"]:
        assert len({step["id"] for step in book["steps"]}) == len(book["steps"])
        for step in book["steps"]:
            assert set(step) == {"id", "instruction"}
            assert 0 < len(step["instruction"]) <= 380


def test_truck_sequence_keeps_component_boundaries_and_both_rotor_pages():
    index = load(RESOURCES / "Truck31146/instruction-index.json")
    assert index == load(ROOT / "assets/guides/truck31146/instruction-index.json")
    rows = index["steps"]
    assert [r["id"] for r in rows] == [
        f"{part}-{i:02}" for part, count in (("truck",63),("helicopter",33))
        for i in range(1,count+1)
    ]
    pages = [n for row in rows for n in row["pdf_pages"]]
    assert pages == sorted(pages) and len(pages) == 97
    assert rows[63+29]["pdf_pages"] == [61,62]
    for number in (10, 12, 27):
        step = rows[number-1]
        assert step["instruction"] and not step["ai_enabled"]
