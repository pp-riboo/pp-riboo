"""Bind independent image evidence to verified instructions for the selected product."""
import math
from .truck_manual_parts import lookup_manual_parts

PRODUCT = "31146"
STAGES = frozenset(f"truck31146-step-{i:02d}" for i in (1, 2, 3))
VISIBLE_BASIS = "stage_visible_geometry"


def valid_region(bbox):
    if not isinstance(bbox, dict):
        return False
    values = [bbox.get(k) for k in ("x", "y", "width", "height")]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        return False
    x, y, w, h = values
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x+w <= 1.000001 and y+h <= 1.000001


def manual_matches(result, stage=None):
    if result.get("source") != "model" or result.get("can_advance") is not False:
        return []
    if stage is not None and (stage not in STAGES or result.get("model_key") != stage):
        return []
    matches = []
    seen = set()

    def add(state, design, instance, bbox, basis):
        if not isinstance(design, str) or not design.isascii() or not design.isdigit() or not valid_region(bbox):
            return
        if stage is not None and not instance:
            return
        # The solver only knows which instructions to check when a step is given.
        # A free photo of the same design may point to several additions in the book.
        refs = lookup_manual_parts(instance if stage else design)
        if not refs or any(r["design_id"] != design for r in refs):
            return
        if stage and any(r["component"] != "truck" or r["manual_step"] > int(stage[-2:]) for r in refs):
            return
        identity = instance if stage else design
        if (state, identity) in seen:
            return
        seen.add((state, identity))
        matches.append(dict(evidence=state, design_id=design, instance_id=instance if stage else "",
                            part_name=refs[0]["part_name"], color_name=refs[0]["color_name"] if stage else "",
                            bbox=bbox, basis=basis, manual_refs=refs))

    correction = result.get("correction") or {}
    if (stage == "truck31146-step-02" and result.get("category") == "missing" and correction.get("model_key") == stage
            and correction.get("basis") == "stage_geometry_comparison" and correction.get("animation_key") == "assemble"
            and correction.get("expected_part_id") == "91988" and correction.get("part_ids") == ["truck31146-part-002"]):
        add("missing", correction.get("expected_part_id"), correction["part_ids"][0],
            result.get("bbox"), correction["basis"])
    if stage and result.get("category") != "normal":
        return matches
    for part in result.get("visible_parts") or []:
        if part.get("basis") != VISIBLE_BASIS:
            continue
        add("visible", part.get("part_number"), part.get("instance_id"), part.get("bbox"), part["basis"])
    return matches
