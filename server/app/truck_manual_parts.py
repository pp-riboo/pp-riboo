"""Reverse lookup of verified added-part callouts for the 31146 main variant."""
from functools import lru_cache
import json
from pathlib import Path


GUIDE = Path(__file__).resolve().parents[2] / "assets/guides/truck31146"


@lru_cache(maxsize=1)
def _locations():
    manual = json.loads((GUIDE / "instruction-index.json").read_text(encoding="utf-8"))
    parts = json.loads((GUIDE / "part-manual-map.json").read_text(encoding="utf-8"))
    if manual["manual_sha256"] != parts["manual_sha256"]:
        raise ValueError("31146 part callouts refer to a different instruction revision")
    steps = {r["id"]: r for r in manual["steps"]}
    locations = []
    for design in parts["designs"]:
        for colour in design["colours"]:
            for use in colour["uses"]:
                step = steps[use["step_id"]]
                instance = use.get("instance_id")
                if instance is not None and instance not in step["added_part_ids"]:
                    raise ValueError("31146 part instance and introduction step disagree")
                locations.append(dict(
                    design_id=design["design_id"], part_name=design["part_name"],
                    color_code=colour["color_code"], color_name=colour["color_name"],
                    element_id=colour["element_id"], instance_id=instance, quantity=use["quantity"],
                    component=step["component"], manual_step=step["manual_step"],
                    booklet_id=parts["booklet_id"], pdf_page=step["pdf_pages"][0],
                    manual_url=step["source_url"],
                ))
    return sorted(locations, key=lambda r: (r["pdf_page"], r["manual_step"]))


def lookup_manual_parts(query: str, *, component: str | None = None, step: int | None = None,
                        color_code: int | None = None) -> list[dict]:
    """Find the step that adds an instance, or all verified uses of a design or element.

    Quantity and colour describe the instruction's callout. A photographed
    loose part has no known installation instance, even for a unique design hit.
    """
    key = query.strip().casefold()
    def matches(r):
        if key.endswith(".dat"):
            return key[:-4] == r["design_id"]
        return key in (r["design_id"], r["element_id"], r["instance_id"])

    return [dict(r) for r in _locations() if matches(r)
            and (component is None or component == r["component"])
            and (step is None or step == r["manual_step"])
            and (color_code is None or color_code == r["color_code"])]
