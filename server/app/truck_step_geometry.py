"""Match the visible red base and check the expected plate footprint on 31146 step 2.

Runs inside the existing local GPU worker environment. References are paired
normal/plate-removed TRAIN renders of the same reviewed CAD instance and camera.
Only a confidently missing plate gets a part-specific, non-approving guide.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
if __package__:
    from .truck_visible_geometry import KEYS, find_visible_parts
else:
    from truck_visible_geometry import KEYS, find_visible_parts


ROOT = Path(__file__).resolve().parents[2]
AREA = ROOT / "research/guide_v40"
RESOURCES = ROOT / "unity/Assets/Yaneodo/Resources/Lego"
KEY = "truck31146-step-02"
PLATE = "truck31146-part-002"
MAX_SIDE = 384


def checked_binding():
    index = json.loads((ROOT / "assets/guides/truck31146/instruction-index.json").read_text("utf-8"))
    step = next(row for row in index["steps"] if row["model_key"] == KEY)
    asset = json.loads((RESOURCES / f"{KEY}.json").read_text("utf-8"))
    motion = next(row for row in asset["motions"] if row["key"] == "assemble")
    part = next(row for row in asset["parts"] if row["id"] == PLATE)
    if (asset["model_key"] != KEY or not asset["instruction_mapping_reviewed"]
            or step["added_part_ids"] != [PLATE] or motion["part_ids"] != [PLATE]
            or part["part_file"] != "91988.dat"):
        raise ValueError("Step geometry and motion disagree")
    return dict(model_key=KEY, animation_key=motion["key"], part_ids=[PLATE],
                expected_part_id=Path(part["part_file"]).stem, basis="stage_geometry_comparison")


def image_pixels(image):
    rgb = image.convert("RGB")
    rgb.thumbnail((MAX_SIDE, MAX_SIDE))
    return np.asarray(rgb, dtype=np.int16)


def red_base(rgb):
    r, g, b = rgb.transpose(2, 0, 1)
    red = ((r > 55) & (r > 1.5 * g + 15) & (r > 1.5 * b + 15)).astype("uint8")
    count, labels, stats, _ = cv2.connectedComponentsWithStats(red, connectivity=8)
    if count < 2:
        return None
    label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    x, y, w, h, area = stats[label]
    if min(w, h) < 6 or area < 90 or area < .93 * red.sum():
        return None
    mask = (labels == label).astype("uint8")
    silhouette = cv2.resize(mask[y:y+h, x:x+w], (40, 40), interpolation=cv2.INTER_NEAREST).astype(bool)
    return (int(x), int(y), int(w), int(h)), silhouette, mask


def train_templates():
    rows = json.loads((AREA / "records.json").read_text("utf-8"))["records"]
    for row in rows:
        if (row["split"], row["model_key"], row["kind"], row["part_id"]) != ("train", KEY, "missing", PLATE):
            continue
        with Image.open(AREA / row["image"]) as image:
            missing = image_pixels(image)
        with Image.open(AREA / row["normal"]) as image:
            normal = image_pixels(image)
        anchor = red_base(missing)
        if anchor is None:
            continue
        (x, y, w, h), silhouette, base = anchor
        changed = (np.max(np.abs(normal - missing), axis=2) > 24) & (base == 0)
        yy, xx = np.nonzero(changed)
        # A hidden or subpixel plate cannot establish an absence from this view.
        if len(xx) < max(55, .20 * base.sum()):
            continue
        yield w / h, silhouette, (xx - x + .5) / w, (yy - y + .5) / h


def missing_plate_box(image, templates):
    rgb = image_pixels(image)
    anchor = red_base(rgb)
    if anchor is None:
        return None
    (x, y, w, h), silhouette, mask = anchor
    height, width = mask.shape
    if x < 2 or y < 2 or x+w > width-2 or y+h > height-2:
        return None
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    background = np.median(border, axis=0)
    if np.percentile(np.abs(border - background).max(axis=1), 95) > 17:
        return None
    # Conservative visibility check. A busy scene, extra grey piece, or an
    # off-to-the-side plate could otherwise be mistaken for a missing plate.
    contrast = np.abs(rgb - background).max(axis=2)
    near_red = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
    if np.count_nonzero((contrast > 32) & ~near_red) > max(24, .10 * mask.sum()):
        return None
    supports = []
    for aspect, ref, dx, dy in templates:
        if abs(np.log((w / h) / aspect)) > .18:
            continue
        iou = (silhouette & ref).sum() / (silhouette | ref).sum()
        if iou < .87:
            continue
        xx, yy = np.floor(x + w * dx).astype(int), np.floor(y + h * dy).astype(int)
        if xx.min() < 1 or yy.min() < 1 or xx.max() >= width-1 or yy.max() >= height-1:
            continue
        if np.mean(contrast[yy, xx] <= 22) < .93:
            continue
        box = np.array([xx.min(), yy.min(), xx.max()+1, yy.max()+1], dtype=float)
        supports.append((iou, box))
    if not supports:
        return None
    supports.sort(key=lambda item: -item[0])
    best, box = supports[0]
    # When indistinguishable red silhouettes put the plate on opposite sides,
    # the expected image position is ambiguous. Ask for another angle.
    for score, other in supports[1:]:
        if best - score > .025:
            break
        overlap = np.maximum(0, np.minimum(box[2:], other[2:]) - np.maximum(box[:2], other[:2])).prod()
        union = np.prod(box[2:]-box[:2]) + np.prod(other[2:]-other[:2]) - overlap
        if overlap / union < .40:
            return None
    return dict(x=float(box[0] / width), y=float(box[1] / height),
                width=float((box[2]-box[0]) / width), height=float((box[3]-box[1]) / height))


def attach_correction(result, image):
    if (result.get("model_key") not in KEYS or result.get("source") != "model"
            or result.get("model_version") != "guide-v40" or result.get("can_advance") is not False
            or result.get("real_photo_validated") is not False):
        raise ValueError("Unexpected parent model output")
    result = {**result, "correction": None, "visible_parts": []}
    if result["category"] == "normal":
        result["visible_parts"] = find_visible_parts(image,result["model_key"])
    if result["model_key"] == KEY and result["category"] == "missing":
        box = missing_plate_box(image, train_templates())
        if box is not None:
            result.update(correction=checked_binding(), bbox=box, bbox_source="expected_plate_footprint",
                          reason="빨간 받침을 기준으로 회색 판이 들어갈 자리를 비교했어요. 3D 안내와 실제 조립을 확인해 주세요.")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["assist"])
    parser.add_argument("--key", choices=KEYS, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(AREA))
    from infer import assist
    with Image.open(args.image) as image:
        result = attach_correction(assist(image, args.key), image)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
