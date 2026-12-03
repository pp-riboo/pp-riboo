"""Run frozen part detectors on a camera photo before looking up instruction steps."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "photo_manual_v57"))
from lookup import ProposalGenerator, box_iou, cut, load_recognizer, manual, open_local, proposals


def supplement(photo, existing):
    # Hue remains similar across a brick's bright studs and its shaded side wall.
    width, height = photo.size
    scale = min(1., 560 / max(width, height))
    rgb = cv2.resize(np.asarray(photo), (round(width * scale), round(height * scale)))
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    h, w = hue.shape
    masks = []
    for center in range(0, 180, 15):
        delta = np.abs(hue.astype(np.int16) - center)
        masks.append((np.minimum(delta, 180 - delta) <= 10) & (sat >= 55) & (val >= 28))
    masks.extend([(sat < 58) & (val > 158), (sat < 75) & (val < 88)])
    candidates = []
    for pixels in masks:
        connected = cv2.morphologyEx(pixels.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(connected, connectivity=8)
        for x, y, bw, bh, area in stats[1:]:
            box_area = bw * bh
            if min(bw, bh) < 8 or not .0015 <= box_area / (w * h) <= .68:
                continue
            fill = area / box_area
            if fill < .24 or max(bw / bh, bh / bw) > 8:
                continue
            pad = .04
            box = [max(0., (x - pad*bw)/w), max(0., (y - pad*bh)/h),
                   min(1., (x + (1+pad)*bw)/w), min(1., (y + (1+pad)*bh)/h)]
            # Favour solid regions without letting one big assembly dominate all slots.
            priority = float(fill * min(1., area / 230))
            candidates.append((priority, box))
    boxes = [b for b, _ in existing]
    extras = []
    for _, box in sorted(candidates, key=lambda item: -item[0]):
        if all(box_iou(box, other) < .82 for other in boxes):
            boxes.append(box)
            extras.append((box, cut(photo, box)))
        if len(extras) == 40:
            break
    return extras


def get_model(version, policy):
    if version == "v57":
        return load_recognizer("adapted-" + policy)
    sys.path.insert(0, str(HERE.parent / "part_shape58"))
    from recognizer import ShapeRecognizer
    return ShapeRecognizer(policy=policy)


def lookup_steps(design, product):
    if not design or product == "none":
        return []
    rows = manual(design, product)
    return [dict(component=r["component"], step=r.get("manual_step", r.get("step")),
                 page=r.get("pdf_page", r.get("manual_page")), url=r["manual_url"]) for r in rows]


def identify(samples, model, product):
    if not samples:
        return []
    predictions = model.predict_many([sample for _, sample in samples])
    return [dict(box=box, design=p["observed_design"], top=p["top_design"],
                 score=p["probability"], margin=p["margin"],
                 steps=lookup_steps(p["observed_design"], product))
            for (box, _), p in zip(samples, predictions, strict=True)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--product", choices=["31146", "microscope", "none"], required=True)
    p.add_argument("--version", choices=["v57", "v58"], default="v58")
    p.add_argument("--policy", choices=["candidate", "strict"], default="candidate")
    p.add_argument("--component", help="Optional manual section actually selected by the user")
    args = p.parse_args()
    if args.component:
        if args.product == "microscope":
            catalog = json.loads((HERE.parent/"manual_real_v57/manual-index.json").read_text(encoding="utf8"))
            components = {r["component"] for rows in catalog["designs"].values() for r in rows}
        else:
            components = {"truck","helicopter"} if args.product == "31146" else set()
        if args.component not in components:
            p.error("Unknown section. Available: " + ", ".join(sorted(components)))
    photo = open_local(args.image)
    samples = proposals(photo, ProposalGenerator())
    if args.version == "v58":
        samples += supplement(photo, samples)
    rows = identify(samples, get_model(args.version, args.policy), args.product)
    if args.component:
        for row in rows:
            row["steps"] = [s for s in row["steps"] if s["component"] == args.component]
    print(json.dumps(dict(policy=args.policy, selected_section=args.component, auto_advance=False,
                          candidates=[r for r in rows if r["design"]]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
