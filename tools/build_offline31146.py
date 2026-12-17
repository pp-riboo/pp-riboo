"""Recreate the Unity 31146 offline references from the public repair meshes."""
import argparse
from io import BytesIO
from pathlib import Path
import sys

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/truck_step61"))
from public_render import CASES, normalize, render

ASSETS = ROOT / "unity/Assets/Yaneodo/Resources/Offline31146"


def assets():
    for step, states in CASES.items():
        bank = bytearray()
        for yaw in (-24, 0, 24):
            for pitch in ((44, 60) if step == 11 else (18, 35)):
                rgb, sites = render(step, "normal", yaw, pitch)
                _, (x, y, w, h) = normalize(rgb)
                mask = cv2.resize(sites[y:y+h, x:x+w], (128, 96), interpolation=cv2.INTER_NEAREST)
                for label, state in enumerate(states):
                    pixels, _ = render(step, state, yaw, pitch)
                    thumbnail, _ = normalize(pixels)
                    bank.append(label)
                    bank.extend(thumbnail.tobytes())
                    bank.extend(mask.tobytes())
        yield f"bank{step}.bytes", bytes(bank)
        for state in states:
            rgb, _ = render(step, state, 1, 59 if step == 11 else 19)
            stream = BytesIO()
            Image.fromarray(rgb).save(stream, "JPEG", quality=91)
            yield f"{step}-{state}.bytes", stream.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, data in assets():
        path = ASSETS / name
        if args.check:
            if path.read_bytes() != data:
                raise SystemExit("Public render mismatch: " + name)
        else:
            ASSETS.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
    print("Verified public geometry references" if args.check else "Generated public geometry references")
