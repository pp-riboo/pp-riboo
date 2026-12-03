"""Measure stage-2 hints on development renders or exercise three HTTP requests."""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "server"), str(ROOT / "research/guide_v40")]


def development_report():
    from app.truck_step_geometry import AREA, KEY, PLATE, attach_correction
    from infer import assist

    records = json.loads((AREA / "records.json").read_text("utf-8"))["records"]
    rows = [r for r in records if r["model_key"] == KEY and r["split"] == "dev"]
    counts = Counter()
    predictions = []
    for row in rows:
        encoded = BytesIO()
        with Image.open(AREA / row["image"]) as source:
            source.convert("RGB").save(encoded, format="JPEG", quality=92)
        encoded.seek(0)
        with Image.open(encoded) as image:
            result = attach_correction(assist(image, KEY), image)
        assert result["can_advance"] is False and result["real_photo_validated"] is False
        target_missing = row["kind"] == "missing" and row["part_id"] == PLATE
        corrected = bool(result["correction"])
        if corrected:
            assert result["correction"]["part_ids"] == [PLATE] and result["category"] == "missing"
        counts["plate_removed" if target_missing else "controls"] += 1
        counts["correct_plate_hints" if target_missing else "incorrect_plate_hints"] += int(corrected)
        counts["parent_missing_on_plate_removed" if target_missing else "parent_missing_on_controls"] += int(result["category"] == "missing")
        predictions.append(dict(id=row["id"], category=result["category"], plate_hint=corrected))
    return dict(input_origin="diagnostic_synthetic", split="development", stage=KEY,
                counts=dict(counts), examples=predictions, real_photo_accuracy_measured=False)


def http_report():
    from fastapi.testclient import TestClient
    from app.config import Settings
    from app.main import create_app

    key = "truck31146-step-02"
    checks = []
    with TemporaryDirectory(dir=ROOT/"tmp", prefix="truck-31146-api-") as scratch:
        folder = Path(scratch)
        with TestClient(create_app(Settings("sqlite://", folder, enable_guide_assist=True))) as client:
            for kind, expected, part in (("missing-1", "missing", "91988"),
                                         ("normal", "normal", None),
                                         ("missing-0", "missing", None)):
                stem = f"{key}-dev-01-{kind}"
                image = ROOT/"research/guide_v40/renders"/(stem+".png")
                response = client.post("/v1/guide-assist", data=dict(model_key=key, input_origin="diagnostic_synthetic"),
                                       files={"image": ("example.png", image.read_bytes(), "image/png")})
                response.raise_for_status()
                hint = response.json()
                assert hint["source"] == "model" and hint["model_key"] == key
                assert hint["category"] == expected and (hint["correction"] or {}).get("expected_part_id") == part
                assert hint["can_advance"] is False and hint["real_photo_validated"] is False
                assert hint["input_origin"] == "diagnostic_synthetic"
                assert not list(folder.rglob("*.jpg")) and not list(folder.rglob("*.png"))
                checks.append(dict(image_id=stem, http_status=response.status_code, result=hint))
    return dict(input_origin="diagnostic_synthetic", split="development", stage=key, requests=checks,
                retained_photos=0, real_photo_accuracy_measured=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--http", action="store_true", help="Exercise the local ASGI application and its real GPU subprocess")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    summary = http_report() if args.http else development_report()
    if args.output:
        if args.output.exists():
            raise FileExistsError("Choose a new output file")
        args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary.get("counts") or {"requests_verified": len(summary["requests"])}))


if __name__ == "__main__":
    main()
