"""Real-checkpoint integration checks, separate from aggregate model evaluation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from fastapi.testclient import TestClient
from app.config import Settings
from app.main import create_app


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images-only", action="store_true", help="Video model still training; do not claim video verification")
    args = parser.parse_args()
    root_tmp = ROOT / "tmp"
    root_tmp.mkdir(exist_ok=True)
    cases = []
    with tempfile.TemporaryDirectory(prefix="additional-api-", dir=root_tmp) as folder:
        temp = Path(folder)
        settings = Settings(database_url=f"sqlite:///{temp / 'check.db'}", data_dir=temp, enable_research_models=True)
        with TestClient(create_app(settings)) as client:
            images = {m["id"]: m for m in client.get("/v1/research/models").json()["items"]}
            auxiliary = {m["id"]: m for m in client.get("/v1/research/auxiliary-models").json()["items"]}

            def submit(endpoint, model, path, kind, expected_label, **extra):
                fields = {"model_id": model["id"], "declared_domain": model["domain"], **extra}
                start = time.perf_counter()
                response = client.post(endpoint, data=fields, files={kind: (path.name, path.read_bytes(), "video/mp4" if kind == "video" else "image/jpeg")})
                elapsed = time.perf_counter() - start
                assert response.status_code == 200, response.text
                value = response.json()
                assert value["source"] == "model" and value["can_advance"] is False
                cases.append({"model_id": model["id"], "input": str(path.relative_to(ROOT)),
                              "dataset_label": expected_label, "elapsed_seconds_including_first_load": elapsed, "response": value})
                print(model["id"], expected_label, value.get("decision", value.get("relative_progress")), round(elapsed, 3), flush=True)
                return value

            mad = images["lego-mad-v2"]
            area = ROOT / "research/lego_mad_v2"
            splits = read(area / "results/split.json")
            for category in mad["expected_state_ids"]:
                for kind in ("good", "Missing"):
                    path = area / next(p for p in splits[category]["test"] if Path(p).parent.name == kind)
                    value = submit("/v1/research/assembly-errors", mad, path, "image", kind, expected_state_id=category)
                    assert value["decision"] == "uncertain" and value["regions"] == []  # explicit failed-validation release policy

            origami = auxiliary["origamitrace-progress-v1"]
            area = ROOT / "research/origamitrace"
            heldout = [r for r in read(area / "dataset.json")["records"] if r["split"] == "test"]
            for row in (heldout[0], heldout[-1]):
                value = submit("/v1/research/progress", origami, area / row["path"], "image", row["relative_progress"])
                assert not value["error_assessed"] and not value["exact_step_assessed"]
                assert 0 <= value["relative_progress"] <= 1 and "decision" not in value

            if not args.images_only:
                video = auxiliary["egooops-video-v1"]
                area = ROOT / "research/video_errors/smoke"
                for row in read(area / "manifest.json")["items"]:
                    value = submit("/v1/research/video-errors", video, area / row["path"], "video", row["label"], context_id=row["context_id"])
                    assert value["frames_used"] == len(value["frame_timestamps_seconds"]) == 16
                assert list((temp / "research-tmp").iterdir()) == []
    output = ROOT / "docs" / ("additional-image-api-verification.json" if args.images_only else "additional-api-verification.json")
    output.write_text(json.dumps({"checked_at_utc": datetime.now(timezone.utc).isoformat(), "fixture_used": False,
                                 "scope": "Actual trained checkpoints and FastAPI multipart. Integration check, not accuracy or device test.",
                                 "video_included": not args.images_only, "cases": cases}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
