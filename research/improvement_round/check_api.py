"""Exercise final retrained checkpoints through real multipart API requests.

Deterministic first examples are integration cases, not new accuracy evidence.
Run after every experiment has completed its frozen evaluation.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))
from fastapi.testclient import TestClient
from app.config import Settings
from app.main import create_app


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    cases = []
    (ROOT / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="improved-api-", dir=ROOT / "tmp") as folder:
        temp = Path(folder)
        settings = Settings(database_url=f"sqlite:///{temp / 'check.db'}", data_dir=temp, enable_research_models=True)
        with TestClient(create_app(settings)) as client:
            images = {m["id"]: m for m in client.get("/v1/research/models").json()["items"]}
            auxiliary = {m["id"]: m for m in client.get("/v1/research/auxiliary-models").json()["items"]}

            def submit(endpoint, model, path, field, label, **extra):
                data = {"model_id": model["id"], "declared_domain": model["domain"], **extra}
                started = time.perf_counter()
                response = client.post(endpoint, data=data, files={field:
                    (path.name, path.read_bytes(), "video/mp4" if field == "video" else "image/jpeg")})
                assert response.status_code == 200, response.text
                value = response.json()
                assert value["source"] == "model" and value["can_advance"] is False
                assert value["scores"] and all(0 <= s["score"] <= 1 for s in value["scores"])
                assert "inspection_id" not in value
                cases.append({"input": str(path.relative_to(ROOT)), "dataset_label": label,
                              "seconds_including_cold_load": time.perf_counter() - started, "response": value})
                print(model["id"], extra, label, value["decision"], flush=True)
                return value

            area = ROOT / "research/assembly_errors"
            records = read(area / "prepared/records.json")
            for model_id in ("industreal-errors-v2", "industreal-errors-v3"):
                model = images[model_id]
                for state in (8, 18):
                    for label in (0, 1):
                        row = next(r for r in records if r["split"] == "test" and r["expected_state_id"] == state and r["label"] == label)
                        value = submit("/v1/research/assembly-errors", model, area / row["path"], "image", label, expected_state_id=str(state))
                        assert value["decision"] == "uncertain"
            approval_photo = area / row["path"]

            model = images["lego-mad-v3"]
            for category in model["expected_state_ids"]:
                version = "lego_mad_v3" if category in ("Scorpion", "Unicorn") else "lego_mad_v2"
                area = ROOT / "research" / version / "real/MAD-Real" / category / "test"
                for kind in ("good", "Missing"):
                    path = sorted((area / kind).glob("*.jpg"), key=lambda p: int(p.stem))[0]
                    value = submit("/v1/research/assembly-errors", model, path, "image", kind, expected_state_id=category)
                    assert value["decision"] == "uncertain" and value["regions"] == []

            model = auxiliary["egooops-video-v2"]
            area = ROOT / "research/video_errors/smoke"
            for row in read(area / "manifest.json")["items"]:
                value = submit("/v1/research/video-errors", model, area / row["path"], "video", row["label"], context_id=row["context_id"])
                assert value["frames_used"] == len(value["frame_timestamps_seconds"]) == 16
                assert value["decision"] == "uncertain"
            assert list((temp / "research-tmp").iterdir()) == []

            # Research findings never turn an unsupported guide into a trained one.
            response = client.post("/v1/sessions", json={"guide_id": "demo-fold"})
            assert response.status_code < 300, response.text
            session = response.json()
            response = client.post("/v1/inspections", data={"session_id": session["id"]},
                                   files={"image": ("image.jpg", approval_photo.read_bytes(), "image/jpeg")})
            assert response.status_code == 201, response.text
            inspection = response.json()
            assert inspection["source"] == "unavailable" and not inspection["can_advance"]
            denied = client.post(f'/v1/sessions/{session["id"]}/advance', json={"inspection_id": inspection["id"]})
            assert denied.status_code == 409, denied.text
    output = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "fixture_used": False,
              "scope": "Actual retrained checkpoints and FastAPI multipart; not an accuracy or device test.",
              "unsupported_guide_approval_blocked": True, "cases": cases}
    (ROOT / "docs/improved-api-verification.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
