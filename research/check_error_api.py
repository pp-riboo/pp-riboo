"""Exercise the real local checkpoints through the API; never inject a predictor.

This checks integration, not aggregate accuracy (see each evaluation report).
"""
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


def samples(model):
    if model["id"] == "lego-mad-v1":
        area = ROOT / "research/lego_mad"
        split = json.loads((area / "results/split.json").read_text())
        for kind in ("good", "Missing"):
            path = next(p for p in split["test"] if Path(p).parent.name == kind)
            yield area / path, None, kind
    elif model["id"] == "industreal-errors-v1":
        area = ROOT / "research/assembly_errors"
        records = json.loads((area / "prepared/records.json").read_text())
        for label in (0, 1, 2, 3):
            record = next((r for r in records if r["split"] == "test" and r["label"] == label
                           and str(r["expected_state_id"]) in model["expected_state_ids"]), None)
            if record:
                yield area / record["path"], str(record["expected_state_id"]), str(label)


def main():
    (ROOT / "tmp").mkdir(exist_ok=True)
    results = []
    with tempfile.TemporaryDirectory(prefix="actual-error-api-", dir=ROOT / "tmp") as folder:
        data = Path(folder)
        settings = Settings(database_url=f"sqlite:///{data / 'check.db'}", data_dir=data, enable_research_models=True)
        with TestClient(create_app(settings)) as client:
            catalog = client.get("/v1/research/models").json()
            assert catalog["items"], "No trained model bundles found"
            for model in catalog["items"]:
                for path, state, label in samples(model):
                    fields = {"model_id": model["id"], "declared_domain": model["domain"]}
                    if state is not None:
                        fields["expected_state_id"] = state
                    start = time.perf_counter()
                    response = client.post("/v1/research/assembly-errors", data=fields,
                                           files={"image": ("capture.jpg", path.read_bytes(), "image/jpeg")})
                    elapsed = time.perf_counter() - start
                    assert response.status_code == 200, response.text
                    result = response.json()
                    assert result["source"] == "model" and result["can_advance"] is False
                    assert result["scores"] and all(0 <= s["score"] <= 1 for s in result["scores"])
                    results.append({"image": str(path.relative_to(ROOT)), "actual_dataset_label": label,
                                    "seconds_including_upload_decode": elapsed, "response": result})
                    print(model["id"], label, result["decision"], round(elapsed, 3), flush=True)
            # Enabling research never enables real approval for untrained guide content.
            session = client.post("/v1/sessions", json={"guide_id": "demo-fold"}).json()
            photo = next(samples(catalog["items"][0]))[0]
            result = client.post("/v1/inspections", data={"session_id": session["id"]},
                                 files={"image": ("photo.jpg", photo.read_bytes(), "image/jpeg")}).json()
            assert result["source"] == "unavailable" and not result["can_advance"]
    report = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "fixture_used": False,
              "scope": "Actual checkpoints + FastAPI TestClient multipart; not physical-device or network latency evaluation",
              "unsupported_guide_approval_blocked": True, "cases": results}
    (ROOT / "docs/error-api-verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
