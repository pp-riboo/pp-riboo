"""Real-source integrity and negative-path tests; no artificial training photos."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent
torch.set_num_threads(2)


def module(name):
    spec = importlib.util.spec_from_file_location("origamitrace_test_" + name, ROOT / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def dataset():
    return json.loads((ROOT / "dataset.json").read_text(encoding="utf-8"))


def test_downloaded_real_sources_and_full_design_splits(dataset):
    module("train").validate_dataset(dataset)
    assert dataset["image_count"] == 107
    assert dataset["full_distribution_access"]["guestbook_submitted"] is False
    assert dataset["full_distribution_access"]["downloaded"] is False


def test_design_leakage_rejected(dataset):
    dataset["groups"]["test"].append(dataset["groups"]["train"][0])
    with pytest.raises(ValueError, match="Design leakage"):
        module("train").validate_dataset(dataset)


def test_cross_split_duplicate_rejected(dataset):
    first = next(r for r in dataset["records"] if r["split"] == "test")
    other = next(r for r in dataset["records"] if r["split"] == "train")
    other["sha256"] = first["sha256"]
    with pytest.raises(ValueError, match="Exact image leakage"):
        module("train").validate_dataset(dataset)


@pytest.mark.parametrize("field,value,message", [
    ("path", "../../../../unrelated.jpg", "outside public-source"),
    ("relative_progress", .345, "Progress target"),
    ("label_scope", "error_free_approval", "Unexpected label scope"),
    ("sha256", "0" * 64, "modified real source image"),
])
def test_untrusted_manifest_values_rejected(dataset, field, value, message):
    dataset["records"][0][field] = value
    with pytest.raises(ValueError, match=message):
        module("train").validate_dataset(dataset)


def test_bundle_tampering_rejected_before_deserialization(tmp_path):
    manifest = json.loads((ROOT / "results/manifest.json").read_text(encoding="utf-8"))
    (tmp_path / manifest["checkpoint"]).write_bytes(b"tampered")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        module("predict").Predictor(tmp_path)


def test_bundle_path_escape_rejected(tmp_path):
    manifest = json.loads((ROOT / "results/manifest.json").read_text(encoding="utf-8"))
    manifest["checkpoint"] = "../../outside.pt"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="inside its bundle"):
        module("predict").Predictor(tmp_path)


def test_import_by_file_and_actual_training_photo_inference(dataset):
    predictor = module("predict").Predictor(ROOT / "results")
    record = next(r for r in dataset["records"] if r["split"] == "train")
    with Image.open(ROOT / record["path"]) as image:
        result = predictor.predict(image)
    assert set(result) == {"relative_progress", "reason"}
    assert math.isfinite(result["relative_progress"])
    assert 0 <= result["relative_progress"] <= 1
    with pytest.raises(ValueError, match="PIL image"):
        predictor.predict(None)
