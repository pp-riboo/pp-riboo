"""Temporary fixtures exercise scoring and API plumbing, never model accuracy."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import hashlib
import json
import unittest
from PIL import Image
import check_truck_capture as pilot


def prediction(category, target=False):
    correction = None
    if target:
        correction = dict(model_key=pilot.KEY, expected_part_id=pilot.CATALOG_ID, part_ids=[pilot.PLATE])
    return dict(source="model", model_key=pilot.KEY, model_version="guide-v40", input_origin="gallery", can_advance=False,
                category=category, correction=correction)


class PhysicalPilotTests(unittest.TestCase):
    def test_false_hints_and_recovery_use_human_labels_not_filenames(self):
        part = dict(expected_part_id=pilot.CATALOG_ID, part_instance_id=pilot.PLATE)
        base = dict(capture_session_id="private-session", attempt_id="private-attempt", view="top",
                    pair_role="error", sample_id="private-normal", image_path="private-normal.jpg")
        absent = {**base, "correctness": "error", "errors": [dict(code="missing_piece", part_observation=part)]}
        swap = {**base, "correctness": "error", "errors": [dict(code="wrong_part")]}
        hidden = {**base, "correctness": "unknown"}
        restored = {**base, "correctness": "normal", "pair_role": "corrected"}
        report = pilot.summarize([(absent, prediction("missing", True)), (hidden, prediction("uncertain")),
                                  (swap, prediction("missing", True)), (restored, prediction("normal"))])
        self.assertEqual(report["false_plate_hints_on_known_controls"], 1)
        self.assertEqual(report["plate_hints_on_wrong_part"], 1)
        self.assertEqual(report["retake_hints"], 1)
        self.assertEqual(report["plate_3d_hint_then_restored_normal"], 1)
        self.assertNotIn("private", json.dumps(report))
        with self.assertRaises(ValueError):
            pilot.summarize([(absent, {**prediction("missing", True), "can_advance": True})])

    def test_six_reviewed_inputs_post_to_router_and_pending_is_refused(self):
        slots = [s for s in pilot.read_jsonl(pilot.PLAN / "slots.jsonl") if not s["optional"]]
        with TemporaryDirectory(dir=pilot.ROOT / "tmp", prefix="test-truck-physical-") as folder:
            root = Path(folder)
            manifest = root / "reviewed.jsonl"
            with self.assertRaises(pilot.PilotError):
                pilot.reviewed_pilot(manifest)
            rows = []
            for i, slot in enumerate(slots):
                image = root / f"fixture-{i}.jpg"
                Image.new("RGB", (256, 256), (35*i, 17, 32)).save(image)
                wrong = slot["pair_role"] == "error"
                part = dict(expected_part_id=pilot.CATALOG_ID, part_instance_id=pilot.PLATE, observed_part_id=None)
                errors = [dict(code="missing_piece", part_observation=part, bbox=dict(x=.1,y=.1,width=.5,height=.5))] if wrong else []
                rows.append(dict(**{k: slot[k] for k in ("schema_version","sample_id","work_id","category","step_id",
                    "capture_session_id","attempt_id","pair_role","assigned_split","view")}, record_kind="capture",
                    image_path=image.name, source_type="real_capture", correctness="error" if wrong else "normal",
                    label_status="reviewed", errors=errors, visibility="clear", physical_build_id="fixture-build",
                    reviewer_id="fixture-reviewer", operator_id="fixture-operator", license="TEST-ONLY", attribution="TEST-ONLY",
                    sha256=hashlib.sha256(image.read_bytes()).hexdigest(), evidence_note="Temporary fixture only"))
            manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
            with patch("app.guide39.infer", return_value=prediction("uncertain")) as fake_worker:
                report = pilot.evaluate(manifest)
            self.assertEqual(fake_worker.call_count, 6)
            self.assertEqual(report["retake_hints"], 6)
            self.assertEqual(report["plate_3d_hint_then_restored_normal"], 0)
            self.assertNotIn("fixture", json.dumps(report))
            self.assertNotIn(folder, json.dumps(report))
            rows[0]["label_status"] = "pending"
            manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf8")
            with self.assertRaises(pilot.PilotError):
                pilot.reviewed_pilot(manifest)


if __name__ == "__main__":
    unittest.main()
