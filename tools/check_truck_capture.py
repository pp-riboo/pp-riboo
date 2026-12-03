"""Run the 31146 step-2 reviewed physical pilot through the local app's photo API."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "capture"), str(ROOT / "server")]
from toolkit import dataset_path, read_jsonl, safe_destination, validate_records

PLAN = ROOT / "capture/plans/truck31146-step02-pilot"
MANIFEST = ROOT / "capture/datasets/truck02-p01/reviewed.jsonl"
KEY = "truck31146-step-02"
PLATE = "truck31146-part-002"
CATALOG_ID = "91988"


class PilotError(ValueError):
    """An actionable message safe to show without printing input metadata."""


def reviewed_pilot(manifest):
    if not manifest.is_file():
        raise PilotError("검수한 실사진 묶음이 없습니다. 촬영 안내에 따라 reviewed.jsonl을 먼저 생성하세요.")
    if manifest.resolve() != manifest.absolute() or manifest.name != "reviewed.jsonl":
        raise PilotError("프로젝트 안의 원래 검수 파일을 지정하세요.")
    slots = {slot["sample_id"]: slot for slot in read_jsonl(PLAN / "slots.jsonl")}
    rows = read_jsonl(manifest)
    ids = {r["sample_id"] for r in rows}
    required = {key for key, slot in slots.items() if not slot["optional"]}
    if not required <= ids <= slots.keys() or len(rows) != len(ids):
        raise PilotError("필수 촬영 6장과 이 계획에 해당하는 선택 촬영만 등록하세요.")
    for row in rows:
        slot = slots[row["sample_id"]]
        fields = ("work_id", "category", "step_id", "capture_session_id", "attempt_id", "pair_role", "view", "assigned_split")
        if row["label_status"] != "reviewed" or any(row[k] != slot[k] for k in fields):
            raise PilotError("31146 2단계 계획에 맞는 사진을 모두 검수하세요.")
    if len({row["physical_build_id"] for row in rows}) != 1:
        raise PilotError("이번 점검에는 같은 실물 조립 회차의 사진을 등록하세요.")
    try:
        validate_records(rows, manifest.parent)
        for row in rows:
            human_label(row)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PilotError("검수한 사진, 부품 ID, 위치, 회차와 체크섬을 확인하세요.") from exc
    return rows


def human_label(row):
    status = row["correctness"]
    if status == "unknown":
        return "unobservable"
    if status == "normal":
        return "normal"
    if len(row["errors"]) != 1:
        raise ValueError("One reviewed error per photo is required for this pilot")
    error = row["errors"][0]
    if error["code"] == "missing_piece":
        part = error["part_observation"]
        if part["part_instance_id"] == PLATE and part["expected_part_id"] == CATALOG_ID:
            return "plate_missing"
        return "other_missing"
    return error["code"]


def summarize(observations):
    by_label = defaultdict(Counter)
    pairs = defaultdict(set)
    restored = Counter()
    versions = set()
    for row, prediction in observations:
        category = prediction["category"]
        version = prediction["model_version"]
        if (prediction["model_key"] != KEY or prediction["source"] != "model"
                or not isinstance(version, str) or not re.fullmatch(r"guide-v[0-9]+", version)
                or prediction["input_origin"] != "gallery" or prediction["can_advance"] is not False
                or category not in {"normal", "missing", "wrong_position", "wrong_orientation", "uncertain"}):
            raise PilotError("예상한 단계의 참고용 실사진 API 응답을 확인할 수 없습니다.")
        versions.add(version)
        correction = prediction["correction"]
        plate_hint = correction is not None
        if plate_hint and (not isinstance(correction, dict) or category != "missing" or correction.get("model_key") != KEY
                or correction.get("expected_part_id") != CATALOG_ID or correction.get("part_ids") != [PLATE]):
            raise PilotError("수정 안내의 단계 또는 부품 ID가 일치하지 않습니다.")
        truth = human_label(row)
        counts = by_label[truth]
        counts["photos"] += 1
        counts["api_" + category] += 1
        counts["plate_3d_hint"] += int(plate_hint)
        group = pairs[(row["attempt_id"], row["view"])]
        if truth == "plate_missing":
            group.add("missing_seen")
            if plate_hint:
                group.add("correct_hint")
        if row["pair_role"] == "corrected":
            restored["photos"] += 1
            if truth == "normal":
                restored["human_normal"] += 1
                group.add("restored_seen")
                if category == "normal":
                    restored["api_normal_on_human_normal"] += 1
                    group.add("restored_normal_hint")
    if len(versions) != 1:
        raise PilotError("하나의 모델 버전에서 나온 응답만 함께 집계할 수 있습니다.")
    controls = [counts for truth, counts in by_label.items() if truth not in {"plate_missing", "unobservable"}]
    return {
        "stage": KEY, "model_version": versions.pop(), "input_origin": "reviewed_physical_pilot", "automatic_approval": False,
        "scope": "one physical build; descriptive counts only",
        "photos": sum(c["photos"] for c in by_label.values()),
        "by_reviewed_label": dict(by_label),
        "known_control_photos": sum(c["photos"] for c in controls),
        "plate_hints_on_confirmed_missing": by_label.get("plate_missing", {}).get("plate_3d_hint", 0),
        "false_plate_hints_on_known_controls": sum(c["plate_3d_hint"] for c in controls),
        "wrong_part_photos": by_label.get("wrong_part", {}).get("photos", 0),
        "plate_hints_on_wrong_part": by_label.get("wrong_part", {}).get("plate_3d_hint", 0),
        "plate_hints_on_unobservable": by_label.get("unobservable", {}).get("plate_3d_hint", 0),
        "retake_hints": sum(c["api_uncertain"] for c in by_label.values()),
        "rechecks": dict(restored),
        "reviewed_missing_restored_pairs": sum({"missing_seen", "restored_seen"} <= p for p in pairs.values()),
        "plate_3d_hint_then_restored_normal": sum({"correct_hint", "restored_normal_hint"} <= p for p in pairs.values()),
    }


def evaluate(manifest):
    rows = reviewed_pilot(manifest)
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.config import Settings
    from app.guide39 import router

    observations = []
    with TemporaryDirectory(dir=ROOT / "tmp", prefix="truck-capture-api-") as scratch:
        folder = Path(scratch)
        app = FastAPI()
        app.include_router(router(Settings("sqlite://", folder, enable_guide_assist=True), []))
        with TestClient(app, raise_server_exceptions=False) as client:
            for row in rows:
                path = dataset_path(manifest.parent, row["image_path"])
                with path.open("rb") as image:
                    response = client.post("/v1/guide-assist", data={"model_key": KEY, "input_origin": "gallery"},
                                           files={"image": ("capture.jpg", image, "image/jpeg")})
                if response.status_code != 200:
                    raise PilotError(f"사진 참고 API가 HTTP {response.status_code}로 종료됐습니다. 집계를 저장하지 않았습니다.")
                observations.append((row, response.json()))
        if any(folder.iterdir()):
            raise PilotError("서버의 임시 파일 정리가 완료되지 않았습니다.")
    return summarize(observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new aggregate JSON inside capture/exports/")
    args = parser.parse_args()
    try:
        target = safe_destination(args.output) if args.output else None
        if target and (target.suffix.lower() != ".json" or not target.is_relative_to(ROOT / "capture/exports") or target.exists()):
            raise PilotError("capture/exports/ 아래의 새로운 JSON 파일을 선택하세요.")
        report = evaluate(MANIFEST)
        output = json.dumps(report, ensure_ascii=False, indent=2)
        if target:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8") as stream:
                stream.write(output + "\n")
        print(output)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        # Only known messages are printed; source paths, photo content and reviewer IDs remain local.
        message = str(exc) if isinstance(exc, PilotError) else "검수 자료나 API 응답 형식을 확인하세요."
        parser.exit(2, message + "\n")


if __name__ == "__main__":
    main()
