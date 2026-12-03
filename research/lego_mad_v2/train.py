"""Fit two preregistered normal-memory methods, then evaluate the new test once.

The comparison refits the original v1 algorithm on the exact same new training
splits. It never uses Bird's checkpoint/test as a tuning signal.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import torch
from PIL import Image
from predict import FeatureEncoder, Predictor

ROOT = Path(__file__).resolve().parent
CATEGORIES = ("Elephant", "Parrot", "Pig")
SEED = 20261127


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def auroc(labels, scores):
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    positives, negatives = scores[labels], np.sort(scores[~labels])
    if len(positives) == 0 or len(negatives) == 0: return None
    left, right = np.searchsorted(negatives, positives, "left"), np.searchsorted(negatives, positives, "right")
    return float(np.mean((left + .5 * (right - left)) / len(negatives)))


@torch.inference_mode()
def coreset(patches):
    generator = torch.Generator().manual_seed(SEED)
    if len(patches) > 16000:
        patches = patches[torch.randperm(len(patches), generator=generator)[:16000]]
    projection = torch.randn(patches.shape[1], 64, generator=generator) / 8
    points = patches @ projection
    squared_norms = (points * points).sum(dim=1)
    center = int(((points - points.mean(dim=0)) ** 2).sum(dim=1).argmax())
    nearest = torch.full((len(points),), float("inf"))
    selected = []
    for index in range(min(1024, len(points))):
        selected.append(center)
        distances = (squared_norms + squared_norms[center] - 2 * (points @ points[center])).clamp_min(0)
        nearest = torch.minimum(nearest, distances)
        nearest[selected] = -1
        center = int(nearest.argmax())
    return patches[selected].contiguous()


@torch.inference_mode()
def raw(encoder, fitted, image, quantile):
    patches, global_, shape = encoder.encode(image)
    distances = (1 - patches @ fitted["patch_bank"].T).min(dim=1).values.clamp_min(0)
    global_distance = float((1 - global_ @ fitted["global_bank"].T).min().clamp_min(0))
    return float(torch.quantile(distances, quantile)), distances.reshape(shape).numpy(), global_distance


def baseline_response(image, fitted, values):
    score, _, global_distance = values
    bounded = float(np.clip(score / max(2 * fitted["threshold"], 1e-8), 0, 1))
    decision = "suspected_error" if bounded >= .6 else "normal_candidate" if bounded <= .4 else "uncertain"
    if min(image.size) < 128 or np.asarray(image.resize((64, 64))).std() < 8 or global_distance > .65:
        decision = "uncertain"
    return {"score": bounded, "decision": decision}


def metric(rows, key):
    labels = [row["actual_label"] == "missing" for row in rows]
    decisions = Counter(row[key]["decision"] for row in rows)
    missing_as_normal = sum(label and row[key]["decision"] == "normal_candidate" for row, label in zip(rows, labels))
    normal_as_error = sum(not label and row[key]["decision"] == "suspected_error" for row, label in zip(rows, labels))
    return {"test_normal": sum(not label for label in labels), "test_missing": sum(labels),
            "image_auroc": auroc(labels, [row[key]["distance"] for row in rows]),
            "decisions": dict(decisions), "unknown_rate": decisions["uncertain"] / len(rows),
            "missing_as_normal_candidate": missing_as_normal, "normal_as_suspected_error": normal_as_error}


def verify_integrity(splits, output):
    file_groups, pixel_groups = defaultdict(list), defaultdict(list)
    records, masks = [], 0
    for category, groups in splits.items():
        for group, paths in groups.items():
            for relative in paths:
                path = ROOT / relative
                file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                    size = rgb.size
                    pixel_sha = hashlib.sha256(rgb.tobytes()).hexdigest()
                record = {"category": category, "group": group, "path": relative, "size": size,
                          "file_sha256": file_sha, "pixel_sha256": pixel_sha}
                records.append(record); file_groups[file_sha].append(record); pixel_groups[pixel_sha].append(record)
                if group == "test" and path.parent.name == "Missing":
                    target = path.parents[2] / "ground_truth" / "Missing" / (path.stem + ".png")
                    with Image.open(target) as mask:
                        if mask.size != size: raise RuntimeError("Mask dimensions do not match image")
                    masks += 1
    duplicates = {"file": [items for items in file_groups.values() if len(items) > 1],
                  "pixel": [items for items in pixel_groups.values() if len(items) > 1]}
    crossings = {key: [items for items in groups if len({item['group'] for item in items}) > 1] for key, groups in duplicates.items()}
    report = {"rgb_count": len(records), "mask_count": masks, "duplicate_groups": duplicates,
              "cross_split_duplicate_groups": crossings, "records": records,
              "session_independence": "not_verifiable_no_instance_or_session_ids"}
    write_json(output / "integrity.json", report)
    if any(crossings.values()): raise RuntimeError("Cross-split duplicate found; stop before training/test evaluation")


def main():
    torch.set_num_threads(2)
    started = time.monotonic()
    output = ROOT / "results"; output.mkdir(exist_ok=True)
    if (output / "evaluation-started.json").exists():
        raise RuntimeError("Untouched test evaluation already started. Refusing a test-driven rerun.")
    if not (ROOT / "acquisition.json").exists(): raise RuntimeError("Complete verified acquisition first")
    splits = {}
    for category in CATEGORIES:
        data = ROOT / "real" / "MAD-Real" / category
        normals = sorted((data / "train" / "good").glob("*.jpg"), key=lambda path: int(path.stem))
        tests = sorted((data / "test" / "good").glob("*.jpg")) + sorted((data / "test" / "Missing").glob("*.jpg"))
        splits[category] = {"fit": [str(path.relative_to(ROOT)) for path in normals[:-10]],
                            "calibration": [str(path.relative_to(ROOT)) for path in normals[-10:]],
                            "test": [str(path.relative_to(ROOT)) for path in tests]}
    if sum(len(group["fit"]) for group in splits.values()) != 125 or sum(len(group["test"]) for group in splits.values()) != 73:
        raise RuntimeError("Unexpected archive counts")
    write_json(output / "split.json", splits)
    verify_integrity(splits, output)
    print("Integrity passed; fit/calibration begins without test inference.", flush=True)
    state = torch.load(ROOT / "weights" / "resnet18-f37072fd.pth", map_location="cpu", weights_only=True)
    encoder = FeatureEncoder(state)
    legacy_path = ROOT.parent / "lego_mad" / "predict.py"
    spec = importlib.util.spec_from_file_location("fixed_legacy_mad_predictor", legacy_path)
    legacy = importlib.util.module_from_spec(spec); spec.loader.exec_module(legacy)
    legacy_weight = next((ROOT.parent / "torch-cache").rglob("mobilenet_v3_small-047dcff4.pth"))
    legacy_state = torch.load(legacy_weight, map_location="cpu", weights_only=True)
    legacy_encoder = legacy.FeatureEncoder(legacy_state)
    fitted_categories, baseline_categories = {}, {}
    for category in CATEGORIES:
        local_features, global_features, legacy_local, legacy_global = [], [], [], []
        for index, relative in enumerate(splits[category]["fit"]):
            with Image.open(ROOT / relative) as image:
                patches, global_, _ = encoder.encode(image)
                old_patches, old_global, _ = legacy_encoder.encode(image)
            local_features.append(patches); global_features.append(global_)
            legacy_local.append(old_patches[::3]); legacy_global.append(old_global)
            print("fit", category, index + 1, len(splits[category]["fit"]), flush=True)
        bank = coreset(torch.cat(local_features))
        old_bank = torch.cat(legacy_local); generator = torch.Generator().manual_seed(SEED)
        if len(old_bank) > 6000: old_bank = old_bank[torch.randperm(len(old_bank), generator=generator)[:6000]]
        fitted = {"patch_bank": bank, "global_bank": torch.cat(global_features)}
        baseline = {"patch_bank": old_bank, "global_bank": torch.cat(legacy_global)}
        calibration_scores, calibration_pixels, old_scores, old_pixels = [], [], [], []
        for relative in splits[category]["calibration"]:
            with Image.open(ROOT / relative) as image:
                score, heatmap, _ = raw(encoder, fitted, image, .99)
                old_score, old_heatmap, _ = raw(legacy_encoder, baseline, image, .98)
            calibration_scores.append(score); calibration_pixels.extend(heatmap.ravel().tolist())
            old_scores.append(old_score); old_pixels.extend(old_heatmap.ravel().tolist())
        fitted.update(threshold=float(np.quantile(calibration_scores, .95)), pixel_threshold=float(np.quantile(calibration_pixels, .995)))
        baseline.update(threshold=float(np.quantile(old_scores, .95)), pixel_threshold=float(np.quantile(old_pixels, .995)))
        fitted_categories[category], baseline_categories[category] = fitted, baseline
        write_json(output / f"calibration-{category}.json", {"new_scores": calibration_scores, "baseline_scores": old_scores,
            "new_threshold": fitted["threshold"], "baseline_threshold": baseline["threshold"], "fit_images": len(local_features),
            "new_patch_bank_count": len(bank), "baseline_patch_bank_count": len(old_bank)})
        print("calibrated", category, fitted["threshold"], baseline["threshold"], flush=True)
    checkpoint = output / "normal-coreset.pt"
    torch.save({"backbone_state": state, "categories": fitted_categories}, checkpoint)
    torch.save({"backbone_state": legacy_state, "categories": baseline_categories}, output / "comparison-mobilenet-bank.pt")
    limitations = [
        "MAD-Real Elephant·Parrot·Pig 완성품 연구만 지원합니다. 초기 앱 작품 선정이나 자동 제품 인식이 아닙니다.",
        "정상 사진의 특징 메모리를 학습했습니다. 오류 유형·조립 단계·부품 ID·수정 동작을 분류하지 않습니다.",
        "점수는 정상 메모리와의 거리이며 보정된 오류 확률이 아닙니다. 조립 승인·재검증 통과에 쓰지 않습니다.",
        "공식 분할은 유지했지만 실물 개체·촬영 세션 ID가 없어 새 실물/세션 일반화는 검증하지 못했습니다.",
        "예측 영역은 32×32 특징 격자의 거친 이상 위치입니다. 정밀 부품 위치나 3D 정합이 아닙니다.",
        "자료는 CC BY-NC-SA 4.0 연구 범위입니다. 저자의 실사진 배경·조명·저작권 관련 주의를 유지합니다."
    ]
    manifest = {"id": "lego-mad-v2", "title": "추가 실사진 레고 누락 연구 · Elephant / Parrot / Pig", "domain": "lego_mad_real_v2",
        "model_version": "resnet18-neighborhood-coreset-v2", "data_version": "MAD-Real-Elephant-Parrot-Pig-official-2023",
        "license": "CC-BY-NC-SA-4.0 (MAD data/derived memory); pretrained backbone torchvision/ImageNet terms",
        "context_label": "검사할 레고 종류 (조립 단계 번호 아님)", "expected_state_ids": list(CATEGORIES),
        "checkpoint": checkpoint.name, "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "limitations": limitations, "can_advance": False, "evaluation_scope": "public_dataset_research_only"}
    write_json(output / "manifest.json", manifest)
    predictor = Predictor(output)
    write_json(output / "evaluation-started.json", {"at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": hashlib.sha256((ROOT / "experiment-plan.json").read_bytes()).hexdigest(),
        "checkpoint_sha256": manifest["checkpoint_sha256"], "baseline_source_sha256": hashlib.sha256(legacy_path.read_bytes()).hexdigest()})
    rows, per_category = [], {}
    for category in CATEGORIES:
        new_pixel_labels, new_pixel_scores, old_pixel_labels, old_pixel_scores = [], [], [], []
        for relative in splits[category]["test"]:
            path = ROOT / relative; missing = path.parent.name == "Missing"
            with Image.open(path) as image:
                new_raw = predictor.raw(image, category)
                prediction = predictor.prediction_from_raw(image, category, new_raw)
                old_raw = raw(legacy_encoder, baseline_categories[category], image, .98)
                old_response = baseline_response(image, baseline_categories[category], old_raw)
            if missing:
                mask_path = path.parents[2] / "ground_truth" / "Missing" / (path.stem + ".png")
                with Image.open(mask_path) as mask:
                    new_target = np.asarray(mask.convert("L").resize((32, 32), Image.Resampling.NEAREST)) > 127
                    old_target = np.asarray(mask.convert("L").resize((28, 28), Image.Resampling.NEAREST)) > 127
            else: new_target, old_target = np.zeros((32, 32), bool), np.zeros((28, 28), bool)
            new_pixel_labels.extend(new_target.ravel().tolist()); new_pixel_scores.extend(new_raw[1].ravel().tolist())
            old_pixel_labels.extend(old_target.ravel().tolist()); old_pixel_scores.extend(old_raw[1].ravel().tolist())
            rows.append({"category": category, "image": relative, "actual_label": "missing" if missing else "normal",
                "v2": {"distance": new_raw[0], "global_distance": new_raw[2], **prediction},
                "baseline_v1_refit": {"distance": old_raw[0], "global_distance": old_raw[2], **old_response}})
            print("test", category, path.parent.name, path.name, new_raw[0], prediction["decision"], flush=True)
        subset = [row for row in rows if row["category"] == category]
        per_category[category] = {"v2": metric(subset, "v2"), "baseline_v1_refit": metric(subset, "baseline_v1_refit")}
        per_category[category]["v2"]["pixel_auroc_32x32"] = auroc(new_pixel_labels, new_pixel_scores)
        per_category[category]["baseline_v1_refit"]["pixel_auroc_28x28"] = auroc(old_pixel_labels, old_pixel_scores)
        write_json(output / "evaluation-partial.json", {"per_category": per_category, "rows": rows})
    aggregate = {key: metric(rows, key) for key in ("v2", "baseline_v1_refit")}
    for key in aggregate:
        aggregate[key]["macro_image_auroc"] = float(np.mean([per_category[category][key]["image_auroc"] for category in CATEGORIES]))
    report = {"protocol": "Preregistered normal-only fit/calibration; one untouched new official-test comparison",
        "categories": list(CATEGORIES), "fit_normal": 125, "calibration_normal": 30, "test_normal": 15, "test_missing": 58,
        "aggregate": aggregate, "per_category": per_category, "limitations": limitations,
        "comparison_warning": "v1 method was refit on the same new split; not the previous Bird checkpoint. Pooled raw AUROC is descriptive because per-category distance scales differ; macro AUROC is primary.",
        "training_and_evaluation_seconds": time.monotonic() - started, "rows": rows}
    write_json(output / "evaluation.json", report)
    # This is a post-evaluation release restriction, not an altered threshold or
    # a second test run. Preserve raw method decisions/metrics above verbatim.
    if aggregate["v2"]["missing_as_normal_candidate"] > 0 or aggregate["v2"]["macro_image_auroc"] < .7:
        manifest["decision_policy"] = "scores_only_validation_failed"
        manifest["validation_status"] = "failed_research_validation"
        manifest["limitations"].insert(0, "공개 테스트에서 누락 사진을 정상 후보로 오판했습니다. 이 버전은 실제 점수만 반환하며 모든 판단을 보류합니다.")
        write_json(output / "manifest.json", manifest)
        write_json(output / "release-policy.json", {"policy": manifest["decision_policy"],
            "chosen_after_evaluation": True, "thresholds_retuned": False, "test_rerun": False,
            "raw_missing_as_normal_candidate": aggregate["v2"]["missing_as_normal_candidate"],
            "note": "Raw model evaluation remains unchanged. Runtime decision is withheld because validation failed."})
    print(json.dumps({"aggregate": aggregate, "per_category": per_category}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()
