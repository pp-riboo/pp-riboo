"""Fit a normal-only patch memory bank; evaluate untouched official MAD-Real test images.

No gradient fine-tuning or fabricated defects. The fitted normal bank is the learned component.
Author views share objects; this is a public benchmark experiment, not session-independent product validation.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import torch
from PIL import Image
from predict import FeatureEncoder, Predictor

ROOT = Path(__file__).resolve().parent


def auroc(labels, scores):
    labels, scores = np.asarray(labels, bool), np.asarray(scores, float)
    pos, neg = scores[labels], scores[~labels]
    if not len(pos) or not len(neg): return None
    # Sorted negatives make pairwise ranking exact without a quadratic pixel matrix.
    neg = np.sort(neg)
    left, right = np.searchsorted(neg, pos, side="left"), np.searchsorted(neg, pos, side="right")
    return float(np.mean((left + .5 * (right - left)) / len(neg)))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--category", default="Bird")
    args = parser.parse_args(); data = ROOT / "real" / "MAD-Real" / args.category
    output = ROOT / "results"; output.mkdir(exist_ok=True)
    files = sorted((p for p in (data / "train" / "good").iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")), key=lambda p: int(p.stem))
    if len(files) < 20: raise RuntimeError("Need the complete normal training subset")
    # Contiguous filename block, not a random adjacent-frame split. Acquisition sessions are unavailable.
    calibration = files[-10:]; training = files[:-10]
    weight_path = ROOT.parent / "torch-cache" / "hub" / "checkpoints" / "mobilenet_v3_small-047dcff4.pth"
    if not weight_path.exists():
        weight_path = next((ROOT.parent / "torch-cache").rglob("mobilenet_v3_small-047dcff4.pth"))
    state = torch.load(weight_path, map_location="cpu", weights_only=True)
    encoder = FeatureEncoder(state)
    patches, globals_ = [], []
    for i, path in enumerate(training):
        with Image.open(path) as image: local, global_, _ = encoder.encode(image)
        patches.append(local[::3]); globals_.append(global_)
        print("fit", i + 1, len(training), path.name, flush=True)
    bank = torch.cat(patches); generator = torch.Generator().manual_seed(20261127)
    if len(bank) > 6000: bank = bank[torch.randperm(len(bank), generator=generator)[:6000]]
    bundle = {"backbone_state": state, "patch_bank": bank, "global_bank": torch.cat(globals_), "threshold": 1.0, "pixel_threshold": 1.0}
    checkpoint = output / "normal-bank.pt"; torch.save(bundle, checkpoint)
    limitations = [
        "MAD-Real Bird 한 종류의 완성 상태만 지원하는 연구 모델입니다. 초기 작품 선정이 아닙니다.",
        "정상 이미지 특징 메모리 학습이며 오류 유형 분류기 또는 단계 인식기가 아닙니다.",
        "점수는 보정된 오류 확률이 아닙니다. 조립 승인과 재검증에 사용하지 않습니다.",
        "공식 train/test를 유지했지만 실물 개체·촬영 세션 ID가 없어 독립 실물 일반화는 검증하지 못했습니다.",
        "누락 위치는 거친 특징 차이 영역입니다. 부품 ID·3D 이동·수정 방법을 추론하지 않습니다.",
        "CC BY-NC-SA 4.0 연구용 자료입니다. 저자는 실사진의 배경·조명·저작권 이슈를 별도로 언급합니다.",
    ]
    manifest = {"id": "lego-mad-v1", "title": "실제 레고 부품 누락 연구 · MAD Bird", "domain": "lego_mad_bird_real", "model_version": "mobilenetv3-normal-patchbank-v1", "data_version": "MAD-Real-Bird-official-2023", "license": "CC-BY-NC-SA-4.0 (MAD data); pretrained backbone torchvision terms", "checkpoint": checkpoint.name, "checkpoint_sha256": "pending", "limitations": limitations, "can_advance": False, "expected_state_ids": []}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    predictor = Predictor(output); calibration_scores, calibration_pixels = [], []
    for path in calibration:
        with Image.open(path) as image: score, heatmap, _ = predictor.raw(image)
        calibration_scores.append(score); calibration_pixels.extend(heatmap.ravel().tolist())
    bundle["threshold"] = float(np.quantile(calibration_scores, .95))
    bundle["pixel_threshold"] = float(np.quantile(calibration_pixels, .995))
    torch.save(bundle, checkpoint)
    manifest["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    predictor = Predictor(output)
    tests = sorted((data / "test" / "good").glob("*.jpg")) + sorted((data / "test" / "Missing").glob("*.jpg"))
    rows, pixel_labels, pixel_scores = [], [], []
    for path in tests:
        label = path.parent.name == "Missing"
        with Image.open(path) as image:
            score, heatmap, _ = predictor.raw(image); response = predictor.predict(image)
        if label:
            mask_path = data / "ground_truth" / "Missing" / (path.stem + ".png")
            with Image.open(mask_path) as mask: target = np.asarray(mask.convert("L").resize((28, 28), Image.Resampling.NEAREST)) > 127
        else: target = np.zeros((28, 28), bool)
        pixel_labels.extend(target.ravel().tolist()); pixel_scores.extend(heatmap.ravel().tolist())
        rows.append({"image": str(path.relative_to(ROOT)), "actual_label": "missing" if label else "normal", "distance": score, "prediction": response})
        print("test", path.parent.name, path.name, score, response["decision"], flush=True)
    labels = [r["actual_label"] == "missing" for r in rows]; scores = [r["distance"] for r in rows]
    report = {"protocol": "normal-only frozen ImageNet MobileNetV3 patch-memory fit; untouched official test", "training_normal": len(training), "calibration_normal": len(calibration), "test_normal": sum(not x for x in labels), "test_missing": sum(labels), "image_auroc": auroc(labels, scores), "pixel_auroc_28x28": auroc(pixel_labels, pixel_scores), "threshold_from_normal_calibration": bundle["threshold"], "pixel_threshold_from_normal_calibration": bundle["pixel_threshold"], "missing_as_normal_candidate": sum(r["actual_label"] == "missing" and r["prediction"]["decision"] == "normal_candidate" for r in rows), "unknown_rate": sum(r["prediction"]["decision"] == "uncertain" for r in rows) / len(rows), "limitations": limitations, "rows": rows}
    (output / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    split = {"fit": [str(p.relative_to(ROOT)) for p in training], "calibration": [str(p.relative_to(ROOT)) for p in calibration], "test": [str(p.relative_to(ROOT)) for p in tests], "grouping_warning": "No physical-instance/capture-session IDs in archive; never claim independent session or unseen toy validation."}
    (output / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "limitations")}, indent=2), flush=True)


if __name__ == "__main__": main()
