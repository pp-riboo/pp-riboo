"""Train a real, tiny progress pilot; never an error/approval model.

Fixed design split and protocol are persisted before any fitted statistics.
CPU only, two threads, local pretrained weights, no network or synthetic images.
"""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import random
import time
from pathlib import Path
import torch
from PIL import Image
from torch import nn
from torchvision import models

ROOT = Path(__file__).resolve().parent
SEED = 20261127
EPOCHS = 120


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_dataset(data):
    groups = data["groups"]
    if set(groups) != {"train", "val", "test"} or not all(groups.values()):
        raise ValueError("Need nonempty train/val/test design groups")
    members = [s for designs in groups.values() for s in designs]
    if len(members) != len(set(members)):
        raise ValueError("Design leakage across splits")
    assignments = {d: s for s, designs in groups.items() for d in designs}
    hashes, ids = {}, set()
    for r in data["records"]:
        if assignments.get(r["design_id"]) != r["split"]:
            raise ValueError("Record split disagrees with design group")
        if r["image_id"] in ids:
            raise ValueError("Repeated image ID")
        ids.add(r["image_id"])
        previous = hashes.setdefault(r["sha256"], r["split"])
        if previous != r["split"]:
            raise ValueError("Exact image leakage across splits")
        if r["label_scope"] != "normal_demonstration_relative_progress_only":
            raise ValueError("Unexpected label scope")
        if r["state_count"] < 2 or not 0 <= r["step_index"] < r["state_count"]:
            raise ValueError("Invalid state index")
        if abs(r["relative_progress"] - r["step_index"] / (r["state_count"] - 1)) > 1e-9:
            raise ValueError("Progress target differs from ordered-state definition")
        path = (ROOT / r["path"]).resolve()
        if not path.is_relative_to(ROOT / "public-source"):
            raise ValueError("Image outside public-source directory")
        if not path.is_file() or digest(path) != r["sha256"]:
            raise ValueError("Missing or modified real source image")
    for design in members:
        records = [r for r in data["records"] if r["design_id"] == design]
        if not records or sorted(r["step_index"] for r in records) != list(range(records[0]["state_count"])):
            raise ValueError("Incomplete ordered design")


def load_predictor_module():
    spec = importlib.util.spec_from_file_location("origamitrace_predictor", ROOT / "predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    dataset_path = ROOT / "dataset.json"
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    validate_dataset(data)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    if (out / "metrics.json").exists():
        raise ValueError("This frozen pilot test has already been evaluated; do not overwrite or tune it")
    weights_path = ROOT.parent / "torch-cache/checkpoints/mobilenet_v3_small-047dcff4.pth"
    old_path = ROOT.parent / "results/progress-baseline/research-progress-mobilenetv3.pt"
    protocol = {"seed": SEED, "epochs": EPOCHS, "groups": data["groups"],
                "dataset_sha256": digest(dataset_path),
                "pretrained_weights_sha256": digest(weights_path),
                "frozen_pureland_checkpoint_sha256": digest(old_path),
                "selection": "lowest validation design MAE; test evaluated once after selection",
                "head": "576->64 ReLU dropout0.15 ->1 sigmoid", "optimizer": "AdamW lr0.002 weight_decay0.04",
                "loss": "MSE with equal total weight for each training design",
                "baselines": ["training-design-balanced mean progress", "existing frozen PurelandFold model"],
                "test_scope": "one never-fitted OrigamiTrace design; no broad generalization estimate"}
    protocol_path = out / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Protocol changed after it was frozen")
    dump(protocol_path, protocol)
    module = load_predictor_module()
    backbone = models.mobilenet_v3_small(weights=None)
    backbone.load_state_dict(torch.load(weights_path, weights_only=True, map_location="cpu"), strict=True)
    backbone.classifier = nn.Identity()
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    records = data["records"]
    features = []
    with torch.inference_mode():
        for first in range(0, len(records), 16):
            batch = []
            for record in records[first:first+16]:
                with Image.open(ROOT / record["path"]) as image:
                    batch.append(module.preprocess(image))
            features.append(backbone(torch.stack(batch)))
            print(f"real photo features {min(first+16,len(records))}/{len(records)}", flush=True)
    raw = torch.cat(features).clone()
    y = torch.tensor([[r["relative_progress"]] for r in records], dtype=torch.float32)
    indices = {s: torch.tensor([i for i, r in enumerate(records) if r["split"] == s]) for s in data["groups"]}
    mean = raw[indices["train"]].mean(0, keepdim=True)
    std = raw[indices["train"]].std(0, keepdim=True).clamp_min(.05)
    x = (raw - mean) / std
    counts = {d: sum(r["design_id"] == d for r in records) for d in data["groups"]["train"]}
    train_ix = indices["train"]
    sample_weights = torch.tensor([[1 / counts[records[i]["design_id"]]] for i in train_ix.tolist()])
    sample_weights /= sample_weights.sum()
    head = module.make_head()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.002, weight_decay=.04)
    history, best_mae, best_state, best_epoch = [], float("inf"), None, None
    for epoch in range(1, EPOCHS + 1):
        head.train()
        optimizer.zero_grad()
        loss = ((head(x[train_ix]) - y[train_ix]).square() * sample_weights).sum()
        loss.backward()
        optimizer.step()
        head.eval()
        with torch.inference_mode():
            val_mae = (head(x[indices["val"]]) - y[indices["val"]]).abs().mean().item()
            train_mae = (head(x[train_ix]) - y[train_ix]).abs().mean().item()
        history.append({"epoch": epoch, "train_mae": train_mae, "val_mae": val_mae})
        if val_mae < best_mae:
            best_mae, best_state, best_epoch = val_mae, copy.deepcopy(head.state_dict()), epoch
        if epoch == 1 or epoch % 20 == 0:
            print(f"epoch {epoch}: train MAE={train_mae:.4f}, val MAE={val_mae:.4f}", flush=True)
    head.load_state_dict(best_state)
    head.eval()
    # This is the first test inference after validation-only model selection.
    with torch.inference_mode():
        prediction = head(x).flatten()
    constant = sum(y[[i for i, r in enumerate(records) if r["design_id"] == d]].mean().item() for d in counts) / len(counts)
    metrics = {}
    for split, ix in indices.items():
        truth = y[ix].flatten()
        pred = prediction[ix]
        metrics[split] = {"photo_count": len(ix), "design_count": len(data["groups"][split]),
                          "mae": (pred - truth).abs().mean().item(),
                          "rmse": (pred - truth).square().mean().sqrt().item(),
                          "constant_baseline_mae": (truth - constant).abs().mean().item()}
    old = torch.load(old_path, map_location="cpu", weights_only=True)
    if old["backbone"].keys() != backbone.state_dict().keys() or any(not torch.equal(v, old["backbone"][k]) for k,v in backbone.state_dict().items()):
        raise ValueError("Baseline backbone differs; sharing extracted features would be invalid")
    old_head = module.make_head()
    old_head.load_state_dict(old["head"], strict=True)
    old_head.eval()
    test_ix = indices["test"]
    with torch.inference_mode():
        baseline = old_head((raw[test_ix] - old["feature_mean"]) / old["feature_std"]).flatten()
    metrics["test"]["frozen_pureland_model_mae"] = (baseline - y[test_ix].flatten()).abs().mean().item()
    limitations = ["공개 축소 사진 107장·4작품만 사용했으며 최종 평가 작품은 1종입니다.",
                   "고양이·용으로 학습하고 학으로 검증하며 투구로 평가했습니다. 작품과 난이도 분포가 다릅니다.",
                   "정상 접기 상태만 있으며 실제 오류 사진·오류 위치·수정 방법·승인 정답은 없습니다.",
                   "상대 진행도는 정확한 단계 번호·올바른 접기·완료 승인·보정된 신뢰도가 아닙니다.",
                   "작품별 통제된 시연 1회이며 위치 표시 스티커와 배경에 의존할 수 있습니다.",
                   "Pureland 비교는 같은 새 평가 사진을 사용했지만 학습 자료가 다르고 작품 개념의 중복을 배제하지 못했습니다.",
                   "Android 카메라·어린이·숨은 종이층·손 가림·실사용 환경에서의 성능은 검증하지 않았습니다.",
                   "Dataverse 전체 7,221장 원본은 내려받지 않았고 방명록 개인정보도 제출하지 않았습니다."]
    report = {"task": "relative_progress_normal_photos", "release_status": "research_only_not_for_approval",
              "dataset": data["dataset"], "source_license": data["license"], "image_count": len(records),
              "groups": data["groups"], "metrics": metrics, "selected_epoch": best_epoch, "epochs": EPOCHS,
              "seed": SEED, "cpu_threads": 2, "elapsed_seconds": time.monotonic() - started,
              "versions": {"torch": str(torch.__version__)}, "limitations": limitations,
              "test_evaluation_count": 1, "protocol_sha256": digest(protocol_path),
              "data_sha256": digest(dataset_path), "constant_progress": constant}
    checkpoint = out / "research-progress-mobilenetv3.pt"
    torch.save({"backbone": backbone.state_dict(), "head": best_state, "feature_mean": mean,
                "feature_std": std, "metadata": report}, checkpoint)
    dump(out / "history.json", history)
    dump(out / "test-predictions.json", [{"image_id": records[i]["image_id"], "design_id": records[i]["design_id"],
                                         "sha256": records[i]["sha256"], "truth": y[i].item(),
                                         "prediction": prediction[i].item(), "frozen_pureland_prediction": baseline[j].item()}
                                        for j, i in enumerate(test_ix.tolist())])
    dump(out / "metrics.json", report)
    dump(out / "manifest.json", {"id": "origamitrace-progress-v1", "domain": "origamitrace_normal_folding",
                                  "input_type": "image", "task_kind": "relative_progress",
                                  "title": "OrigamiTrace 공개 예제 정상 접기 진행도 연구 모델",
                                  "model_version": "origamitrace-public-preview-mobilenetv3-v1",
                                  "data_version": "origamitrace-public-" + data["source_commit"][:12],
                                  "license": "CC-BY-SA-4.0", "license_url": data["license_url"],
                                  "attribution": data["attribution"], "source": data["source"],
                                  "checkpoint": checkpoint.name, "checkpoint_sha256": digest(checkpoint),
                                  "predictor": "../predict.py", "release_status": "research_only_not_for_approval",
                                  "limitations": limitations, "metrics": metrics,
                                  "changes": "Normal demonstration progress labels derived from state order; regression head trained."})
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
