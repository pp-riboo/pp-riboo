"""Self-contained image predictor for the normal-photo research progress bundle.

This cannot identify incorrect folds, approve a step, or infer an exact stage ID.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms


def make_head() -> nn.Sequential:
    return nn.Sequential(nn.Linear(576, 64), nn.ReLU(), nn.Dropout(.15),
                         nn.Linear(64, 1), nn.Sigmoid())


def preprocess(image: Image.Image) -> torch.Tensor:
    image = ImageOps.pad(image.convert("RGB"), (224, 224), color=(0, 0, 0))
    return transforms.functional.normalize(transforms.functional.to_tensor(image),
                                          (.485, .456, .406), (.229, .224, .225))


class Predictor:
    def __init__(self, bundle_dir):
        root = Path(bundle_dir).resolve()
        self.manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("task_kind") != "relative_progress":
            raise ValueError("Not a relative-progress model bundle")
        checkpoint = (root / self.manifest["checkpoint"]).resolve()
        if not checkpoint.is_relative_to(root):
            raise ValueError("Checkpoint must remain inside its bundle")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != self.manifest["checkpoint_sha256"]:
            raise ValueError("Checkpoint SHA-256 mismatch")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.backbone = models.mobilenet_v3_small(weights=None)
        self.backbone.classifier = nn.Identity()
        self.backbone.load_state_dict(state["backbone"], strict=True)
        self.head = make_head()
        self.head.load_state_dict(state["head"], strict=True)
        self.mean, self.std = state["feature_mean"], state["feature_std"]
        if self.mean.shape != (1, 576) or self.std.shape != (1, 576):
            raise ValueError("Invalid feature normalization shape")
        if not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all() or not (self.std > 0).all():
            raise ValueError("Invalid feature normalization values")
        self.backbone.eval()
        self.head.eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> dict:
        if not isinstance(image, Image.Image) or min(image.size) <= 0:
            raise ValueError("Expected a readable, non-empty PIL image")
        features = self.backbone(preprocess(image).unsqueeze(0))
        progress = float(self.head((features - self.mean) / self.std).item())
        if not math.isfinite(progress) or not 0 <= progress <= 1:
            raise ValueError("Model returned invalid relative progress")
        return {"relative_progress": progress,
                "reason": "정상 접기 공개 예제 4종으로 학습한 연구용 상대 진행도입니다. "
                          "실제 단계 번호·올바른 접기·완료 승인·오류 위치를 판정하지 않습니다. "
                          "다른 작품과 촬영 환경에서의 신뢰도 구간은 검증되지 않았습니다."}
