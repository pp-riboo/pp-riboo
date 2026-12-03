"""Self-contained v3 research adapter: real features, no guide approval."""
from pathlib import Path
import hashlib
import json
import math
import torch
from torch import nn
from torchvision import models, transforms
from PIL import Image, ImageOps


def encoder():
    model = models.mobilenet_v3_small(weights=None)
    model.classifier = nn.Identity()
    return model


def transform(image, size=224):
    image = ImageOps.pad(image.convert("RGB"), (size, size), color=(0, 0, 0))
    return transforms.functional.normalize(transforms.functional.to_tensor(image),
                                          (.485, .456, .406), (.229, .224, .225))


def state_features(states):
    return torch.stack([(states == 8).float(), (states == 13).float(), (states == 18).float()], 1)


def linear_predict(features, linear):
    z = (features - linear["mean"]) / linear["std"]
    return z @ linear["weight"] + linear["bias"]


def box_coordinates(raw):
    # Model predicts cx,cy,w,h. The box denotes the entire assembly, never an error.
    center = raw[:2].clamp(0., 1.)
    size = raw[2:].clamp(.15, 1.) * 1.3
    low = (center - size / 2).clamp(0., 1.)
    high = (center + size / 2).clamp(0., 1.)
    return torch.cat([low, high])


def crop_image(image, box):
    w, h = image.size
    x1, y1, x2, y2 = box.tolist()
    return image.crop((max(0, int(x1*w)), max(0, int(y1*h)),
                       min(w, max(int(x1*w)+1, int(x2*w))),
                       min(h, max(int(y1*h)+1, int(y2*h)))))


def reference_features(features, states, bank, bank_states, participants=None, bank_participants=None):
    features = nn.functional.normalize(features, dim=1)
    bank = nn.functional.normalize(bank, dim=1)
    values = []
    for i, state in enumerate(states):
        mask = bank_states == state
        if participants is not None:
            mask = mask & (bank_participants != participants[i])
        selected = bank[mask]
        if len(selected) == 0:
            raise ValueError("No independent same-state normal reference")
        distances = (1 - selected @ features[i]).clamp(0, 2)
        nearest = distances.sort().values
        prototype = nn.functional.normalize(selected.mean(0), dim=0)
        values.append(torch.stack([nearest[:k].mean() for k in (1,5,10)] + [(1-prototype @ features[i]).clamp(0,2)]))
    return torch.stack(values)


class Predictor:
    def __init__(self, bundle_dir):
        torch.set_num_threads(2)
        root = Path(bundle_dir).resolve()
        self.manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        checkpoint = (root / self.manifest["checkpoint"]).resolve()
        if not checkpoint.is_relative_to(root):
            raise ValueError("Checkpoint escapes bundle")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != self.manifest["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        self.data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.encoder = encoder()
        self.encoder.load_state_dict(self.data["encoder"], strict=True)
        self.encoder.eval()

    @torch.inference_mode()
    def predict(self, image, expected_state_id=None):
        if str(expected_state_id) not in ["8", "18"]:
            raise ValueError("Supported expected states are 8 and 18")
        if not isinstance(image, Image.Image) or min(image.size) < 1:
            raise ValueError("Expected a nonempty PIL image")
        state = torch.tensor([int(expected_state_id)])
        kind = self.data["candidate_id"]
        base = self.encoder(transform(image, 384 if kind == "balanced_ridge384" else 224).unsqueeze(0))
        if kind == "normal_reference224":
            base = reference_features(base, state, self.data["normal_bank"], self.data["normal_bank_states"])
        elif kind == "predicted_crop224":
            raw_box = linear_predict(base, self.data["box_regressor"])[0]
            cropped = crop_image(image, box_coordinates(raw_box))
            base = self.encoder(transform(cropped).unsqueeze(0))
        values = torch.cat([base, state_features(state)], 1)
        raw = linear_predict(values, self.data["classifier"]).flatten()
        probability = torch.sigmoid(2 * raw / self.data["temperature"]).item()
        if not math.isfinite(probability):
            raise ValueError("Invalid model output")
        label = int(probability >= .5)
        confidence = probability if label else 1-probability
        if label == 0 and confidence >= self.data["normal_threshold"]:
            decision = "normal_candidate"
        elif label == 1 and confidence >= self.data["error_threshold"]:
            decision = "suspected_error"
        else:
            decision = "uncertain"
        reason = "참가자를 분리해 개선 학습한 IndustReal 연구 점수입니다. 기존 시험셋 재사용 비교이며 새 실사용 검증이나 조립 승인이 아닙니다. 오류 부품 위치와 수정 방법은 제공하지 않습니다."
        if self.manifest.get("release_policy") == "scores_only_failed_comparison":
            decision = "uncertain"
            reason = self.manifest["release_reason"]
        return {"predicted_label": ["normal", "assembly_error"][label],
                "scores": [{"label":"normal","score":1-probability}, {"label":"assembly_error","score":probability}],
                "decision": decision, "reason": reason,
                "regions": [], "can_advance": False, "expected_state_id": str(expected_state_id)}
