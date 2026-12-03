"""MAD-Real multi-category normal-memory research detector, not an assembly approver.

The frozen ResNet18 weights are ImageNet-pretrained; the fitted component is a
representative memory of new real normal LEGO photos. No invented defects.
"""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.models import resnet18
from torchvision.transforms import functional as TF


class FeatureEncoder:
    def __init__(self, state):
        torch.set_num_threads(2)
        self.model = resnet18(weights=None).eval()
        self.model.load_state_dict(state)
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def encode(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        x = TF.to_tensor(image.resize((256, 256), Image.Resampling.BILINEAR))
        x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).unsqueeze(0)
        model = self.model
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        x = model.layer1(x)
        layer2 = model.layer2(x)
        layer3 = model.layer3(layer2)
        global_feature = F.normalize(model.layer4(layer3).mean((2, 3)), dim=1)
        local2 = F.avg_pool2d(layer2, 3, 1, 1)
        local3 = F.interpolate(F.avg_pool2d(layer3, 3, 1, 1), size=layer2.shape[-2:], mode="bilinear", align_corners=False)
        spatial = torch.cat((local2, local3), dim=1)
        patches = F.normalize(spatial.permute(0, 2, 3, 1).reshape(-1, spatial.shape[1]), dim=1)
        return patches, global_feature, tuple(spatial.shape[-2:])


def largest_region(heatmap, threshold):
    active = heatmap >= threshold
    seen = np.zeros(active.shape, bool); largest = []
    for yy, xx in zip(*np.where(active)):
        if seen[yy, xx]: continue
        component, pending = [], [(int(yy), int(xx))]; seen[yy, xx] = True
        while pending:
            y, x = pending.pop(); component.append((y, x))
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < active.shape[0] and 0 <= nx < active.shape[1] and active[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True; pending.append((ny, nx))
        if len(component) > len(largest): largest = component
    if len(largest) < 2: return []
    ys, xs = zip(*largest); height, width = active.shape
    return [{"x": min(xs) / width, "y": min(ys) / height,
             "width": (max(xs) - min(xs) + 1) / width, "height": (max(ys) - min(ys) + 1) / height}]


class Predictor:
    def __init__(self, bundle_dir):
        root = Path(bundle_dir)
        self.meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.bundle = torch.load(root / self.meta["checkpoint"], map_location="cpu", weights_only=True)
        self.encoder = FeatureEncoder(self.bundle["backbone_state"])

    @torch.inference_mode()
    def raw(self, image, expected_state_id):
        if expected_state_id not in self.bundle["categories"]:
            raise ValueError("A supported LEGO category is required; this is not automatic product recognition.")
        fitted = self.bundle["categories"][expected_state_id]
        patches, global_feature, shape = self.encoder.encode(image)
        distances = (1 - patches @ fitted["patch_bank"].T).min(dim=1).values.clamp_min(0)
        distance = float(torch.quantile(distances, .99))
        global_distance = float((1 - global_feature @ fitted["global_bank"].T).min().clamp_min(0))
        return distance, distances.reshape(shape).numpy(), global_distance

    def prediction_from_raw(self, image, expected_state_id, raw):
        image = ImageOps.exif_transpose(image).convert("RGB")
        distance, heatmap, global_distance = raw
        fitted = self.bundle["categories"][expected_state_id]
        bounded = float(np.clip(distance / max(2 * float(fitted["threshold"]), 1e-8), 0, 1))
        decision = "suspected_error" if bounded >= .6 else "normal_candidate" if bounded <= .4 else "uncertain"
        reason = f"MAD-Real {expected_state_id} 정상 실사진으로 학습한 ResNet18 특징 메모리와의 차이입니다. 점수는 오류 확률이 아니며 부품 누락을 확정하지 않습니다."
        if min(image.size) < 128 or np.asarray(image.resize((64, 64))).std() < 8 or global_distance > .65:
            decision = "uncertain"
            reason = "사진 품질 또는 연구 대상과의 특징 차이가 커 판단을 보류합니다. 지정한 MAD 레고 종류 외의 조립품은 지원하지 않습니다."
        if self.meta.get("decision_policy") == "scores_only_validation_failed":
            decision = "uncertain"
            reason = "실제 학습 모델의 거리 점수입니다. 공개 테스트 검증에서 부품 누락 사진을 정상 후보로 오판한 사례가 있어 이 버전은 점수만 제공하고 판단을 보류합니다. 조립 상태 승인이나 수정 위치 안내에 사용하지 않습니다."
        regions = largest_region(heatmap, float(fitted["pixel_threshold"])) if decision == "suspected_error" else []
        label = "visual_anomaly_score_only" if self.meta.get("decision_policy") == "scores_only_validation_failed" else "visual_anomaly_candidate" if bounded >= .5 else "normal_reference_match"
        return {"predicted_label": label,
                "scores": [{"label": "visual_anomaly_score", "score": bounded}, {"label": "normal_similarity_score", "score": 1 - bounded}],
                "decision": decision, "reason": reason, "regions": regions}

    def predict(self, image, expected_state_id=None):
        return self.prediction_from_raw(image, expected_state_id, self.raw(image, expected_state_id))
