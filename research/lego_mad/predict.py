"""Normal-only MAD-Real Bird research detector. Scores are distances, not calibrated probabilities."""
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.models import mobilenet_v3_small
from torchvision.transforms import functional as TF


class FeatureEncoder:
    def __init__(self, state):
        self.model = mobilenet_v3_small(weights=None).eval()
        self.model.load_state_dict(state)
        torch.set_num_threads(2)

    @torch.inference_mode()
    def encode(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        x = TF.to_tensor(image.resize((224, 224), Image.Resampling.BILINEAR))
        x = TF.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).unsqueeze(0)
        levels = []
        for i, layer in enumerate(self.model.features):
            x = layer(x)
            if i in (3, 8): levels.append(x)
        global_feature = F.normalize(x.mean((2, 3)), dim=1)
        spatial = torch.cat((levels[0], F.interpolate(levels[1], size=levels[0].shape[-2:], mode="bilinear", align_corners=False)), dim=1)
        patches = F.normalize(spatial.permute(0, 2, 3, 1).reshape(-1, spatial.shape[1]), dim=1)
        return patches, global_feature, tuple(spatial.shape[-2:])


class Predictor:
    def __init__(self, bundle_dir):
        root = Path(bundle_dir)
        self.meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.bundle = torch.load(root / self.meta["checkpoint"], map_location="cpu", weights_only=True)
        self.encoder = FeatureEncoder(self.bundle["backbone_state"])
        self.bank = self.bundle["patch_bank"]
        self.global_bank = self.bundle["global_bank"]

    @torch.inference_mode()
    def raw(self, image):
        patches, global_feature, shape = self.encoder.encode(image)
        # L2-normalized feature vectors: 1 - cosine similarity is a nonnegative anomaly distance.
        nearest = (1 - patches @ self.bank.T).min(dim=1).values.clamp_min(0)
        heatmap = nearest.reshape(shape).numpy()
        global_distance = float((1 - global_feature @ self.global_bank.T).min())
        distance = float(torch.quantile(nearest, .98))
        return distance, heatmap, global_distance

    def predict(self, image, expected_state_id=None):
        image = ImageOps.exif_transpose(image).convert("RGB")
        distance, heatmap, global_distance = self.raw(image)
        threshold = float(self.bundle["threshold"])
        bounded = float(np.clip(distance / max(2 * threshold, 1e-8), 0, 1))
        decision = "suspected_error" if bounded >= .60 else "normal_candidate" if bounded <= .40 else "uncertain"
        reason = "MAD-Real Bird 정상 실사진에서 학습한 특징 메모리와의 차이입니다. 점수는 보정된 확률이 아니며 부품 누락 유형을 확정하지 않습니다."
        if min(image.size) < 128 or np.asarray(image.resize((64, 64))).std() < 8 or global_distance > .65:
            decision = "uncertain"
            reason = "사진 품질 또는 연구 대상과의 특징 차이가 커 판단을 보류합니다. MAD Bird 외 작품은 지원하지 않습니다."
        regions = []
        if decision == "suspected_error":
            active = heatmap >= float(self.bundle["pixel_threshold"])
            # Largest predicted component only, never a ground-truth mask or canned box.
            seen = np.zeros(active.shape, bool); largest = []
            for yy, xx in zip(*np.where(active)):
                if seen[yy, xx]: continue
                component, todo = [], [(int(yy), int(xx))]; seen[yy, xx] = True
                while todo:
                    y, x = todo.pop(); component.append((y, x))
                    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < active.shape[0] and 0 <= nx < active.shape[1] and active[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True; todo.append((ny, nx))
                if len(component) > len(largest): largest = component
            if len(largest) >= 2:
                ys, xs = zip(*largest); h, w = active.shape
                regions.append({"x": min(xs) / w, "y": min(ys) / h, "width": (max(xs) - min(xs) + 1) / w, "height": (max(ys) - min(ys) + 1) / h})
        return {"predicted_label": "visual_anomaly_candidate" if bounded >= .5 else "normal_reference_match",
                "scores": [{"label": "visual_anomaly_score", "score": bounded}, {"label": "normal_similarity_score", "score": 1 - bounded}],
                "decision": decision, "reason": reason, "regions": regions}
