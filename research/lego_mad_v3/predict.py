"""Label-free foreground and normal-view matching research adapter.

Scores are measured feature distances, never an assembly approval or a fake AI
answer. The release intentionally keeps every decision uncertain.
"""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision.models import resnet18
from torchvision.transforms import functional as TF

METHODS = ("center_memory", "foreground_memory", "foreground_bidirectional")


class FeatureEncoder:
    def __init__(self, state):
        torch.set_num_threads(2)
        self.model = resnet18(weights=None).eval()
        self.model.load_state_dict(state)
        self.model.requires_grad_(False)

    @torch.inference_mode()
    def encode(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        tensor = TF.to_tensor(image.resize((256, 256), Image.Resampling.BILINEAR))
        tensor = TF.normalize(tensor, [.485, .456, .406], [.229, .224, .225]).unsqueeze(0)
        model = self.model
        value = model.maxpool(model.relu(model.bn1(model.conv1(tensor))))
        layer2 = model.layer2(model.layer1(value)); layer3 = model.layer3(layer2)
        global_ = F.normalize(model.layer4(layer3).mean((2, 3)), dim=1)
        spatial = torch.cat((F.avg_pool2d(layer2, 3, 1, 1),
            F.interpolate(F.avg_pool2d(layer3, 3, 1, 1), size=layer2.shape[-2:], mode="bilinear", align_corners=False)), dim=1)
        patches = F.normalize(spatial.permute(0, 2, 3, 1).reshape(-1, spatial.shape[1]), dim=1)
        return patches, global_, tuple(spatial.shape[-2:])


def otsu(values):
    histogram, edges = np.histogram(values, bins=64)
    probability = histogram.astype(float) / max(1, histogram.sum())
    centers = (edges[:-1] + edges[1:]) / 2
    cumulative = probability.cumsum(); means = (probability * centers).cumsum()
    separation = (means[-1] * cumulative - means) ** 2 / np.maximum(cumulative * (1 - cumulative), 1e-10)
    return float(centers[int(np.argmax(separation))])


@torch.inference_mode()
def foreground(patches, shape):
    """Per-image semantic saliency only. No labels, error masks or learned crop boxes."""
    height, width = shape
    yy, xx = np.mgrid[:height, :width]
    border = (yy < 3) | (xx < 3) | (yy >= height - 3) | (xx >= width - 3)
    saliency = (1 - patches @ patches[torch.from_numpy(border.ravel())].T).min(1).values.clamp_min(0).reshape(shape).numpy()
    interior = ~border
    active = (saliency > otsu(saliency[interior])) & interior
    seen = np.zeros(shape, bool); components = []
    for y, x in zip(*np.where(active)):
        if seen[y, x]: continue
        component, pending = [], [(int(y), int(x))]; seen[y, x] = True
        while pending:
            y, x = pending.pop(); component.append((y, x))
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < height and 0 <= nx < width and active[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True; pending.append((ny, nx))
        coords = np.asarray(component)
        distance = np.linalg.norm((coords.mean(0) - np.array([height / 2, width / 2])) / np.array([height, width]))
        components.append((len(component) * (1 - .7 * distance), component))
    mask = np.zeros(shape, bool)
    if components:
        for y, x in max(components, key=lambda pair: pair[0])[1]: mask[y, x] = True
    fallback = not .02 <= mask.mean() <= .65
    if fallback:
        mask = (yy >= int(.15 * height)) & (yy < int(.85 * height)) & (xx >= int(.15 * width)) & (xx < int(.85 * width))
    return mask, saliency, fallback


def central_crop(image):
    width, height = image.size
    return image.crop((int(.15 * width), int(.15 * height), int(.85 * width), int(.85 * height)))


@torch.inference_mode()
def extract_views(encoder, image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    full, full_global, shape = encoder.encode(image)
    mask, _, fallback = foreground(full, shape)
    ys, xs = np.where(mask); h, w = shape
    left, top, right, bottom = min(xs) / w, min(ys) / h, (max(xs) + 1) / w, (max(ys) + 1) / h
    padx, pady = (right - left) * .15, (bottom - top) * .15
    box = [max(0., left - padx), max(0., top - pady), min(1., right + padx), min(1., bottom + pady)]
    if fallback: box = [.15, .15, .85, .85]
    width, height = image.size
    crop = image.crop((int(box[0] * width), int(box[1] * height), max(int(box[2] * width), int(box[0] * width) + 1), max(int(box[3] * height), int(box[1] * height) + 1)))
    center, center_global, _ = encoder.encode(central_crop(image))
    cropped, cropped_global, cropped_shape = encoder.encode(crop)
    cropped_mask, _, cropped_fallback = foreground(cropped, cropped_shape)
    selected = cropped[torch.from_numpy(cropped_mask.ravel())]
    if len(selected) > 256:
        selected = selected[torch.linspace(0, len(selected) - 1, 256).round().long()]
    return {"full": full, "full_global": full_global, "center": center, "center_global": center_global, "foreground": selected,
            "global": cropped_global, "box": box, "foreground_fraction": float(mask.mean()),
            "fallback": fallback, "cropped_fallback": cropped_fallback}


def tail_mean(distances):
    count = max(1, int(np.ceil(len(distances) * .05)))
    return float(torch.topk(distances, count).values.mean())


@torch.inference_mode()
def scores_for_views(views, fitted):
    center = (1 - views["center"] @ fitted["center_bank"].T).min(1).values.clamp_min(0)
    local = (1 - views["foreground"] @ fitted["foreground_bank"].T).min(1).values.clamp_min(0)
    ids = torch.topk((views["global"] @ fitted["reference_globals"].T)[0], min(3, len(fitted["references"]))).indices.tolist()
    reference_scores = []
    for index in ids:
        distances = (1 - views["foreground"] @ fitted["references"][index].T).clamp_min(0)
        reference_scores.append(max(tail_mean(distances.min(1).values), tail_mean(distances.min(0).values)))
    return {"center_memory": tail_mean(center), "foreground_memory": tail_mean(local),
            "foreground_bidirectional": min(reference_scores)}, ids


class Predictor:
    def __init__(self, bundle_dir):
        root = Path(bundle_dir)
        self.manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.bundle = torch.load(root / self.manifest["checkpoint"], map_location="cpu", weights_only=True)
        self.encoder = FeatureEncoder(self.bundle["backbone_state"])

    def predict(self, image, expected_state_id=None):
        if expected_state_id not in self.bundle["categories"]:
            raise ValueError("지원하는 레고 종류를 명시해야 합니다. 자동 제품 인식이 아닙니다.")
        fitted = self.bundle["categories"][expected_state_id]
        views = extract_views(self.encoder, image)
        distances, _ = scores_for_views(views, fitted)
        threshold = fitted["thresholds"]["foreground_bidirectional"]
        score = float(np.clip(distances["foreground_bidirectional"] / max(2 * threshold, 1e-8), 0, 1))
        return {"predicted_label": "reference_difference_score_only", "decision": "uncertain",
            "scores": [{"label": "normal_reference_difference", "score": score}, {"label": "normal_reference_similarity", "score": 1 - score}],
            "reason": "실제 정상 사진에서 학습한 전경·시점별 특징과 양방향 차이를 계산했습니다. 공개 자료 연구 점수이며 오류 확률·누락 부품·조립 정상 여부를 확정하지 않습니다. 실제 촬영 독립 검증 전까지 판단을 보류합니다.",
            "regions": []}
