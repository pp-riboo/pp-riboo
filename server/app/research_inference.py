"""Trusted, local research models; deliberately outside guide approval state.

Only our allowlisted adapters may execute. No paths or Python module names come
from a request or a model manifest. Weights are checked before first inference.
"""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from io import BytesIO
import json
from pathlib import Path
import sys
from threading import Lock

from PIL import Image


PROJECT = Path(__file__).resolve().parents[2]
ADAPTERS = {
    "industreal-errors-v1": ("assembly_errors", "results"),
    "lego-mad-v1": ("lego_mad", "results"),
    "lego-mad-v2": ("lego_mad_v2", "results"),
    "industreal-errors-v2": ("assembly_errors_v2", "results"),
    "industreal-errors-v3": ("assembly_errors_v3", "results"),
    "lego-mad-v3": ("lego_mad_v3", "results"),
}


class ResearchUnavailable(RuntimeError):
    pass


class ResearchRegistry:
    adapters = ADAPTERS

    def __init__(self, enabled=False, project=PROJECT, experimental_omr=False):
        self.adapters = dict(type(self).adapters)
        if experimental_omr:
            self.adapters['lego-omr-v27-experimental'] = ('omr_error_v27','results')
            self.adapters['lego-local-v28-experimental'] = ('pair_local_v28','results')
            self.adapters['lego-multiview-v29-experimental'] = ('multiview_v29','results')
        self.enabled = enabled
        self.project = Path(project)
        self._models = {}
        self._signatures = {}
        self._lock = Lock()

    def _manifest(self, model_id):
        if model_id not in self.adapters:
            raise KeyError(model_id)
        area, directory = self.adapters[model_id]
        bundle = self.project / "research" / area / directory
        path = bundle / "manifest.json"
        if not path.is_file():
            raise ResearchUnavailable("학습 완료된 모델 묶음이 없습니다.")
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            required = ("id", "title", "domain", "model_version", "data_version", "license", "checkpoint", "checkpoint_sha256", "limitations")
            if not all(key in record for key in required) or record["id"] != model_id:
                raise ValueError("Invalid manifest")
            if not isinstance(record["limitations"], list):
                raise ValueError("Invalid limitations")
            digest = record["checkpoint_sha256"]
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("Invalid checkpoint digest")
            checkpoint = (bundle / record["checkpoint"]).resolve()
            if not checkpoint.is_relative_to(bundle.resolve()) or not checkpoint.is_file():
                raise ValueError("Checkpoint missing or outside bundle")
            return bundle, record, checkpoint
        except (ValueError, TypeError, OSError) as exc:
            raise ResearchUnavailable("모델 메타데이터 또는 체크포인트가 올바르지 않습니다.") from exc

    def list_models(self):
        if not self.enabled:
            return []
        results = []
        for model_id in self.adapters:
            try:
                _, m, _ = self._manifest(model_id)
                results.append({key: m[key] for key in ("id", "title", "domain", "model_version", "data_version", "license", "limitations")} | {
                    "expected_state_ids": m.get("expected_state_ids", []),
                    "context_label": m.get("context_label", "기대 단계"),
                    "can_advance": False,
                    "evaluation_scope": "public_dataset_research_only",
                })
            except ResearchUnavailable:
                continue
        return results

    def _load_predictor(self, model_id, bundle, manifest, checkpoint):
        """Call while holding _lock. Manifest changes invalidate cached weights."""
        signature = sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        if self._signatures.get(model_id) != signature:
            self._models.pop(model_id, None)
        if model_id not in self._models:
            actual = sha256(checkpoint.read_bytes()).hexdigest()
            if actual != manifest["checkpoint_sha256"]:
                raise ResearchUnavailable("모델 체크포인트 SHA-256 검증에 실패했습니다.")
            area, _ = self.adapters[model_id]
            module_path = self.project / "research" / area / "predict.py"
            spec = spec_from_file_location("yaneodo_" + area + "_predict", module_path)
            module = module_from_spec(spec)
            try:
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
                self._models[model_id] = module.Predictor(bundle)
                self._signatures[model_id] = signature
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                raise ResearchUnavailable("연구 모델 로딩 실패: 의존성과 모델 파일을 확인하세요.") from exc
        return self._models[model_id]

    def predict(self, model_id, raw, declared_domain, expected_state_id):
        if not self.enabled:
            raise ResearchUnavailable("연구 모델은 비활성화되어 있습니다. ENABLE_RESEARCH_MODELS=true로 실행하세요.")
        bundle, manifest, checkpoint = self._manifest(model_id)
        if declared_domain != manifest["domain"]:
            raise ValueError("선택한 모델의 대상 영역과 declared_domain이 다릅니다.")
        states = manifest.get("expected_state_ids", [])
        if states and expected_state_id not in states:
            raise ValueError("이 모델에는 목록의 expected_state_id가 필요합니다. context_label에 표시된 단계 또는 대상 종류를 선택하세요.")
        if not states and expected_state_id:
            raise ValueError("이 모델은 expected_state_id를 사용하지 않습니다.")
        with self._lock:
            predictor = self._load_predictor(model_id, bundle, manifest, checkpoint)
            with Image.open(BytesIO(raw)) as image:
                prediction = predictor.predict(image.convert("RGB"), expected_state_id=expected_state_id)
        # The model never controls approval, source, scope, versions or upload IDs.
        return {key: prediction[key] for key in ("predicted_label", "scores", "decision", "reason")} | {
            "regions": prediction.get("regions", []),
            "source": "model", "model_id": model_id,
            "model_version": manifest["model_version"], "data_version": manifest["data_version"],
            "domain": manifest["domain"], "expected_state_id": expected_state_id,
            "can_advance": False, "evaluation_scope": "public_dataset_research_only",
            "limitations": manifest["limitations"],
            "preview_model_key": "candidate-21340" if (model_id,expected_state_id) in {("lego-omr-v27-experimental","OMR21340-render-p3"),("lego-local-v28-experimental","OMR21340-manual-book2"),("lego-multiview-v29-experimental","OMR21340-manual-book2")} else None,
            "correction_ready": False,
            "coordinate_system": "normalized_top_left_after_exif_orientation",
        }
