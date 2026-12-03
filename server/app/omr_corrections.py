"""Translate real predictor outputs into reviewed corrections; no built-in predictor.

Not enabled by default: target-specific training and held-out evaluation are still
required. Mapping an error is distinct from granting a normal-state approval.
"""
from .inference import Analysis, InvalidAnalysis
from .schemas import Issue


class MappedErrorAnalyzer:
    def __init__(self, predictor, bindings, model_version, data_version):
        if not model_version or not data_version: raise ValueError('Versioned predictor required')
        self.predictor, self.bindings = predictor, bindings
        self.model_version, self.data_version = model_version, data_version

    def analyze(self, image, step_id, steps):
        def result(status, reason, issues=None):
            return Analysis(source='model',status=status,step_id=step_id,reason=reason,
                            issues=issues or [],model_version=self.model_version,
                            data_version=self.data_version,approval_eligible=False)
        if step_id is None or step_id not in {s.id for s in steps}:
            return result('uncertain','확인할 작품 단계를 먼저 지정하세요.')
        # Predictor must inspect each NEW image. Prior passes are never cached here.
        prediction=self.predictor(image,step_id)
        if prediction.get('status')!='error':
            return result('uncertain','이 연결 경로는 정상 승인을 제공하지 않습니다. 추가 검증이 필요합니다.')
        key=(step_id,prediction.get('error_code'),prediction.get('part_instance_id'))
        binding=self.bindings.get(key)
        if not binding or not binding.get('reviewed'):
            return result('uncertain','검수된 부품·수정 안내 대응이 없습니다.')
        try:
            issue=Issue.model_validate({k:binding[k] for k in ('code','message','normal_image_url','correction_text','model_key','animation_key','part_ids')} | {'bbox':prediction['bbox']})
        except (ValueError,KeyError,TypeError) as exc: raise InvalidAnalysis('Invalid correction binding or model region') from exc
        if issue.part_ids != [prediction['part_instance_id']] or issue.code!=prediction['error_code']:
            raise InvalidAnalysis('Prediction and correction refer to different parts')
        return result('needs_correction','모델 출력에 연결된 검수된 수정 안내입니다.',[issue.model_dump()])
