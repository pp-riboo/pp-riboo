"""Local car-stage inference; never a fixture or validated real-photo approval."""
from pathlib import Path
from io import BytesIO
from threading import Lock
import importlib.util,json
from PIL import Image
from .inference import Analysis,UnavailableAnalyzer
ROOT=Path(__file__).resolve().parents[2]

class CarAIAnalyzer:
    def __init__(self,bundle=None,predictor=None,version='v33'):
        if version not in {'v33','v35'}:raise ValueError('Unknown car model')
        self.version=version
        self.bundle=Path(bundle or ROOT/f'research/car_{version}/results');self.predictor=predictor;self.lock=Lock()
        self.pack=json.loads((ROOT/'assets/guides/car33/guide.json').read_text(encoding='utf-8'))
        self.bindings={s['id']:s for s in self.pack['steps']}
    def load(self):
        if self.predictor is None:
            try:
                p=ROOT/f'research/car_{self.version}/predict.py';spec=importlib.util.spec_from_file_location('car_runtime_predict',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);self.predictor=module.Predictor(self.bundle)
            except (ImportError,AssertionError) as exc:
                raise RuntimeError('Car model dependencies or bundle validation failed') from exc
        return self.predictor
    def analyze(self,image,step_id,steps):
        if not steps or any(s.id not in self.bindings for s in steps):return UnavailableAnalyzer().analyze(image,step_id,steps)
        with self.lock:
            predictor=self.load();meta=predictor.meta;model_version=meta['model_version'];data_version=meta['data_version']
            def result(status,reason,issues=None,eligible=False):
                return Analysis(source='model',status=status,step_id=step_id,reason=reason,issues=issues or [],model_version=model_version,data_version=data_version,approval_eligible=eligible)
            if step_id not in self.bindings:return result('uncertain','현재 조립 단계를 선택한 뒤 작품을 가까이 촬영해 주세요.')
            step=self.bindings[step_id]
            with Image.open(BytesIO(image)) as im:prediction=predictor.predict(im.convert('RGB'),step['index']-1)
            model_version=prediction.get('decision_model_version',model_version)
            data_version=prediction.get('decision_data_version',data_version)
            if prediction['decision']=='missing_unlocalized':
                return result('uncertain','누락 신호가 있지만 부품 위치를 확정하지 못했어요. 정상 통과를 보류합니다. 전체 3D와 비교하고 다른 각도에서 다시 촬영해 주세요.')
            if prediction['decision']=='normal_candidate':
                eligible=False
                return result('passed','AI는 이 단계의 보이는 형태를 정상으로 추정했습니다. '+('검증된 범위에서 다음 단계로 진행할 수 있어요.' if eligible else '실제 정상·누락 사진의 승인 검증이 아직 없어 다음 단계는 보류합니다. 가려진 부품은 확인한 것이 아닙니다.'),eligible=eligible)
            if prediction['decision']=='target_missing' and prediction.get('bbox'):
                return result('needs_correction','AI가 표시된 부품의 누락을 의심합니다. 합성 자료 중심으로 학습한 초기 모델이므로 실제 작품과 비교하고 수정 후 다시 촬영해 주세요.',[dict(code='car_target_missing',message='이 부품이 있는지 확인해 주세요',bbox=prediction['bbox'],normal_image_url='/v1/guide-media/car33/'+step['normal'],correction_text=step['repair'],model_key=step['model_key'],animation_key='repair',part_ids=step['part_ids'])])
            return result('uncertain','AI가 이 시점에서 부품 상태를 확실히 구분하지 못했어요. 현재 단계를 확인하고, 작품이 크게 보이도록 정면이나 약간 비스듬한 각도에서 다시 촬영해 주세요.')
