"""Actual image inference for the reviewed comet lesson; fixtures never enter here."""
from pathlib import Path
from io import BytesIO
from threading import Lock
import importlib.util,json,hashlib
from PIL import Image
from .inference import Analysis,UnavailableAnalyzer

ROOT=Path(__file__).resolve().parents[2]

def approval_release_valid(bundle,meta):
    """A separately reviewed real-photo release is required for auto advancement.

    Synthetic calibration cannot authorize real photographs, even when model
    softmax confidence is high. No such release exists for the current model.
    """
    path=bundle/'real-photo-release.json'
    if not path.is_file():return False
    try:
        record=json.loads(path.read_text(encoding='utf-8'))
        if record.get('checkpoint_sha256')!=meta['checkpoint_sha256'] or record.get('scope')!='independent_real_normal_and_missing':return False
        if record.get('test_used_for_tuning') is not False or record.get('reviewed') is not True:return False
        stages=record.get('stages',{})
        if set(stages)!={f'comet-{i:02d}' for i in range(1,7)}:return False
        for r in stages.values():
            if r.get('normal_photos',0)<20 or r.get('missing_photos',0)<20 or r.get('false_normal_approvals',1)!=0 or r.get('wrong_part_guidance',1)!=0:return False
            if r.get('normal_coverage',0)<.8 or r.get('missing_recall',0)<.8:return False
        # Bind the review to an actual evidence manifest, not just a switch.
        evidence=bundle/'real-photo-evaluation.json'
        return evidence.is_file() and hashlib.sha256(evidence.read_bytes()).hexdigest()==record.get('evidence_sha256')
    except (ValueError,OSError,KeyError,TypeError):return False

class CometAIAnalyzer:
    def __init__(self,bundle=None,predictor=None):
        self.bundle=Path(bundle or ROOT/'research/comet_v31/results');self.predictor=predictor;self.lock=Lock()
        self.pack=json.loads((ROOT/'assets/guides/comet/guide.json').read_text(encoding='utf-8'))
        self.bindings={s['id']:s for s in self.pack['steps']}
    def load(self):
        if self.predictor is None:
            try:
                p=ROOT/'research/comet_v31/predict.py';spec=importlib.util.spec_from_file_location('comet31_predict',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);self.predictor=module.Predictor(self.bundle)
            except (ImportError,AssertionError) as exc:
                raise RuntimeError('Comet model dependencies or bundle validation failed') from exc
        return self.predictor
    def analyze(self,image,step_id,steps):
        if not steps or any(s.id not in self.bindings for s in steps):return UnavailableAnalyzer().analyze(image,step_id,steps)
        with self.lock:
            predictor=self.load();meta=predictor.meta
            def result(status,reason,issues=None,eligible=False):
                return Analysis(source='model',status=status,step_id=step_id,reason=reason,issues=issues or [],model_version=meta['model_version'],data_version=meta['data_version'],approval_eligible=eligible)
            if step_id not in self.bindings:return result('uncertain','현재 조립 단계를 선택한 뒤 작품을 가까이 촬영해 주세요.')
            step=self.bindings[step_id]
            with Image.open(BytesIO(image)) as im:prediction=predictor.predict(im.convert('RGB'),step['index']-1)
            if prediction['decision']=='normal_candidate':
                eligible=approval_release_valid(self.bundle,meta)
                return result('passed','AI는 이 단계의 보이는 형태를 정상으로 추정했습니다. '+('검증된 범위에서 다음 단계로 진행할 수 있어요.' if eligible else '실제 정상·누락 사진의 승인 검증이 아직 없어 다음 단계는 보류합니다. 가려진 부품은 확인한 것이 아닙니다.'),eligible=eligible)
            if prediction['decision']=='target_missing' and prediction.get('bbox'):
                # Identical black connectors have unresolved instance/pose ambiguity.
                # Release restriction after failure review; raw model metrics stay unchanged.
                if step['index']==2:
                    return result('uncertain','같은 모양의 검은 연결 부품은 현재 시점에서 어느 자리인지 구분하기 어려워요. 단계의 3D 조립 방법을 보고 연결 부품 세 곳을 확인해 주세요.')
                return result('needs_correction','AI가 표시된 부품의 누락을 의심합니다. 합성 자료 중심으로 학습한 초기 모델이므로 실제 작품과 비교하고 수정 후 다시 촬영해 주세요.',[dict(code='comet_target_missing',message='이 부품이 있는지 확인해 주세요',bbox=prediction['bbox'],normal_image_url='/v1/guide-media/comet/'+step['normal'],correction_text=step['repair'],model_key=step['model_key'],animation_key='repair',part_ids=step['part_ids'])])
            return result('uncertain','AI가 이 시점에서 부품 상태를 확실히 구분하지 못했어요. 현재 단계를 확인하고, 작품이 크게 보이도록 정면이나 약간 비스듬한 각도에서 다시 촬영해 주세요.')
