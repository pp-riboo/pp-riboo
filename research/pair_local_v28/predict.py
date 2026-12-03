"""Actual frozen research inference, never a guide approval or part-ID oracle."""
from pathlib import Path
import json,hashlib,importlib.util
import torch,numpy as np
from PIL import Image
class Predictor:
    def __init__(self,bundle):
        self.bundle=Path(bundle);self.root=self.bundle.parents[2];self.meta=json.loads((self.bundle/'manifest.json').read_text(encoding='utf-8'))
        area=self.meta['architecture']
        if area not in ('pair_local_v28','pair_local_v28m'):raise ValueError('Unsupported architecture')
        path=self.root/'research'/area/'core.py';lock=json.loads((self.root/'research'/area/'results/frozen.json').read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest()!=lock['sources']['core.py']:raise ValueError('Core changed')
        spec=importlib.util.spec_from_file_location('local_pair_runtime',path);self.core=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.core)
        cp=self.bundle/self.meta['checkpoint']
        if hashlib.sha256(cp.read_bytes()).hexdigest()!=self.meta['checkpoint_sha256']:raise ValueError('Checkpoint changed')
        ck=torch.load(cp,map_location='cpu',weights_only=True);torch.set_num_threads(2);self.model=self.core.Net().eval();self.model.load_state_dict(ck['state']);self.threshold=ck['threshold']
    @torch.inference_mode()
    def predict(self,image,expected_state_id=None):
        ref=self.meta['references'].get(expected_state_id)
        if not ref:raise ValueError('Known normal reference required')
        p=(self.root/ref['path']).resolve()
        if not p.is_relative_to(self.root) or hashlib.sha256(p.read_bytes()).hexdigest()!=ref['sha256']:raise ValueError('Reference changed')
        with Image.open(p) as r:q,original,aligned,box,info=self.core.pair(image,r)
        logit,mask=self.model(*[self.core.tensor(a)[None] for a in (q,original,aligned)]);score=float(logit.sigmoid()[0]);positive=score>=self.threshold
        ys,xs=np.where(mask.sigmoid()[0,0].numpy()>=.5);regions=[]
        if positive and len(xs):
            x0,y0,x1,y1=box;regions=[dict(x=float((x0+xs.min()/80*(x1-x0))/320),y=float((y0+ys.min()/80*(y1-y0))/320),width=float((xs.max()-xs.min()+1)/80*(x1-x0)/320),height=float((ys.max()-ys.min()+1)/80*(y1-y0)/320))]
        return dict(predicted_label='missing_candidate' if positive else 'below_research_threshold',scores=[dict(label='missing_score_not_probability',score=score)],decision='suspected_error' if positive else 'uncertain',regions=regions,reason='학습된 국소 비교 모델의 연구 추론입니다. 정상 참조 정렬 '+('수용' if info['accepted'] else '보류')+'. 부품 ID·수정 동작·정상 승인은 제공하지 않습니다.')
