"""Pure input inference with allowlisted frozen normal banks; never returns approval."""
import importlib.util,json,hashlib
from pathlib import Path
import torch,numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Predictor:
    def __init__(self,bundle):
        self.bundle=Path(bundle);self.root=self.bundle.parents[2];self.meta=json.loads((self.bundle/'manifest.json').read_text(encoding='utf-8'))
        p=self.bundle.parent/'core.py';assert sha(p)==self.meta['core_sha256']
        spec=importlib.util.spec_from_file_location('multiview_runtime',p);self.core=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.core)
        torch.set_num_threads(2);self.device='cpu';self.encoder=self.core.Encoder().eval()
        enc=(self.root/self.meta['encoder_path']).resolve();assert enc.is_relative_to(self.root) and sha(enc)==self.meta['encoder_sha256'];self.encoder.backbone.load_state_dict(torch.load(enc,map_location='cpu',weights_only=True))
        p=self.bundle/self.meta['checkpoint'];assert sha(p)==self.meta['checkpoint_sha256'];ck=torch.load(p,map_location='cpu',weights_only=True);self.net=self.core.Net().eval();self.net.load_state_dict(ck['state']);self.threshold=ck['threshold'];self.banks={}
    @torch.inference_mode()
    def predict(self,image,expected_state_id=None):
        if expected_state_id not in self.meta['banks']:raise ValueError('Known normal multiview support required')
        if expected_state_id not in self.banks:
            r=self.meta['banks'][expected_state_id];p=(self.bundle/r['file']).resolve();assert p.is_relative_to(self.bundle) and sha(p)==r['sha256'];self.banks[expected_state_id]=torch.load(p,map_location='cpu',weights_only=True)
        bank=self.banks[expected_state_id];q=self.core.encode_image(self.encoder,image,'cpu');x,note=self.core.residual(q,bank['items'],self.meta['reference_count'],'cpu');logit,mask=self.net(x[None]);center,scale=bank['calibration'];raw=(float(logit[0])-center)/scale;positive=raw>=self.threshold
        # Contract scores are bounded, but this sigmoid is only a display transform of a standardized research margin.
        display=float(torch.sigmoid(torch.tensor(raw-self.threshold)));ys,xs=np.where(mask.sigmoid()[0,0].numpy()>=.5);regions=[]
        if positive and len(xs):
            x0,y0,x1,y1=q['box'];regions=[dict(x=float((x0+xs.min()/40*(x1-x0))/320),y=float((y0+ys.min()/40*(y1-y0))/320),width=float((xs.max()-xs.min()+1)/40*(x1-x0)/320),height=float((ys.max()-ys.min()+1)/40*(y1-y0)/320))]
        return dict(predicted_label='missing_candidate' if positive else 'below_research_threshold',decision='suspected_error' if positive else 'uncertain',scores=[dict(label='threshold_margin_sigmoid_not_probability',score=display)],regions=regions,reason='정상 참조 '+str(len(bank['items']))+'장 중 가까운 '+str(self.meta['reference_count'])+'시점과 비교한 실제 학습 모델입니다. 정상 참조 간 차이로 보정했습니다. 정상 승인·부품 수정 지시가 아닙니다.')
