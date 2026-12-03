"""v33 stages plus a final-stage all-part missing guard. No image hashes/labels in inference."""
from pathlib import Path
import importlib.util,json,hashlib
import numpy as np
import torch
import torch.nn.functional as F
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
class Predictor:
    def __init__(self,bundle,device='cpu'):
        self.bundle=Path(bundle);self.device=device;self.meta=json.loads((self.bundle/'frozen.json').read_text())
        path=self.bundle.parent/'core.py';assert sha(path)==self.meta['core_sha256'];assert sha(self.bundle/'head.pt')==self.meta['checkpoint_sha256'];assert sha(self.bundle/'support.pt')==self.meta['support_sha256']
        self.core=module('car34_runtime',path);root=self.core.ROOT
        self.previous=module('car33_previous',root/'research/car_v33/predict.py').Predictor(root/'research/car_v33/results',device)
        self.net=self.core.Net().to(device).eval();self.net.load_state_dict(torch.load(self.bundle/'head.pt',map_location=device,weights_only=True)['state'])
        self.support=torch.load(self.bundle/'support.pt',map_location=device,weights_only=True)['descriptors']
    @torch.inference_mode()
    def guard(self,image):
        q=self.core.encode_image(self.previous.encoder,image,self.device);x=q['features'][None].to(self.device).float();a,m,c=self.net(x);score=float(a.sigmoid()[0]);prob=c.softmax(1)[0]
        desc=F.normalize(F.adaptive_avg_pool2d(x,(2,2)).flatten(1),dim=1);distance=float(1-(desc@self.support.T).max());th=self.meta['thresholds']
        decision='uncertain'
        if distance<=self.meta['ood_max']:
            if score<=th['normal_max']:decision='normal_candidate'
            elif score>=th['missing_min']:decision='missing_unlocalized'
        ys,xs=np.where(m.sigmoid()[0,0].cpu().numpy()>=.5);box=None
        if 2<=len(xs)<=800:
            x0,y0,x1,y1=q['box'];box=dict(x=float((x0+xs.min()/40*(x1-x0))/320),y=float((y0+ys.min()/40*(y1-y0))/320),width=float((xs.max()-xs.min()+1)/40*(x1-x0)/320),height=float((ys.max()-ys.min()+1)/40*(y1-y0)/320))
        return dict(decision=decision,missing_score=score,support_distance=distance,bbox=box,advisory_part_index=int(prob.argmax()),advisory_part_confidence=float(prob.max()))
    def predict(self,image,stage):
        prior=self.previous.predict(image,stage)
        if stage!=20:return {**prior,'decision_model_version':'car-v33'}
        guard=self.guard(image);decision='uncertain';box=guard['bbox']
        if guard['decision']=='normal_candidate' and prior['decision']=='normal_candidate':decision='normal_candidate'
        elif guard['decision']=='missing_unlocalized':
            # Part identity is not independently validated: do not attach the old
            # front-wheel repair to arbitrary missing parts, even if v33 suggests it.
            decision='missing_unlocalized'
        return {**guard,'decision':decision,'bbox':box,'previous_decision':prior['decision'],'decision_model_version':self.meta['model_version']}
