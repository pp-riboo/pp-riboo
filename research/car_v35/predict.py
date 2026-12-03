from pathlib import Path
import json,hashlib,importlib.util
import numpy as np
import torch
def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Predictor:
    def __init__(self,bundle,device='cpu'):
        self.bundle=Path(bundle);self.device=device;self.meta=json.loads((self.bundle/'frozen.json').read_text())
        core=self.bundle.parent/'core.py';assert sha(core)==self.meta['core_sha256'];assert sha(self.bundle/'head.pt')==self.meta['checkpoint_sha256'];assert sha(self.bundle/'normal-bank.pt')==self.meta['bank_sha256']
        self.core=module('car35_runtime',core);root=self.core.ROOT
        self.previous=module('car35_v33',root/'research/car_v33/predict.py').Predictor(root/'research/car_v33/results',device)
        self.net=self.core.Net().to(device).eval();self.net.load_state_dict(torch.load(self.bundle/'head.pt',map_location=device,weights_only=True)['state']);self.bank=torch.load(self.bundle/'normal-bank.pt',weights_only=True)['features']
    @torch.inference_mode()
    def guard(self,image):
        q=self.core.encode_image(self.previous.encoder,image,self.device);x,note=self.core.residual(q['features'],self.bank,self.device);a,m=self.net(x[None].to(self.device).float());score=float(a.sigmoid()[0]);th=self.meta['thresholds'];decision='uncertain'
        if note['nearest_view_distance']<=self.meta['ood_max']:
            if score<=th['normal_max']:decision='normal_candidate'
            elif score>=th['missing_min']:decision='missing_unlocalized'
        ys,xs=np.where(m.sigmoid()[0,0].cpu().numpy()>=.5);box=None
        if 2<=len(xs)<=800:
            x0,y0,x1,y1=q['box'];box=dict(x=float((x0+xs.min()/40*(x1-x0))/320),y=float((y0+ys.min()/40*(y1-y0))/320),width=float((xs.max()-xs.min()+1)/40*(x1-x0)/320),height=float((ys.max()-ys.min()+1)/40*(y1-y0)/320))
        return dict(decision=decision,missing_score=score,bbox=box,view_distance=note['nearest_view_distance'])
    def predict(self,image,stage):
        prior=self.previous.predict(image,stage)
        if stage!=20:return {**prior,'decision_model_version':'car-v33','decision_data_version':self.previous.meta['data_version']}
        g=self.guard(image)
        # Both guards must agree to release a normal candidate. Missing detection
        # and part identification remain distinct; an arbitrary default wheel is forbidden.
        if g['decision']=='normal_candidate' and prior['decision']!='normal_candidate':g['decision']='uncertain'
        return {**g,'previous_decision':prior['decision'],'decision_model_version':self.meta['model_version']}
