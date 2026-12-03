"""Real neural inference on each uploaded image; no fixture hashes or requested labels."""
from pathlib import Path
import importlib.util,json,hashlib
import torch
import torch.nn.functional as F
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
class Predictor:
    def __init__(self,bundle,device='cpu'):
        self.bundle=Path(bundle);self.meta=json.loads((self.bundle/'frozen.json').read_text());self.device=device
        corefile=self.bundle.parent/'core.py';assert sha(corefile)==self.meta['core_sha256']
        spec=importlib.util.spec_from_file_location('comet31_runtime_core',corefile);self.core=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.core)
        assert sha(self.core.ROOT/'research/lego_mad_v2/weights/resnet18-f37072fd.pth')==self.meta['encoder_sha256']
        assert sha(self.bundle/'head.pt')==self.meta['checkpoint_sha256'] and sha(self.bundle/'support.pt')==self.meta['support_sha256']
        torch.set_num_threads(2);self.encoder=self.core.encoder(device);self.net=self.core.Net().to(device).eval()
        self.net.load_state_dict(torch.load(self.bundle/'head.pt',map_location=device,weights_only=True)['state']);self.support=torch.load(self.bundle/'support.pt',map_location=device,weights_only=True)
    @torch.inference_mode()
    def predict(self,image,stage):
        if stage not in range(6):raise ValueError('Select a known comet stage')
        q=self.core.base.encode_image(self.encoder,image,self.device);x=q['features'][None].to(self.device).float()
        logits,mask=self.net(x,torch.tensor([stage],device=self.device));p=logits.softmax(1)[0];cls=int(p.argmax());confidence=float(p[cls])
        desc=F.normalize(F.adaptive_avg_pool2d(x,(2,2)).flatten(1),dim=1);bank=self.support['descriptors'][self.support['stages']==stage];distance=float(1-(desc@bank.T).max())
        accepted=cls<2 and confidence>=self.meta['thresholds'][str(stage)][str(cls)] and distance<=self.meta['ood_distance'][str(stage)]
        decision='normal_candidate' if accepted and cls==0 else 'target_missing' if accepted and cls==1 else 'uncertain'
        ys,xs=np.where(mask.sigmoid()[0,0].cpu().numpy()>=.5);box=None
        if decision=='target_missing':
            if len(xs)<3 or len(xs)>640:decision='uncertain'
            else:
                x0,y0,x1,y1=q['box'];box=dict(x=float((x0+xs.min()/40*(x1-x0))/320),y=float((y0+ys.min()/40*(y1-y0))/320),width=float((xs.max()-xs.min()+1)/40*(x1-x0)/320),height=float((ys.max()-ys.min()+1)/40*(y1-y0)/320))
        return dict(decision=decision,class_index=cls,confidence=confidence,probabilities=p.cpu().tolist(),support_distance=distance,bbox=box)
