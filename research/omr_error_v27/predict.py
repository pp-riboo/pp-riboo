"""Read-only research inference. No product recognition, part IDs or approval."""
from pathlib import Path
import json,hashlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small
from PIL import Image,ImageOps

class Net(nn.Module):
    def __init__(self):
        super().__init__();self.features=mobilenet_v3_small(weights=None).features
        self.segment=nn.Sequential(nn.Conv2d(72,32,3,padding=1),nn.ReLU(),nn.Conv2d(32,1,1))
        self.classify=nn.Sequential(nn.Linear(1729,64),nn.ReLU(),nn.Dropout(.15),nn.Linear(64,1))
    def maps(self,x):
        low=self.features[:4](x);return low,self.features[4:](low)
    def forward(self,q,r):
        a,b=self.maps(q);c,d=self.maps(r);seg=self.segment(torch.cat([a,c,(a-c).abs()],1))
        high=torch.cat([b,d,(b-d).abs()],1).mean((2,3));top=seg.flatten(1).topk(8,dim=1).values.mean(1,keepdim=True)
        return self.classify(torch.cat([high,top],1)).squeeze(1),F.interpolate(seg,(40,40),mode='bilinear',align_corners=False)

class Predictor:
    def __init__(self,bundle):
        self.bundle=Path(bundle);self.root=self.bundle.parents[2];self.manifest=json.loads((self.bundle/'manifest.json').read_text(encoding='utf-8'))
        path=self.bundle/self.manifest['checkpoint'];assert hashlib.sha256(path.read_bytes()).hexdigest()==self.manifest['checkpoint_sha256']
        ck=torch.load(path,map_location='cpu',weights_only=True);self.model=Net().eval();self.model.load_state_dict(ck['state']);self.threshold=ck['threshold']
    def tensor(self,image):
        a=np.array(ImageOps.exif_transpose(image).convert('RGB').resize((160,160)),copy=True)
        x=torch.from_numpy(a).permute(2,0,1)[None].float()/255
        return (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    @torch.inference_mode()
    def predict(self,image,expected_state_id=None):
        record=self.manifest['references'].get(expected_state_id)
        if record is None:raise ValueError('Known normal reference required')
        path=(self.root/record['path']).resolve()
        if not path.is_relative_to(self.root) or hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:raise ValueError('Reference contract changed')
        with Image.open(path) as ref:logit,mask=self.model(self.tensor(image),self.tensor(ref))
        score=float(logit.sigmoid()[0]);positive=score>=self.threshold;ys,xs=np.where(mask.sigmoid()[0,0].numpy()>=.5);regions=[]
        if positive and len(xs):regions=[{'x':float(xs.min()/40),'y':float(ys.min()/40),'width':float((xs.max()-xs.min()+1)/40),'height':float((ys.max()-ys.min()+1)/40)}]
        return {'predicted_label':'missing_candidate' if positive else 'below_research_threshold',
                'scores':[{'label':'missing_score_not_calibrated_probability','score':score}],
                'decision':'suspected_error' if positive else 'uncertain','regions':regions,
                'reason':'실제 학습 CNN의 연구 출력입니다. 부품 ID/실사진-OMR 자세 대응은 미검증이며 정상 승인·특정 부품 이동 지시를 제공하지 않습니다.'}
