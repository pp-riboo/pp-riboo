"""Local saved-model inference; no telemetry, personal paths, or guide approvals."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image,ImageOps
from torchvision.models import mobilenet_v3_small,resnet18
from torchvision.transforms import functional as TF
ROOT=Path(__file__).resolve().parent
class OrigamiModel(torch.nn.Module):
    def __init__(self):
        super().__init__();m=mobilenet_v3_small(weights=None)
        self.features=m.features;self.pool=m.avgpool;self.head=torch.nn.Linear(576,21)
        self.register_buffer('mean',torch.zeros(576));self.register_buffer('std',torch.ones(576))
    def forward(self,x):return self.head((self.pool(self.features(x)).flatten(1)-self.mean)/self.std)
def predict(task,image,category=None,device='cpu'):
    out=ROOT/'results'/task;report=json.loads((out/'comparison.json').read_text(encoding='utf-8'))
    ck=out/('finetuned.pt' if task=='origami' else 'finetuned-memory.pt')
    expected=report['results']['finetuned']['checkpoint_sha256'] if task=='origami' else report['checkpoint_sha256']
    if hashlib.sha256(ck.read_bytes()).hexdigest()!=expected:raise ValueError('Checkpoint checksum mismatch')
    bundle=torch.load(ck,map_location='cpu',weights_only=True)
    with Image.open(image) as im:im=ImageOps.exif_transpose(im).convert('RGB')
    result={'source':'model','decision':'uncertain','can_advance':False,'regions':[],'task':task}
    torch.set_num_threads(2)
    with torch.inference_mode():
        if task=='origami':
            m=OrigamiModel().to(device).eval();m.load_state_dict(bundle['state'])
            x=TF.normalize(TF.to_tensor(ImageOps.pad(im,(224,224))),[.485,.456,.406],[.229,.224,.225]).unsqueeze(0).to(device)
            ps=m(x).softmax(1)[0].cpu();names={v:k for k,v in bundle['classes'].items()}
            result['scores']=[{'label':names[int(i)],'score':float(ps[i])} for i in ps.argsort(descending=True)[:5]]
            result['limitation']='Finished-shape category scores; not fold correctness or calibrated confidence.'
        else:
            if category not in bundle['categories']:raise ValueError('A learned category is required')
            m=resnet18(weights=None).to(device).eval();m.load_state_dict(bundle['backbone_state'])
            x=TF.normalize(TF.to_tensor(im.resize((256,256),Image.Resampling.BILINEAR)),[.485,.456,.406],[.229,.224,.225]).unsqueeze(0).to(device)
            x=m.layer1(m.maxpool(m.relu(m.bn1(m.conv1(x)))));a=m.layer2(x);b=m.layer3(a)
            spatial=torch.cat((F.avg_pool2d(a,3,1,1),F.interpolate(F.avg_pool2d(b,3,1,1),size=a.shape[-2:],mode='bilinear',align_corners=False)),dim=1)
            patches=F.normalize(spatial.permute(0,2,3,1).reshape(-1,spatial.shape[1]),dim=1)
            bank=bundle['categories'][category]['patch_bank'].to(device)
            score=float(torch.quantile((1-patches@bank.T).min(1).values.clamp_min(0),.99))
            result.update(category=category,normal_memory_distance=score,limitation='Normal-memory distance; not defect probability, assembly step, or repair guidance.')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['origami','lego']);p.add_argument('image');p.add_argument('--category');p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args()
    print(json.dumps(predict(a.task,a.image,a.category,a.device),ensure_ascii=False,indent=2))
