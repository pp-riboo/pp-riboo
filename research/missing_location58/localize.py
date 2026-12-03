"""Local trained missing-region model. Query photo and known complete references only."""
from pathlib import Path
import sys
import torch
from torch import nn
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'assembly_real_v57'
sys.path.insert(0,str(BASE))
from model import Features, Segment, read, sha, write, ROOT

class Locator(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=Segment()
        self.context=nn.Sequential(nn.Conv2d(42,24,3,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
                                   nn.Conv2d(24,16,3,padding=2,dilation=2),nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,1,1))
        # Initially preserve the prior warning and peak, then learn a separate centered heatmap.
        nn.init.zeros_(self.context[-1].weight); nn.init.zeros_(self.context[-1].bias)
        self.image_head=nn.Linear(4,1)
        nn.init.zeros_(self.image_head.weight); nn.init.zeros_(self.image_head.bias)

    def forward(self,x):
        base,logits=self.base(x)
        normalized=((x-self.base.center)/self.base.scale).clamp(-6,6)
        pooled=F.avg_pool2d(normalized,2)
        context=F.interpolate(self.context(pooled),size=logits.shape[-2:],mode='bilinear',align_corners=False)
        heat=logits+context
        scores=heat.flatten(1).topk(128).values
        evidence=torch.stack([scores[:,:k].mean(1) for k in (1,8,32,128)],1)
        return base+self.image_head(evidence).flatten(),heat

def load():
    lock=read(HERE/'frozen.json')
    assert sha(HERE/'model.pt')==lock['sha256']
    ck=torch.load(HERE/'model.pt',map_location='cpu',weights_only=True)
    net=Locator().cuda().eval();net.load_state_dict(ck['state']);return net,ck['threshold']

@torch.inference_mode()
def score(photo,reference_images,features=None):
    net,threshold=load()
    x,box=(features or Features()).input(Path(photo),[Path(p) for p in reference_images]);score,logits=net(x[None].cuda())
    row,col=divmod(int(logits.flatten().argmax()),40);left,top,right,bottom=box
    alarm=bool(score[0]>=threshold)
    return dict(missing_candidate=alarm,score=float(score[0]),peak=[(left+(col+.5)*(right-left)/40)/320,(top+(row+.5)*(bottom-top)/40)/320],specific_design_id=None,can_advance=False)
