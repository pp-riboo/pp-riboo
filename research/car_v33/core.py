"""Stage-conditioned heads over the existing v29 frozen vision encoder."""
import importlib.util
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('comet_v29_encoder',ROOT/'research/multiview_v29/core.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial=nn.Sequential(nn.Conv2d(469,64,3,padding=1),nn.ReLU(),nn.Conv2d(64,32,3,padding=1),nn.ReLU())
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(32*4*4,128),nn.ReLU(),nn.Dropout(.15),nn.Linear(128,3))
        self.mask=nn.Conv2d(32,1,1)
    def forward(self,x,stage):
        one=F.one_hot(stage,21).float()[:,:,None,None].expand(-1,-1,40,40)
        z=self.spatial(torch.cat([x.float(),one],1))
        return self.classifier(F.adaptive_avg_pool2d(z,(4,4))),self.mask(z)

def encoder(device='cpu'):
    model=base.Encoder().eval().to(device)
    model.backbone.load_state_dict(torch.load(ROOT/'research/lego_mad_v2/weights/resnet18-f37072fd.pth',map_location='cpu',weights_only=True))
    return model
