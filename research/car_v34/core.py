"""All-part missing guard; image-dependent segmentation plus separate part identity."""
import importlib.util
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('car34_base',ROOT/'research/car_v33/core.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
encoder=base.encoder
encode_image=base.base.encode_image
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial=nn.Sequential(nn.Conv2d(448,32,3,padding=1),nn.SiLU(),nn.Conv2d(32,16,3,padding=1),nn.SiLU())
        self.mask=nn.Conv2d(16,1,1)
        self.any_missing=nn.Linear(16*4*4+4,1)
        self.part=nn.Sequential(nn.Flatten(),nn.Linear(16*4*4,128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,65))
    def forward(self,x):
        z=self.spatial(x.float());mask=self.mask(z);flat=mask.flatten(1)
        stats=torch.stack([flat.topk(k,1).values.mean(1) for k in (2,8,32,128)],1)
        pooled=F.adaptive_avg_pool2d(z,(4,4))
        return self.any_missing(torch.cat([pooled.flatten(1),stats],1)).squeeze(1),mask,self.part(pooled)
