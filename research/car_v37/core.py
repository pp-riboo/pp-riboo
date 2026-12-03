"""Dense normal references and an image decision head independent of mask loss."""
import importlib.util
from pathlib import Path
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[2]
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
base=module('car37_base',ROOT/'research/multiview_v29/core.py')
previous=module('car37_encoder',ROOT/'research/car_v33/core.py')
encoder=previous.encoder
encode_image=base.encode_image
def residual(features,bank,device):
 zero=torch.zeros(3,40,40,dtype=torch.float16)
 return base.residual(dict(features=features,rgb=zero),[dict(features=f,rgb=zero) for f in bank],3,device)
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.segment=base.Net().segment
  self.image_head=nn.Sequential(nn.Linear(8,16),nn.SiLU(),nn.Linear(16,1))
 def forward(self,x):
  seg=self.segment(x);flat=seg.flatten(1)
  top=[flat.topk(n,1).values.mean(1) for n in (4,16,64,160)]
  median=flat.median(1).values
  stats=torch.stack([*top,flat.mean(1),flat.std(1),median,top[0]-median],1)
  return self.image_head(stats).squeeze(1),seg
