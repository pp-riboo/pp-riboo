import torch
from baseline import Net as Base,LABELS
class Net(Base):
 def __init__(self,contexts):
  super().__init__(contexts)
  self.local_head=torch.nn.Sequential(torch.nn.Linear(1184,128),torch.nn.SiLU(),torch.nn.Dropout(.1),torch.nn.Linear(128,7))
  torch.nn.init.zeros_(self.local_head[-1].weight);torch.nn.init.zeros_(self.local_head[-1].bias)
 def forward(self,x,context):
  f=self.features(x);avg=f.mean((2,3));local=f.flatten(2).topk(5,dim=2).values.mean(2);c=self.context(context)
  out=self.head(torch.cat([avg,c],1))+self.local_head(torch.cat([avg,local,c],1))
  return out,self.mask(f),avg
