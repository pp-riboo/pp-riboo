from common import *
from torchvision.models import resnet18
class TargetDetector(torch.nn.Module):
 def __init__(self):
  super().__init__();m=resnet18(weights=None)
  self.stem=torch.nn.Sequential(m.conv1,m.bn1,m.relu,m.maxpool);self.layer1=m.layer1;self.layer2=m.layer2;self.layer3=m.layer3
  self.lateral=torch.nn.ModuleList([torch.nn.Conv2d(c,32,1) for c in [64,128,256]])
  self.decoder=torch.nn.Sequential(torch.nn.Conv2d(96,32,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(32,1,1))
  self.target_projection=torch.nn.Conv2d(512,32,1)
  self.target_decoder=torch.nn.Sequential(torch.nn.Conv2d(129,64,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(64,1,1))
  torch.nn.init.zeros_(self.target_decoder[-1].weight);torch.nn.init.zeros_(self.target_decoder[-1].bias)
 def encode(self,x):
  x=(x/255-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
  a=self.layer1(self.stem(x));b=self.layer2(a);c=self.layer3(b);return a,b,c
 def reference(self,ref):
  n,v=ref.shape[:2];x=ref.flatten(0,1);c=self.encode(x)[-1]
  mask=F.adaptive_avg_pool2d((x.mean(1,keepdim=True)<230).float(),c.shape[-2:])
  context=(c*mask).sum((2,3))/mask.sum((2,3)).clamp_min(1)
  context=context.reshape(n,v,-1).mean(1)
  tokens=F.normalize(c,dim=1).reshape(n,v,256,-1).permute(0,2,1,3).flatten(2)
  valid=mask.reshape(n,-1)>.25
  return context,tokens,valid
 def forward(self,x,ref=None,reference=None):
  a,b,c=self.encode(x);z=torch.cat([F.interpolate(layer(t),size=a.shape[-2:],mode='bilinear',align_corners=False) for layer,t in zip(self.lateral,[a,b,c])],1)
  ordinary=self.decoder(z)
  context,tokens,valid=self.reference(ref) if reference is None else reference
  context=context[:,:,None,None].expand_as(c);target=self.target_projection(torch.cat([c*context/10,torch.abs(c-context)],1))
  sim=torch.bmm(F.normalize(c,dim=1).flatten(2).transpose(1,2),tokens).masked_fill(~valid[:,None,:],-1).max(2).values.reshape(len(x),1,*c.shape[-2:])
  conditioned=torch.cat([z,F.interpolate(target,size=a.shape[-2:],mode='bilinear',align_corners=False),F.interpolate(sim,size=a.shape[-2:],mode='bilinear',align_corners=False)],1)
  target_logit=ordinary+self.target_decoder(conditioned)
  return F.interpolate(target_logit,size=x.shape[-2:],mode='bilinear',align_corners=False),F.interpolate(ordinary,size=x.shape[-2:],mode='bilinear',align_corners=False)
