from utils22 import *
from model21 import LocalDescriptor
class WholeVerifier(torch.nn.Module):
 def __init__(self,pretrained=False):
  super().__init__();self.encoder=LocalDescriptor()
  if pretrained:self.encoder.load_state_dict(torch.load(V21/'results/local.pt',weights_only=True,map_location='cpu')['state'])
  self.head=torch.nn.Sequential(torch.nn.Conv2d(130,64,1),torch.nn.SiLU(),torch.nn.Conv2d(64,32,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(32,1,1))
 def forward(self,q,r,mask):
  a,b=self.encoder(torch.cat([q,r])).chunk(2);mm=F.interpolate(mask,a.shape[-2:],mode='nearest');cos=(a*b).sum(1,keepdim=True);return self.head(torch.cat([(a-b).abs(),a*b,cos,mm],1))
def quality(z,mask):
 prob=z.sigmoid();m=F.interpolate(mask,z.shape[-2:],mode='nearest');mean=(prob*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1);cell=F.adaptive_avg_pool2d(prob*m,(7,7))/F.adaptive_avg_pool2d(m,(7,7)).clamp_min(.01);valid=F.adaptive_avg_pool2d(m,(7,7))>.2;low=torch.stack([torch.quantile(c[v],.25) if v.any() else c.new_tensor(0.) for c,v in zip(cell,valid)]);return .5*(mean+low)
