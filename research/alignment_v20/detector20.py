from utils20 import *
class Detector(torch.nn.Module):
 def __init__(self):
  super().__init__();m=resnet18(weights=None);self.stem=torch.nn.Sequential(m.conv1,m.bn1,m.relu,m.maxpool);self.layer1=m.layer1;self.layer2=m.layer2;self.layer3=m.layer3;self.lateral=torch.nn.ModuleList([torch.nn.Conv2d(c,32,1) for c in [64,128,256]]);self.decoder=torch.nn.Sequential(torch.nn.Conv2d(96,32,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(32,1,1))
 def forward(self,x):
  a=self.layer1(self.stem(norm(x)));b=self.layer2(a);c=self.layer3(b);z=[F.interpolate(layer(v),size=a.shape[-2:],mode='bilinear',align_corners=False) for layer,v in zip(self.lateral,[a,b,c])];return F.interpolate(self.decoder(torch.cat(z,1)),size=x.shape[-2:],mode='bilinear',align_corners=False)
def loss_fn(z,t):
 p=z.sigmoid();dice=1-(2*(p*t).sum((1,2,3))+1)/((p+t).sum((1,2,3))+1);return F.binary_cross_entropy_with_logits(z,t,pos_weight=z.new_tensor(3.))+.5*dice.mean()
@torch.inference_mode()
def infer(m,x):
 m.eval();return torch.cat([m(b.cuda().float()).sigmoid().cpu() for b in x.split(16)])
