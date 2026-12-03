from utils21 import *
class LocalDescriptor(torch.nn.Module):
 def __init__(self,pretrained=False):
  super().__init__();m=resnet18(weights=None)
  if pretrained:m.load_state_dict(torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True))
  self.stem=torch.nn.Sequential(m.conv1,m.bn1,m.relu,m.maxpool);self.layer1=m.layer1;self.layer2=m.layer2;self.layer3=m.layer3;self.head=torch.nn.Sequential(torch.nn.Conv2d(448,128,1),torch.nn.ReLU(),torch.nn.Conv2d(128,64,1))
 def forward(self,x):
  a=self.layer1(self.stem(norm(x)));b=self.layer2(a);c=self.layer3(b);return F.normalize(self.head(torch.cat([a,F.interpolate(b,a.shape[-2:],mode='bilinear',align_corners=False),F.interpolate(c,a.shape[-2:],mode='bilinear',align_corners=False)],1)),dim=1)
def sample(feat,xy):return F.grid_sample(feat,(xy/223*2-1)[:,:,None],mode='bilinear',align_corners=True)[:,:,:,0].transpose(1,2)
def correspondence_loss(q,r,qxy,rxy):
 a=F.normalize(sample(q,qxy),dim=-1);b=F.normalize(sample(r,rxy),dim=-1);logits=a@b.transpose(1,2)/.07;near=(torch.cdist(qxy,qxy)<8)|(torch.cdist(rxy,rxy)<8);eye=torch.eye(qxy.shape[1],device=q.device,dtype=torch.bool)[None];logits=logits.masked_fill(near&~eye,-1e4);labels=torch.arange(qxy.shape[1],device=q.device)[None].expand(qxy.shape[0],-1);return .5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.transpose(1,2),labels))
