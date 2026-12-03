from common import *

class Segment(torch.nn.Module):
    def __init__(self,pretrained=False):
        super().__init__();m=resnet18(weights=None)
        if pretrained:m.load_state_dict(torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True))
        self.stem=torch.nn.Sequential(m.conv1,m.bn1,m.relu,m.maxpool);self.layer1=m.layer1;self.layer2=m.layer2;self.layer3=m.layer3;self.lateral=torch.nn.ModuleList([torch.nn.Conv2d(c,32,1) for c in [64,128,256]]);self.decoder=torch.nn.Sequential(torch.nn.Conv2d(96,32,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(32,1,1))
    def forward(self,x):
        a=self.layer1(self.stem(normalize(x)));b=self.layer2(a);c=self.layer3(b);z=[F.interpolate(layer(v),size=a.shape[-2:],mode='bilinear',align_corners=False) for layer,v in zip(self.lateral,[a,b,c])];return F.interpolate(self.decoder(torch.cat(z,1)),size=x.shape[-2:],mode='bilinear',align_corners=False)

def load_segment():
    m=Segment().cuda();b=torch.load(ROOT/'results/segmentation.pt',weights_only=True);m.load_state_dict(b['state']);return m.eval()

def segmentation_loss(logits,t):
    p=logits.sigmoid();dice=1-(2*(p*t).sum((1,2,3))+1)/((p+t).sum((1,2,3))+1);return F.binary_cross_entropy_with_logits(logits,t,pos_weight=logits.new_tensor(4.))+.5*dice.mean()
