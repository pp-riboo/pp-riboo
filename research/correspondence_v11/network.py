"""High-resolution reference-conditioned CNN; image score tied directly to error map."""
from common import *
import copy

def backbone():
    b=resnet18(weights=None);b.load_state_dict(torch.load(R/'lego_mad_v2/weights/resnet18-f37072fd.pth',weights_only=True,map_location='cpu'));return b.eval()

@torch.inference_mode()
def early(b,x):return b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(normalize(x))))))

class Detector(torch.nn.Module):
    def __init__(self,b):
        super().__init__();self.context=copy.deepcopy(b.layer2).requires_grad_(True)
        self.decoder=torch.nn.Sequential(torch.nn.Conv2d(201,32,1),torch.nn.SiLU(),torch.nn.Conv2d(32,32,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(32,16,3,padding=1),torch.nn.SiLU(),torch.nn.Conv2d(16,1,1))
    def forward(self,q,r,color,valid):
        a=self.context(q.float());b=self.context(r.float());channels=[]
        for u,v in [(q.float(),r.float()),(a,b)]:
            u=F.normalize(u,dim=1);v=F.normalize(v,dim=1)
            channels += [F.interpolate((u-v).abs(),(96,96),mode='bilinear',align_corners=False),F.interpolate(1-(u*v).sum(1,keepdim=True),(96,96),mode='bilinear',align_corners=False)]
        delta=color[:,:3]-color[:,3:];channels += [delta,delta.abs(),valid]
        p=self.decoder(torch.cat(channels,1));return p,a,b

def train_mode(m):
    m.train()
    for layer in m.modules():
        if isinstance(layer,torch.nn.BatchNorm2d):layer.eval()

def image_score(p):return p.flatten(1).topk(46,dim=1).values.mean(1)

def restore96(p,size):
    from geometry import crop_box
    w,h=size;l,t,r,b=crop_box(size);x1,y1,x2,y2=[round(l/w*96),round(t/h*96),round(r/w*96),round(b/h*96)]
    full=torch.zeros(1,96,96);full[:,y1:y2,x1:x2]=F.interpolate(p.reshape(1,1,96,96),size=(y2-y1,x2-x1),mode='bilinear',align_corners=False)[0];return full

def calibrated(scores,support):
    center=torch.quantile(support,.5);scale=((torch.quantile(support,.75)-torch.quantile(support,.25))/1.349).clamp_min(.03)
    return ((scores-center)/scale).sigmoid(),float(center),float(scale)
