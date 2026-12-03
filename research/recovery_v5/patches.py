"""Normal patch correspondence with a frozen encoder and a trainable small head."""
from common import *

def crop_box(size):
    w,h=size;s=int(min(w,h)*.8);x=(w-s)//2;y=(h-s)//2;return (x,y,x+s,y+s)
def image_tensor(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB');im=im.crop(crop_box(im.size)).resize((256,256),Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(im,copy=True)).permute(2,0,1)[None]
class PatchEncoder(torch.nn.Module):
    def __init__(self,state=None):
        super().__init__();self.backbone=encoder(state)
    def forward(self,x):
        m=self.backbone;x=m.maxpool(m.relu(m.bn1(m.conv1(x))));a=m.layer1(x);b=m.layer2(a);c=m.layer3(b)
        b=F.avg_pool2d(b,3,1,1);c=F.interpolate(F.avg_pool2d(c,3,1,1),size=b.shape[-2:],mode='bilinear',align_corners=False)
        return F.normalize(torch.cat((b,c),1),dim=1)
class PatchHead(torch.nn.Module):
    def __init__(self):
        super().__init__();self.layers=torch.nn.Sequential(torch.nn.Linear(769,64),torch.nn.SiLU(),torch.nn.Linear(64,1))
    def forward(self,x):return self.layers(x).squeeze(-1)
@torch.inference_mode()
def extract(m,path,device='cuda'):
    # Same single-image extraction for cache and deployment; fixed fp16 storage, fp32 matching.
    return m(normalize(image_tensor(path).to(device).float()))[0].permute(1,2,0).reshape(1024,384).half()
@torch.inference_mode()
def correspond(query,bank):
    q=query.float();b=bank.float();sim=q@b.T;values,indices=sim.max(1);distance=(1-values).clamp_min(0)
    return torch.cat((q,(q-b[indices]).abs(),distance[:,None]),1).half()
@torch.inference_mode()
def score(m,x,mean,std):
    m.eval();return torch.cat([m((b.cuda().float()-mean)/std).sigmoid().cpu() for b in x.reshape(-1,769).split(8192)]).reshape(len(x),1024)
def image_score(p):return p.topk(10,dim=1).values.mean(1)
def auc(y,s):
    y=np.asarray(y);s=np.asarray(s);a=s[y==1];b=s[y==0]
    return float(((a[:,None]>b)+.5*(a[:,None]==b)).mean())
def restore(prob,size):
    w,h=size;left,top,right,bottom=crop_box(size)
    box=[round(left/w*96),round(top/h*96),round(right/w*96),round(bottom/h*96)]
    x1,y1,x2,y2=box;out=torch.zeros(1,96,96)
    out[:,y1:y2,x1:x2]=F.interpolate(prob.reshape(1,1,32,32),size=(y2-y1,x2-x1),mode='bilinear',align_corners=False)[0]
    return out
