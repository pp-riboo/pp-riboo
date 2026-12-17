"""Identity loss and paired shape similarity, using the existing RF-DETR and its own internal DINOv2."""
from frames20 import *
from pick18 import ranker18, optimizer_groups,runback,checked_run18
from safetensors.torch import load_file,save_file
import torch
from torch import nn
from torch.nn import functional as F
from collections import OrderedDict
import gc
FAMILY20=S20/'identity'
def init20():
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.manual_seed(SEED20);np.random.seed(SEED20)
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available()
def stretch20(gray):
    # Contrast normalization is computed on a single input, never with statistics from a test batch.
    dev,mu=torch.std_mean(gray,dim=(2,3),keepdim=True,unbiased=False)
    contrast=((gray-mu)*(.225/dev.clamp_min(.065))+.6).clamp(0.,1.)
    return .45*gray+.55*contrast
def train_aug20(gray):
    n=len(gray);dev=gray.device
    r=torch.rand((18,n),device=dev)
    angle=(r[0]-.5)*math.tau
    u=torch.cos(angle);v=torch.sin(angle)
    scale=(r[1]*.25+.878)
    a=scale*(.94+.12*r[2])
    m=torch.stack([a*u,-scale*v,(r[3]-.5)*.135,a*v,scale*u,(r[4]-.5)*.135],1).view(-1,2,3)
    grid=F.affine_grid(m,gray.shape,align_corners=False)
    gray=F.grid_sample(gray,grid,padding_mode='border',align_corners=False)
    r=r.view(18,n,1,1,1)
    soft=F.avg_pool2d(gray,5,1,2,count_include_pad=False)
    gray=gray+(soft-gray)*torch.where(r[5]<.38,r[6]*1.15,-.40*r[6])
    gray=torch.where(r[7]<.095,1.-gray,gray)
    gray=(gray-.5)*(.71+.65*r[8])+.335+.33*r[9]
    gray=gray+F.interpolate(torch.randn(n,1,4,4,device=dev),size=gray.shape[-2:],mode='bilinear',align_corners=False)*r[10]*.059
    gray=gray+torch.randn_like(gray)*r[11]*.027
    # Partially hide just a small rectangle. Other parts in a real assembly are harder than this.
    g=grid.permute(3,0,1,2).unsqueeze(2)
    block=((g[0]-(r[12]-.5)*1.5).abs()<.08+.18*r[13])&((g[1]-(r[14]-.5)*1.5).abs()<.06+.18*r[15])
    return torch.where((r[16]<.18)&block,.15+.7*r[17],gray).clamp(0,1)
def input20(x,training=False):
    assert x.ndim==3 and x.shape[1:]==(192,192)
    y=x[:,None].float()/255.
    if training:y=train_aug20(y)
    y=stretch20(y)
    return (y-y.new_tensor([.485,.456,.406])[None,:,None,None])/y.new_tensor([.229,.224,.225])[None,:,None,None]
class Features20:
    def __init__(self,net):
        self.net=net.eval()
    def __call__(self,x):
        images={}
        def hook(mod,ins,out):
            images['target']=out[-1]
            images['mid']=out[1]
        h=self.net.backbone[0].encoder.register_forward_hook(hook)
        try:
            with torch.autocast('cuda',dtype=torch.bfloat16):proj=runback(self.net,x)
        finally:h.remove()
        assert proj.shape[1:]==(256,16,16)
        final=images['target'];mid=images['mid']
        assert final.shape[1:]==mid.shape[1:]==(384,16,16)
        return proj,final,mid
def unit20(x):return F.normalize(x.float(),dim=1,eps=1e-6)
def summary20(feats):
    stack=[]
    for x in feats:
        sd,mean=torch.std_mean(x.float(),dim=(2,3),unbiased=False)
        stack.extend([unit20(mean),unit20(sd)*.55])
    return unit20(torch.cat(stack,1))
class Identity20(nn.Module):
    def __init__(self,count=256):
        super().__init__()
        self.pool=nn.Sequential(nn.Conv2d(1024,224,1,bias=False),nn.BatchNorm2d(224),nn.GELU(),
            nn.Conv2d(224,224,3,padding=1,groups=224,bias=False),nn.BatchNorm2d(224),nn.GELU(),
            nn.Conv2d(224,192,1,bias=False),nn.BatchNorm2d(192),nn.GELU())
        self.focus=nn.Conv2d(192,1,1,bias=False)
        self.global_proj=nn.Sequential(nn.Linear(2048,384,bias=False),nn.BatchNorm1d(384),nn.GELU())
        self.bridge=nn.Sequential(nn.Linear(768,448,bias=False),nn.BatchNorm1d(448),nn.GELU(),
             nn.Dropout(.08),nn.Linear(448,256,bias=False),nn.BatchNorm1d(256))
        self.codebook=nn.Parameter(torch.randn(count,256)*.04)
        self.shape=nn.Linear(256,3)
    def forward(self,z):
        # Normalize the projected pyramid and the transformer taps per location.
        b=torch.cat([unit20(x)*math.sqrt(x.shape[1])for x in z],1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p=self.pool(b)
            logits=self.focus(p).flatten(2)
        f=p.float().flatten(2)
        a=.75*logits.float().softmax(2)+(.25/f.shape[-1])
        mean=(a*f).sum(2)
        rms=((a*f.square()).sum(2)-mean.square()).clamp_min(1.e-5).sqrt()
        global_raw=summary20(z)
        token=self.global_proj(35.*global_raw)
        t=self.bridge(torch.cat([mean,rms,token],1))
        descriptor=unit20(t)
        return dict(raw=global_raw,value=descriptor,cls=descriptor@unit20(self.codebook).T,geometry=self.shape(t))
def loss20(res,y,truth):
    d=res['value'];n=len(d);eye=torch.eye(n,dtype=torch.bool,device=d.device)
    eq=(y[:,None]==y[None,:])&~eye
    # Same index modulo half the batch is always a cross-view positive.
    relative=(d@d.T/.081).masked_fill(eye,-1000.)
    lp=relative.log_softmax(1)
    contrast=-((lp*eq).sum(1)/eq.sum(1).clamp_min(1)).mean()
    classification=F.cross_entropy(24.*res['cls'],y,label_smoothing=.025)
    structure=F.smooth_l1_loss(res['geometry'],truth[y],beta=.50)
    loss=.67*classification+.30*contrast+.12*structure
    return loss,torch.stack([loss.detach(),classification.detach(),contrast.detach(),structure.detach(),(res['cls'].argmax(1)==y).float().mean().detach()])
def dimensions20():
    result=[]
    for k in roster20('train'):
        xyz=prep20(k)[0]
        v=np.sort(np.ptp(xyz,0).astype('d'))
        result.append([np.log(v[0]/v[2]),np.log(v[1]/v[2]),np.log(v[-1])])
    x=np.array(result,dtype='f')
    return torch.as_tensor((x-x.mean(0))/x.std(0).clip(.01,None),device='cuda')
def reference20(neutral=False):
    core,_=ranker18('joint')
    torch.manual_seed(SEED20)
    return Features20(core),None if neutral else Identity20(len(roster20('train'))).cuda()
@torch.no_grad()
def encode20(wrapper,head,images,modes=1,size=80):
    if head is not None:head.eval()
    row=defaultdict(list)
    for start in range(0,len(images),size):
        a=images[start:start+size]
        if isinstance(a,np.ndarray):a=torch.from_numpy(np.array(a)).cuda()
        for i in range(modes):
            view=a if i==0 else torch.rot90(a,i,(1,2))
            z=wrapper(input20(view))
            scores={'raw':summary20(z)}if head is None else head(z)
            for k,v in scores.items():
                if k=='geometry':continue
                row[k,i].append(v.cpu())
    return {k:torch.stack([torch.cat(row[k,i])for i in range(modes)],1)for k,i in list(row)if i==0}
def smoke20():
    init20();wrapper,model=reference20()
    params=optimizer_groups(wrapper.net,model,True)
    a,labels,_=load20('train');x=torch.as_tensor(np.array(a[:6]),device='cuda').repeat(2,1,1)
    y=torch.tensor([roster20('train').index(k)for k in labels[:6]]*2,device='cuda')
    feats=wrapper(input20(x,True));out=model(feats)
    loss,stats=loss20(out,y,dimensions20())
    loss.backward()
    print('backprop test',stats.tolist(),[(len(group),sum(w.numel()for w in group),sum(w.grad is not None and w.grad.abs().max().item()>0 for w in group))for group in params])
    for w in sum(params,[]):assert w.grad is not None and torch.isfinite(w.grad).all()
    print({k:list(q.shape)for k,q in encode20(wrapper,model,x,4).items()})
if __name__=='__main__':smoke20()
