"""Predict which pixels are obscured. Train on controlled interventions only, plus pristine examples."""
from head09 import *
from evidence09 import geo_pack,metadata
def stripe(n,m):
    return nn.Sequential(unit(n,m),unit(m,m))
class Occluder(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=stripe(7,16);self.b=stripe(16,24);self.c=stripe(24,32)
        self.near=stripe(32+24,24)
        self.out=nn.Sequential(stripe(24+16,16),nn.Conv2d(16,1,1))
    def forward(self,x):
        rgb=x[:,1:4]
        d=(rgb-F.avg_pool2d(rgb,3,1,1,count_include_pad=False)).abs()*10
        a=self.a(torch.cat([(x-.4)*2,d],1))
        b=self.b(F.avg_pool2d(a,2))
        c=self.c(F.avg_pool2d(b,2))
        def cat(s,t):return torch.cat([s,F.interpolate(t,scale_factor=2.,mode='bilinear',align_corners=False)],1)
        return self.out(cat(a,self.near(cat(b,c)))).float()
def base(split):
    assert split in ['train','dev']
    names=sum([names9(split,k) for k in ['real','pair','pose']],[])
    x=[];b=[];z=[]
    for name in names:
        x.append(geo_pack(name)[0])
        meta,g,mask,_=metadata(name)
        b.append(torch.tensor(mask,device='cuda')[:,None])
        z.extend([r['arm'] if 'arm' in r else r['source'] for r in meta])
    return torch.cat(x),torch.cat(b),np.array(z)
@torch.no_grad()
def screen(net,x):
    return torch.cat([net(t).sigmoid() for t in x.split(64)])
def score_oc(net,data):
    x,y,z=data
    pred=screen(net.eval(),x)
    def evaluate(m):
        pa=(pred[m]>.5)
        tr=(y[m]>.5)
        ps=F.avg_pool2d(pred[m],5).flatten(1).amax(1)>.7
        ts=tr.flatten(1).any(1)
        return dict(iou=round(float((pa&tr).sum()/(pa|tr).sum().clamp_min(1)),4),
             tp=int((ps&ts).sum()),pos=int(ts.sum()),fp=int((ps&~ts).sum()),neg=int((~ts).sum()))
    return dict(camera=evaluate(z!='CAD'),cad=evaluate(z=='CAD'))
def train_veil():
    assert not (D9/'sealed.json').exists() and not (D9/'occlusion-model.json').exists()
    torch.manual_seed(97034);rng=np.random.default_rng(97034)
    torch.set_num_threads(3)
    x,y,z=base('train')
    val=base('dev')
    net=Occluder().cuda().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.012)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.002,total_steps=840)
    hist=[];best=-1.
    pos=torch.where(y.flatten(1).any(1))[0]
    neg=torch.where(~y.flatten(1).any(1))[0]
    print('training occlusion',len(pos),len(neg),flush=True)
    for k in range(840):
        net.train()
        p=pos[torch.randint(len(pos),(18,),device='cuda')]
        n=neg[torch.randint(len(neg),(10,),device='cuda')]
        ix=torch.cat([p,n])
        a=x[ix].clone();b=y[ix]
        if rng.uniform()<.5:a=a.flip(-1);b=b.flip(-1)
        if rng.uniform()<.5:a=a.transpose(2,3);b=b.transpose(2,3)
        a[:,1:]=(a[:,1:]*torch.empty_like(a[:,1:,:1,:1]).uniform_(.88,1.12)+torch.randn_like(a[:,1:])*.005).clamp(0,1)
        if rng.uniform()<.21:a[:,:1]=.5
        with torch.autocast('cuda',dtype=torch.bfloat16):
            q=net(a.contiguous(memory_format=torch.channels_last))
        pr=q.sigmoid()
        dice=1-(2*(pr*b).sum((2,3))+10)/((pr+b).sum((2,3))+10)
        loss=dice.mean()+F.binary_cross_entropy_with_logits(q,b,pos_weight=q.new_tensor(2.))
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();sch.step()
        if (k+1)%140==0:
            res=score_oc(net,val)
            value=sum(r['iou']-r['fp']/r['neg'] for r in res.values())
            hist.append(dict(step=k+1,dev=res,quality=value))
            if value>best:
                best=value;state={k:t.detach().cpu().contiguous().clone() for k,t in net.state_dict().items()}
            print('occlusion',k+1,res,flush=True)
    path=D9/'occlusion.safetensors'
    assert not path.exists()
    save_file(state,str(path))
    save09(D9/'occlusion-model.json',dict(log=hist,best=max(hist,key=lambda r:r['quality']),sha256=sha09(path),code=sha09(A/'veil09.py')))
def load_oc():
    p=D9/'occlusion.safetensors'
    assert sha09(p)==read09(D9/'occlusion-model.json')['sha256']
    m=Occluder()
    m.load_state_dict(load_file(str(p)))
    return m.cuda().eval()
if __name__=='__main__':train_veil()
