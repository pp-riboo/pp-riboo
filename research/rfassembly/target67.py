"""On-device experiment. A target foreground and separate any-brick readout on v26 internal DINOv2 feature maps."""
from source67 import *
from fit28 import torch,nn,F,Body28,branch28,blocks28,standard28,latest28,digest28,seed25,raw28
from safetensors.torch import save as safebytes,load_file
ROOT=S/'target'
CFG=dict(batch=16,epochs=6,lr=.00064,seed=671126,choose='highest development utility, earliest tie',automatic=False,
         mask='31146 vs other foreground with centers and independent any-brick channel. 96x96. No observed steps or bounding boxes from tests.')
class Target(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce=nn.Sequential(branch28(1024,144,1),Body28(144),Body28(144))
        self.up=nn.Sequential(nn.Conv2d(144,432,1),nn.PixelShuffle(3),nn.GroupNorm(8,48),nn.SiLU())
        self.pixels=nn.Sequential(branch28(3,24,5,2),branch28(24,32,3,2),Body28(32))
        self.out=nn.Sequential(branch28(80,64),Body28(64),Body28(64),nn.Conv2d(64,4,1))
    def forward(self,x,a):
        return self.out(torch.cat([self.up(self.reduce(a)),self.pixels(x)],1)).float()
def fields(net,head,im):
    x=standard28(im)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        a=blocks28(net,x)
        out=head(x,a)
    return out
def open_data(z):
    info=rd(S/'mixed'/(z+'.json'))
    d=[]
    for k,h in sorted(info['shards'].items()):
        p=S/'mixed'/z/k
        assert h==filehash(p)
        a=np.load(p,allow_pickle=False,mmap_mode='r')
        d.extend(a)
    assert len(d)==info['n'];return d
def convert(a,aug):
    f=torch.as_tensor(np.stack(a),device='cuda').permute(0,3,1,2)
    n=len(a)
    if aug:
        flip=torch.rand((n,1,1,1),device='cuda')
        f=torch.where(flip<.5,f,f.flip(3))
    im=f[:,:3].float()/255.
    if aug:
        zero=im.amax(1,keepdim=True)==0
        adj=torch.rand((n,7,1,1),device='cuda')
        im=im.pow(.73+.56*adj[:,0:1])*(.83+.34*adj[:,1:4])+.14*(adj[:,4:7]-.5)
        im=im.clip(0,1).masked_fill(zero,0.)
    mask=f[:,3:]
    y=F.avg_pool2d(torch.cat([mask>200,mask>1],1).float(),4)
    return im,y
def objective(pred,y):
    t=pred[:,:2]
    p=t.sigmoid()
    hard=(y[:,1:2]-y[:,:1]).clip(0,1)
    w=1.+5.*y+torch.cat([hard*1.8,hard*0.],1)
    ce=(w*F.binary_cross_entropy_with_logits(t,y,reduction='none')).mean((2,3))
    dice=1.-(2.*(p*y).sum((2,3))+2.)/((p+y).sum((2,3))+2.)
    yy,xx=torch.meshgrid(torch.linspace(-1.,1.,96,device=t.device),torch.linspace(-1.,1.,96,device=t.device),indexing='ij')
    grid=torch.stack([xx,yy])[None]
    m=y[:,:1]
    center=(m*grid).sum((2,3),keepdim=True)/m.sum((2,3),keepdim=True).clamp_min(1.)
    off=F.smooth_l1_loss(pred[:,2:],center-grid,reduction='none',beta=.14)
    distances=(off*m).sum((1,2,3))/m.sum((1,2,3)).clamp_min(1.)
    return ((ce+dice)*p.new_tensor([1.,.32])).sum(1).mean()+.32*distances.mean()
@torch.inference_mode()
def assess(net,branch,ds):
    branch.eval();x=[];h=[];areas=[]
    for a in range(0,len(ds),16):
        im,y=convert(ds[a:a+16],False)
        pred=fields(net,branch,im)[:,0].sigmoid()
        seen=pred>.5;expected=y[:,0]>.45
        inter=(seen&expected).sum((1,2));den=(seen|expected).sum((1,2)).clamp_min(1)
        x.extend((inter/den).tolist());h.extend((pred>.65).sum((1,2)).tolist())
        areas.extend(expected.sum((1,2)).tolist())
    iou=np.asarray(x);idx=np.arange(len(ds))%8;areas=np.asarray(areas)
    assert (areas[idx==7]==0).all()and(areas[idx!=7]>0).all()
    val=[np.mean(iou[idx==j]) for j in range(7)]
    negative=np.mean(np.asarray(h)[idx==7]<24)
    return dict(utility=round(float(.80*np.mean(val)+.20*negative),6),foreground=float(np.mean(val)),
                by_mode=np.round(val,5).tolist(),negative_clean=float(negative))
def settings():
    return dict(plan=CFG,inputs={n:filehash(S/'mixed'/(n+'.json'))for n in ['train','dev','recipe']},
                signature=src('target67','scenes67','fit28','dense28'),prior=filehash(P/'v28/readout/result.json'))
def restore():
    q=rd(ROOT/'selected.json')
    assert q['settings']==settings() and q['pick']==max(q['epochs'],key=lambda z:z['score']['utility'])
    v=q['pick'];p=ROOT/v['file']
    assert filehash(p)==v['sha']
    b=Target().cuda()
    b.load_state_dict(load_file(str(p)))
    assert digest28(b)==v['tensors']
    return b.eval()
def train():
    if (ROOT/'selected.json').exists():restore();return
    tic=time.perf_counter();seed25(CFG['seed'])
    w=latest28();net=w.net.eval().requires_grad_(False)
    torch.manual_seed(CFG['seed'])
    b=Target().cuda()
    b.reduce.load_state_dict(w.branch.input.state_dict())
    b.up.load_state_dict(w.branch.tokens.state_dict())
    frozen=digest28(net);before=digest28(b)
    save(ROOT/'basis.json',dict(settings=settings(),encoder=frozen,before=before,trainable=sum(p.numel()for p in b.parameters())))
    dev=open_data('dev');tr=open_data('train');batch=CFG['batch']
    epochs=CFG['epochs'];updates=epochs*math.ceil(len(tr)/batch)
    opt=torch.optim.AdamW(b.parameters(),lr=CFG['lr'],weight_decay=.015)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,CFG['lr'],total_steps=updates,pct_start=.12,final_div_factor=16.)
    print('ready CUDA',len(tr),len(dev),'steps',updates,flush=True)
    history=[];step=0
    for ep in range(1,epochs+1):
        order=np.random.default_rng(CFG['seed']+ep*173).permutation(len(tr))
        torch.manual_seed(CFG['seed']+ep*113)
        total=torch.zeros((),device='cuda');b.train()
        for j in range(0,len(tr),batch):
            im,y=convert([tr[i]for i in order[j:j+batch]],True)
            opt.zero_grad(set_to_none=True)
            loss=objective(fields(net,b,im),y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(b.parameters(),1.,error_if_nonfinite=True)
            opt.step();sched.step();step+=1
            total+=loss.detach()*len(im)
            if step%132==0:print(step,round(float(total)/(j+len(im)),4),round(time.perf_counter()-tic),'s',flush=True)
        scores=assess(net,b,dev);weights=digest28(b)
        assert frozen==digest28(net)and weights!=before
        out=ROOT/(f'epoch{ep}.safetensors')
        write(out,safebytes(raw28(b)))
        rec=dict(epoch=ep,score=scores,updates=step,loss=float(total)/len(tr),file=out.name,sha=filehash(out),tensors=weights)
        history.append(rec);save(out.with_suffix('.json'),rec)
        print('dev',ep,scores,round(time.perf_counter()-tic),'s',flush=True)
    choice=max(history,key=lambda h:h['score']['utility'])
    assert step==updates
    save(ROOT/'selected.json',dict(pick=choice,epochs=history,settings=settings(),automatic=False))
    replay=assess(net,restore(),dev)
    assert replay==choice['score']
    save(ROOT/'check.json',dict(replayed=replay,weights=filehash(ROOT/choice['file']),unchanged=digest28(net)==frozen))
    print('reloaded',choice['epoch'],replay,flush=True)
if __name__=='__main__':train()
