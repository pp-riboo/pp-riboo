"""Supervised RF-DETR masks + DINOv2 foreground decoder. Detector stays single-class."""
from detector08 import old,prior_samples,get08,J as J8
from train import *
from sources09 import D9,plan9,normal_views
from torch import nn
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list as nested
def begin9():
    seed()
    torch.manual_seed(plan9['seed']);random.seed(plan9['seed']);np.random.seed(plan9['seed'])
    torch.backends.cudnn.benchmark=False
    assert sha(J8/'detector.safetensors')==read(J8/'detector.json')['sha256']
def cuda(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
def runback(net,x):
    return net.backbone(nested(x))[0][0].tensors
def unnorm(x):
    return x*x.new_tensor([.229,.224,.225])[None,:,None,None]+x.new_tensor([.485,.456,.406])[None,:,None,None]
class Silhouette(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.Conv2d(256,64,1),nn.GroupNorm(8,64),nn.GELU(),
                         nn.Conv2d(64,32*9,3,padding=1),nn.PixelShuffle(3))
        self.local=nn.Sequential(nn.Conv2d(35,32,3,padding=1),nn.GroupNorm(4,32),nn.GELU(),
                         nn.Conv2d(32,16,3,padding=1),nn.GELU(),nn.Conv2d(16,4,1),nn.PixelShuffle(2))
    def forward(self,x,tokens):
        return self.local(torch.cat([self.project(F.normalize(tokens.float(),dim=1)*16),F.avg_pool2d(x,4)],1))
class Sim:
    def __init__(self,cats,backgrounds,step):
        views=[]
        for c in cats:
            rgb,m,_,_=normal_views(c)
            views.append(np.concatenate([rgb[::step],m[::step,:,:,None]*255],axis=-1))
        self.pool=torch.from_numpy(np.concatenate(views)).cuda().permute(0,3,1,2)
        self.bg=torch.from_numpy(np.stack(backgrounds)).cuda().permute(0,3,1,2)
    @torch.no_grad()
    def sample(self,ix):
        n=len(ix)
        pool=self.pool[ix].float()/255
        col=pool[:,:3];alpha=pool[:,3:]
        def u(*shape):return torch.rand((n,*shape),device='cuda')
        a=(u()-.5)*6.28;ca=torch.cos(a);sa=torch.sin(a)
        k=.85+1.1*u()
        t=torch.stack([k*ca,k*sa,.37*(u()-.5),-k*sa,k*ca,.37*(u()-.5)],1).reshape(n,2,3)
        grid=F.affine_grid(t,(n,4,384,384),align_corners=False)
        # Foreground alpha via published renderer background. No real photo used as its own target.
        obj=F.grid_sample(torch.cat([col*alpha,alpha],1),grid,align_corners=False)
        a=obj[:,3:]
        bg=F.interpolate(self.bg[torch.randint(len(self.bg),(n,),device='cuda')].float()/255,384,mode='bilinear',align_corners=False)
        plain=u(3,1,1)*.85+.12
        bg=torch.where(u(1,1,1)<.32,plain,bg)
        # Random black/white squares and holes as distractors, not taken from the external tests.
        tiles=u(1,8,8)
        z=F.interpolate((tiles<.10).float(),384,mode='nearest')
        core=F.max_pool2d(-z,17,1,8).neg()
        bg=torch.where((z>0)&(u(1,1,1)<.36),.08+core*.83,bg)
        shadow=F.avg_pool2d(a,13,1,6).roll((6,4),dims=(2,3))
        col=obj[:,:3]*(.76+u(1,1,1)*.58)*(.90+u(3,1,1)*.2)
        col=col+(u(1,1,1)-.35)*.15*a
        img=col+bg*(1-a)*(1-shadow*.38)
        blur=F.avg_pool2d(img,5,1,2)
        w=u(1,1,1)
        img=(img*(1-w)+blur*w+torch.randn_like(img)*.018).clamp(0,1)
        return (img-cuda([.485,.456,.406])[None,:,None,None])/cuda([.229,.224,.225])[None,:,None,None],a
def sil_loss(logits,y):
    soft=F.avg_pool2d(y,2)
    prob=logits.float().sigmoid()
    dice=1-(2*(soft*prob).sum((2,3))+1)/((soft+prob).sum((2,3))+1)
    return dice.mean()+F.binary_cross_entropy_with_logits(logits.float(),soft)
@torch.no_grad()
def infer9(net,head,x):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        tokens=runback(net,x)
        logits=head(x,tokens)
    return logits.float().sigmoid(),F.normalize(tokens.float(),dim=1)
@torch.no_grad()
def iou9(net,head,x,y):
    inter=total=0
    for i in range(0,len(x),8):
        v,_=infer9(net,head,x[i:i+8])
        a=v>.5;b=F.avg_pool2d(y[i:i+8],2)>.5
        inter+=(a&b).sum().item();total+=(a|b).sum().item()
    return round(inter/max(total,1),6)
def train9():
    begin9()
    assert not (D9/'rf.json').exists()
    path=J8/'detector.safetensors'
    student,crit=model(path)
    teacher=get08().backbone.eval().requires_grad_(False)
    head=Silhouette().cuda()
    tr=old('train')[0];dv=old('dev')[0]
    comet=load('dev')[0];stable=prior_samples('dev')[0]
    bg=[s['rgb'][:72,:72] for s in tr if s['meta']['kind'] in ('manual','manual_aug') and not s['mask'][:72,:72].any()]
    assert len(bg)>20
    sim=Sim(plan9['train'],bg,1)
    synthetic=Sim(plan9['dev'],bg,7)
    vr=normalize([q['rgb'] for q in dv]);yr=cuda(np.stack([q['mask']>0 for q in dv]))[:,None]
    vs,ys=synthetic.sample(torch.arange(len(synthetic.pool),device='cuda'))
    del synthetic
    low=[];high=[];prefix='backbone.0.encoder.'
    for n,p in student.named_parameters():
        if n.startswith(prefix):
            p.requires_grad_(any('.layer.'+str(i)+'.' in n for i in (9,10,11)) or '.layernorm.' in n)
            if p.requires_grad:low.append(p)
        elif p.requires_grad:high.append(p)
    assert sum(v.numel() for v in low)==5326464
    init={n:v.detach().cpu().clone() for n,v in student.named_parameters() if v.requires_grad}
    groups=[low,high,list(head.parameters())]
    rates=[.000001,.000008,.0012]
    opt=torch.optim.AdamW([dict(params=k,lr=v) for k,v in zip(groups,rates)],weight_decay=.001)
    epochs=4;steps=0;total=epochs*len(tr)//4
    best=None;hist=[];start=time.perf_counter()
    simorder=torch.randperm(len(sim.pool),device='cuda')
    cursor=0
    print('CUDA',len(tr),'masks',len(simorder),'normal renders',len(bg),'backgrounds',flush=True)
    for ep in range(1,epochs+1):
        student.train();head.train()
        for layer in student.modules():
            if isinstance(layer,torch.nn.modules.batchnorm._BatchNorm):layer.eval()
        hooks=[]
        handle=student.backbone.register_forward_hook(lambda mod,x,out:hooks.append((x[0],out[0][0].tensors)))
        order=np.random.permutation(len(tr));logs=[]
        for j in range(0,len(tr),4):
            batch0=[tr[i] for i in order[j:j+4]]
            x,t=batch(batch0);steps+=1
            if cursor+10>len(simorder):
                assert cursor==len(simorder)
                simorder=torch.randperm(len(sim.pool),device='cuda');cursor=0
            sx,sy=sim.sample(simorder[cursor:cursor+10]);cursor+=10
            factor=min(1,steps/30)*(.12+.88*.5*(1+math.cos(math.pi*steps/total)))
            for g,lr in zip(opt.param_groups,rates):g['lr']=lr*factor
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                out=student(x);inp,token=hooks.pop()
                terms=crit(out,t)
                task=sum(v*crit.weight_dict[k] for k,v in terms.items() if k in crit.weight_dict)
                with torch.no_grad():ref=teacher(inp)[0][0].tensors
                normal=runback(student,sx);hooks.pop()
                pred=head(torch.cat([sx,x]),torch.cat([normal,token]))
            truth=torch.stack([a['masks'].any(0) for a in t])[:,None].float()
            fg=sil_loss(pred,torch.cat([sy,truth]))
            kd=(1-F.cosine_similarity(token.float(),ref.float(),dim=1)).mean()
            loss=task+3*fg+6*kd
            loss.backward()
            torch.nn.utils.clip_grad_norm_(low+high,.1,error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step();logs.append([task.item(),fg.item(),kd.item()])
            if steps in (1,10) or steps%80==0:print('update',steps,'loss',np.round(np.mean(logs[-20:],0),4).tolist(),flush=True)
            del inp,out,terms,pred,loss,fg,task,kd,token,ref,normal
        handle.remove();student.eval();head.eval()
        ir=iou9(student,head,vr,yr);isim=iou9(student,head,vs,ys)
        scores=[validate(student,a,[.35])[.35] for a in [dv,comet,stable]]
        quality=sum(v['f1']*w for v,w in zip(scores,[.5,.25,.25]))
        value=quality+.25*ir+.20*isim
        changed=[n for n,p in student.named_parameters() if n in init and not torch.equal(init[n],p.detach().cpu())]
        dino=sum(n.startswith(prefix) for n in changed)
        assert dino==56 and len(changed)>56
        row=dict(epoch=ep,loss=np.mean(logs,0).tolist(),fg_real=ir,fg_sim=isim,dev=scores,mask_f1=quality,utility=value,dino=dino,changed=len(changed))
        print('dev',ep,ir,isim,quality,'seconds',round(time.perf_counter()-start),flush=True)
        hist.append(row)
        if best is None or best['utility']<value:
            best=row
            save_file({n:p.detach().cpu().contiguous().clone() for n,p in student.state_dict().items()},str(D9/'detector.safetensors'))
            save_file(head.state_dict(),str(D9/'silhouette.safetensors'))
    save(D9/'rf.json',dict(history=hist,selected=best,steps=steps,epochs=epochs,rates=rates,backgrounds=len(bg),simulated_unique=len(sim.pool),
        sim_views_processed=steps*10,code=sha(A/'rf09.py'),protocol=sha(A/'protocol09.json'),parent=sha(path),
        weights={n:sha(D9/n) for n in ['detector.safetensors','silhouette.safetensors']},automated_approval=False))
def load9():
    begin9()
    meta=read(D9/'rf.json')
    assert meta['code']==sha(A/'rf09.py') and meta['protocol']==sha(A/'protocol09.json')
    for k,v in meta['weights'].items():assert sha(D9/k)==v
    net=model(D9/'detector.safetensors')[0].eval();head=Silhouette()
    head.load_state_dict(load_file(str(D9/'silhouette.safetensors')))
    return net,head.cuda().eval()
if __name__=='__main__':train9()
