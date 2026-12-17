"""Fit the existing RF + internal DINO silhouette decoder only on matched training families."""
from camera10 import *
from rf09 import load9,runback,normalize,cuda,torch,F,Silhouette,D9
from safetensors.torch import save_file,load_file
def decoder10():
    info=read09(T/'silhouette.json')
    assert sha09(T/'silhouette.safetensors')==info['sha']
    layer=Silhouette()
    layer.load_state_dict(load_file(str(T/'silhouette.safetensors')))
    return layer.cuda().eval()
@torch.no_grad()
def encode(net,x):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        tok=runback(net,x)
    return tok.half().contiguous()
@torch.no_grad()
def inspect_frame(net,head,frames):
    probs=[]
    for i in range(0,len(frames),12):
        x=normalize(frames[i:i+12])
        tok=encode(net,x)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            pr=head(x,tok)
        probs.append(pr.float().sigmoid())
    return torch.cat(probs)[:,0]
def labels(net,split):
    assert split in ('train','dev')
    out=[]
    for n,im,y in read_bank(split):
        x=normalize(im);m=F.avg_pool2d(cuda(y)[:,None],2)
        t=torch.cat([encode(net,part)for part in x.split(10)])
        out.append((x.half(),t,m.half()))
    return tuple(map(torch.cat,zip(*out)))
def quality(pred,y):
    y=y>.5;hit=(pred&y).sum((1,2,3)).float()
    scores=hit/(pred|y).sum((1,2,3)).clamp_min(1)
    return dict(iou=round(float(scores.mean()),6),minimum=round(float(scores.min()),6),below_50=int((scores<.5).sum()),n=len(y))
@torch.no_grad()
def validation(head,dev):
    x,t,y=dev
    with torch.autocast('cuda',dtype=torch.bfloat16):
        pred=torch.cat([head.eval()(a.float(),b)for a,b in zip(x.split(12),t.split(12))])>0
    return quality(pred,y)
def train_fg():
    assert not (T/'silhouette.json').exists()
    net,head=load9();net.requires_grad_(False)
    torch.manual_seed(PLAN['seed']);rng=np.random.default_rng(PLAN['seed'])
    x,t,y=labels(net,'train');dev=labels(net,'dev');del net
    base=validation(head,dev)
    print('base',base,len(x),flush=True)
    epochs=10;bs=12;lr=.00086
    opt=torch.optim.AdamW(head.parameters(),lr=lr,weight_decay=.016)
    schedule=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=lr,total_steps=((len(x)+bs-1)//bs)*epochs,pct_start=.1)
    best=-1;hist=[]
    for ep in range(epochs):
        head.train()
        for ids in torch.randperm(len(x),device='cuda').split(bs):
            a,b,m=x[ids].float(),t[ids],y[ids].float()
            for axis in (2,3):
                if rng.random()<.5:a=a.flip(axis);b=b.flip(axis);m=m.flip(axis)
            if rng.random()<.35:a=a.transpose(2,3);b=b.transpose(2,3);m=m.transpose(2,3)
            a=a*(1+.11*torch.randn((len(b),1,1,1),device='cuda'))+.16*torch.randn((len(b),3,1,1),device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=head(a,b).float()
            pr=logits.sigmoid()
            dice=1-(2*(m*pr).sum((1,2,3))+5)/((m+pr).sum((1,2,3))+5)
            loss=F.binary_cross_entropy_with_logits(logits,m)*2.8+dice.mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
            opt.step();schedule.step()
        q=validation(head,dev);hist.append(q)
        if q['iou']>best:
            best=q['iou'];weights={k:w.cpu().contiguous()for k,w in head.state_dict().items()};pick=ep+1
        if ep%2 or not ep:print('epoch',ep+1,q,flush=True)
    path=T/'silhouette.safetensors'
    assert not path.exists()
    save_file(weights,str(path))
    original=load_file(str(D9/'silhouette.safetensors'))
    count=sum(int(not torch.equal(v,original[k]))for k,v in weights.items())
    out=dict(parent=sha09(D9/'detector.safetensors'),decoder=sha09(D9/'silhouette.safetensors'),changed=count,
        sha=sha09(path),before=base,after=hist[pick-1],epochs=epochs,selected=pick,training_rgb=len(x),updates=schedule.last_epoch,
        history=hist,train_sha=sha09(T/'train-rgb.json'),dev_sha=sha09(T/'dev-rgb.json'))
    assert validation(decoder_from(weights),dev)==hist[pick-1] and count>0
    frozen_file(T/'silhouette.json',out)
    print('verified',pick,count,out['updates'],flush=True)
def decoder_from(weights):
    m=Silhouette().cuda();m.load_state_dict(weights);return m.eval()
if __name__=='__main__':train_fg()
