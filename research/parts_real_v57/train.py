"""GPU supervision on photographed parts, synthetic catalogue views and other real bricks."""
from collections import Counter
import copy
import hashlib
import time
import math
from PIL import Image
import torch
from torch.nn import functional as F
from acquire import CATALOG,HERE,R,read,write
from infer import PartNet,prep,normalize,multiview,decide

SEED=5709
IDS=list(CATALOG)

def images(rows):
    out=[]
    for r in rows:
        p=R/r["root"]/r["path"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=r["sha256"]:raise ValueError("Source pixel file changed")
        with Image.open(p) as image:out.append(prep(image))
    return torch.stack(out).cuda()

def metrics(rows,decisions):
    result=Counter()
    for r,decision in zip(rows,decisions):
        truth=r["part_id"]
        observed=decision["observed_design"]
        if truth in IDS:
            result["known"]+=1
            if observed==truth:result["correct"]+=1
            elif observed is not None:result["wrong"]+=1
            else:result["abstained"]+=1
            if decision["top_design"]==truth:result["top1_correct"]+=1
        else:
            result["outside"]+=1
            result["outside_accepted" if observed else "outside_rejected"]+=1
    return {k:result[k] for k in ("known","top1_correct","correct","wrong","abstained","outside","outside_accepted","outside_rejected")}

def gated_score(m):
    # Class-balanced utility across in-gallery and out-of-gallery inputs.
    return (m["correct"]-2*m["wrong"])/max(1,m["known"])-2*m["outside_accepted"]/max(1,m["outside"])

def calibrate(logits,rows):
    best=None
    for p in (.30,.45,.60,.75,.90):
        for margin in (.05,.15,.30):
            gate=dict(prob=p,margin=margin)
            m=metrics(rows,decide(logits,IDS,gate))
            key=(gated_score(m),m["correct"],-(m["outside_accepted"]+m["wrong"]),p,margin)
            if best is None or key>best[0]:best=(key,gate,m)
    return best

def augment(gray):
    x=normalize(gray)
    n=len(x)
    noise=lambda:torch.rand(n,device=x.device)
    angle=(torch.randint(4,(n,),device=x.device)*math.pi/2+(noise()-.5)*.45)
    scale=.82+.36*noise()
    c,s=angle.cos()*scale,angle.sin()*scale
    reflect=torch.where(noise()<.5,-1.,1.)
    affine=torch.stack((c*reflect,-s, .13*(noise()-.5),s*reflect,c,.13*(noise()-.5)),1).view(n,2,3)
    x=F.grid_sample(x,F.affine_grid(affine,x.shape,align_corners=False),padding_mode="border",align_corners=False)
    x=x*(.76+.48*noise())[:,None,None,None]+(.6*(noise()-.5))[:,None,None,None]
    return x

def sampling(real_train):
    roles=Counter((r["part_id"] if r["part_id"] in IDS else "unknown",r["role"]) for r in real_train)
    w=[]
    for r in real_train:
        p=r["part_id"] if r["part_id"] in IDS else "unknown"
        # Equal total weight per catalogue ID. With physical references, half goes to real.
        factors=[k for k in roles if k[0]==p]
        w.append((1.8 if p=="unknown" else 1.)/len(factors)/roles[p,r["role"]])
    return torch.tensor(w,device="cuda")

def main():
    if (HERE/"frozen.json").exists():raise FileExistsError("Frozen model already exists")
    torch.set_num_threads(2)
    all_rows=read(HERE/"manifest.json")
    tr=[r for r in all_rows if r["role"] in ("train","cad")]
    dv=[r for r in all_rows if r["role"]=="dev"]
    assert all(r["role"] not in ("test","old45") for r in tr+dv)
    x,xd=images(tr),images(dv)
    tar=torch.tensor([IDS.index(r["part_id"]) if r["part_id"] in IDS else len(IDS) for r in tr],device="cuda")
    w=sampling(tr)
    history=[]
    selected=None
    start=time.monotonic()
    for label,unfreeze,lr in (("last_stage",11,.00045),("last_four",9,.00032)):
        torch.manual_seed(SEED)
        net=PartNet(len(IDS)+1,pretrain=True).cuda()
        for block in net.features[:unfreeze]:block.requires_grad_(False)
        params=sum(p.numel() for p in net.parameters() if p.requires_grad)
        opt=torch.optim.AdamW([{"params":net.head.parameters(),"lr":.0012},{"params":net.features[unfreeze:].parameters(),"lr":lr}],weight_decay=.008)
        iterations=12
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=18*iterations,eta_min=.00004)
        for epoch in range(1,19):
            net.train()
            for block in net.features[:unfreeze]:block.eval()
            loss_sum=0.
            for _ in range(iterations):
                indices=torch.multinomial(w,48,replacement=True)
                logits=net(augment(x[indices]))
                loss=F.cross_entropy(logits,tar[indices],label_smoothing=.06)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                scheduler.step()
                loss_sum+=float(loss.detach())
            if epoch not in (6,12,18):continue
            net.eval()
            with torch.inference_mode():val=torch.cat([multiview(net,t) for t in xd.split(24)])
            score,gate,metric=calibrate(val,dv)
            key=(score[0],metric["correct"],metric["top1_correct"],-metric["outside_accepted"])
            history.append(dict(run=label,epoch=epoch,training_loss=loss_sum/iterations,trainable_parameters=params,
                                dev=metric,gate=gate,utility=score[0]))
            print(label,epoch,metric,gate,flush=True)
            if selected is None or key>selected[0]:
                selected=(key,copy.deepcopy({k:v.detach().cpu() for k,v in net.state_dict().items()}),history[-1])
    _,state,best=selected
    torch.save(state,HERE/"model.pt")
    write(HERE/"training.json",dict(seed=SEED,trained_on_device=torch.cuda.get_device_name(0),train=Counter(r["role"] for r in tr),
        dev=len(dv),history=history,winner=best,elapsed_seconds=time.monotonic()-start,optimizer_steps_each=18*12,runs=2,
        training_ids_with_photos=sorted({r["part_id"] for r in tr if r["role"]=="train" and r["part_id"] in IDS})))
    write(HERE/"frozen.json",dict(catalog=IDS,gate=best["gate"],model_sha256=hashlib.sha256((HERE/"model.pt").read_bytes()).hexdigest(),
        files={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ["train.py","infer.py","manifest.json","training.json"]},
        design="ImageNet MobileNetV3-Small, real-photo and CAD supervision, 4 rotation averaged inference",evaluation_scored=False))

if __name__=="__main__":main()
