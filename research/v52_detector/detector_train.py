"""Train dense center/box head independently of the CAD candidate selector."""
import argparse
from collections import Counter
import hashlib
from runtime52 import ROOT, RESEARCH, np, torch, F, cv2, tensor, setup, write, read, sha, DenseHead, pyramid, shared
from runtime51 import ProposalMatcher51
from data52 import scene_records, read_rgb

def targets(record):
    size=32
    heat=np.zeros((size,size),np.float32)
    regs=np.zeros((4,size,size),np.float32)
    valid=np.zeros((size,size),bool)
    yy,xx=np.indices((size,size))
    for obj in record["objects"]:
        b=np.array(obj["box"])*np.array([size/record["width"],size/record["height"]]*2)
        center=(b[:2]+b[2:])/2
        x,y=np.minimum(center.astype(int),size-1)
        dims=np.maximum(b[2:]-b[:2],.25)
        radius=max(.65,min(3.,min(dims)/6))
        signal=np.exp(-((xx-x)**2+(yy-y)**2)/(2*radius**2))
        heat=np.maximum(heat,signal.astype(np.float32))
        valid[y,x]=True
        regs[:,y,x]=np.r_[center-[x,y],np.log(dims)]
    return heat,regs,valid


def features(rows,query):
    fine,coarse,heat,boxes,valid=[],[],[],[],[]
    for i in range(0,len(rows),12):
        chunk=rows[i:i+12]
        imgs=torch.stack([tensor(cv2.resize(read_rgb(r),(256,256))) for r in chunk]).cuda()
        f,c=pyramid(query,imgs)
        fine.append(f.half().cpu());coarse.append(c.half().cpu())
        for r in chunk:
            h,b,v=targets(r);heat.append(h);boxes.append(b);valid.append(v)
    return torch.cat(fine),torch.cat(coarse),*[torch.from_numpy(np.stack(v)) for v in (heat,boxes,valid)]


def loss(raw,truth,boxes,valid,exhaustive):
    logits=raw[:,0]
    prob=logits.sigmoid()
    pos=F.softplus(-logits)*(1-prob).pow(2)*valid
    neg=F.softplus(logits)*prob.pow(2)*(1-truth).pow(4)*(~valid)
    # Unknown objects in sparsely annotated public photographs cannot be negatives.
    neg=neg*exhaustive[:,None,None]
    cls=(pos.sum((1,2))+neg.sum((1,2)))/valid.sum((1,2)).clamp_min(1)
    pred=torch.cat((raw[:,1:3].sigmoid(),raw[:,3:]),dim=1)
    reg=(F.smooth_l1_loss(pred,boxes,reduction="none").sum(1)*valid).sum((1,2))/valid.sum((1,2)).clamp_min(1)
    return (cls+2*reg).mean()


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--warmup",action="store_true");args=ap.parse_args()
    path=ROOT/("detector-warmup.pt" if args.warmup else "detector.pt")
    assert not path.exists() and not (ROOT/"frozen.json").exists()
    setup(5201)
    rows=scene_records(include_external=not args.warmup, boxes_only=True)
    if not args.warmup:
        assert any(r["domain"]=="real_multi_assembly" and r["split"]=="train" for r in rows)
    training=[r for r in rows if r["split"]=="train"]
    selection=[r for r in rows if r["split"]=="selection"]
    train=training+selection
    mark="warmup" if args.warmup else "final"
    write(ROOT/(mark+"-sources.json"),train)
    parent=ProposalMatcher51(preparing=True)
    fine,coarse,h,regs,valid=features(train,parent.query)
    del parent
    torch.cuda.empty_cache()
    labeled=torch.tensor([r["exhaustive"] for r in train],dtype=torch.float)
    head=DenseHead().cuda()
    epochs=16 if args.warmup else 8
    if not args.warmup:
        head.load_state_dict(torch.load(ROOT/"detector-warmup.pt",weights_only=True)["state"])
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001 if args.warmup else .00035,weight_decay=.001)
    initial={k:v.detach().cpu().clone() for k,v in head.named_parameters()}
    extras=[i for i,r in enumerate(training) if r["domain"]=="real_multi_assembly"]
    history=[];best=float("inf");steps=0
    def run(ids):
        pred=head(fine[ids].cuda(),coarse[ids].cuda())
        return loss(pred,h[ids].cuda(),regs[ids].cuda(),valid[ids].cuda(),labeled[ids].cuda())
    for ep in range(1,epochs+1):
        head.train()
        ids=torch.cat((torch.arange(len(training)),torch.tensor(extras * min(8,max(1,50//max(1,len(extras)))),dtype=torch.long)))
        losses=[]
        for b in ids[torch.randperm(len(ids))].split(20):
            value=run(b)
            optimizer.zero_grad(set_to_none=True);value.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),3.);optimizer.step()
            losses.append(float(value));steps+=1
        head.eval()
        with torch.inference_mode():
            chunk=(torch.arange(len(training),len(train))).split(20)
            dev=sum(float(run(b))*len(b) for b in chunk)/len(selection)
        history.append(dict(epoch=ep,train=float(np.mean(losses)),dev=dev))
        if dev<best:
            best=dev
            torch.save(dict(state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},epoch=ep),path)
        if ep%4==0: print(mark,ep,round(dev,3),flush=True)
    saved=torch.load(path,weights_only=True)["state"]
    changed=[k for k,v in initial.items() if not torch.equal(saved[k],v)]
    assert changed
    write(ROOT/(mark+"-training.json"),dict(epochs=epochs,steps=steps,history=history,train_images=len(training),train_objects=sum(len(r["objects"]) for r in training),
          train_domains=Counter(r["domain"] for r in training),selected_epoch=torch.load(path,weights_only=True)["epoch"],
          changed_tensors=changed,parameters=sum(p.numel() for p in head.parameters()),gpu=torch.cuda.get_device_name(),
          trainable="dense fusion center/width/height head",sources_sha256=sha(ROOT/(mark+"-sources.json")),model_sha256=sha(path)))
    print(mark,"DONE",steps,flush=True)

if __name__=="__main__":
    main()

