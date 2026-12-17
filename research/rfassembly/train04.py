from train import *
from evaluate import verify
from build04 import RUN,DATA,protocol
from train03 import samples02 as prior_samples, RUN as BASE03
from train import RUN as BASE
def samples02(split):
    folder=DATA/split
    rows=read(folder/'index.json')
    items=[];info=Counter();h=hashlib.sha256()
    for row in rows:
        q=folder/row['name']
        rgb=cv2.imread(str(q)+'.jpg')[:,:,::-1].copy()
        mask=cv2.imread(str(q)+'.png',0)
        numbers=np.flatnonzero(np.bincount(mask.ravel())>=64)
        numbers=numbers[numbers>0]
        assert 0<len(numbers)<=100
        boxes=[]
        for n in numbers:
            x,y,w,z=cv2.boundingRect((mask==n).astype('uint8'))
            boxes.append([(x+w*.5)/SIZE,(y+z*.5)/SIZE,w/SIZE,z/SIZE])
        info[row['kind']]+=len(boxes)
        digest=hashlib.sha256(rgb.tobytes()).hexdigest()
        h.update(bytes.fromhex(digest));h.update(mask.tobytes())
        items.append(dict(rgb=rgb,mask=mask,numbers=numbers,boxes=np.float32(boxes),image_digest=digest,meta=row))
    return items,dict(index=sha(folder/'index.json'),images=len(rows),instances=dict(info),content=h.hexdigest())

def log(row):
    with (RUN/"progress.jsonl").open("a",encoding="utf8") as f:f.write(json.dumps(row)+"\n")
    print(json.dumps(row),flush=True)

def train():
    seed()
    assert not (RUN/"setup.json").exists()
    f=read(BASE03/'freeze.json')
    startfile=BASE03/f['checkpoint']
    assert sha(startfile)==protocol['start']
    tr,tm=samples02("train");dv,dm=samples02("dev")
    original,dm['comet']=load('dev')
    extra,dm['stable']=prior_samples('dev')
    torch.manual_seed(protocol['seed']);np.random.seed(protocol['seed']);random.seed(protocol['seed'])
    def validation():
        x,y,z=[validate(model_net,group,plan['score_grid']) for group in [dv,original,extra]]
        return {t:dict(real=x[t],comet=y[t],stable=z[t],f1=round((2*x[t]['f1']+y[t]['f1']+z[t]['f1'])/4,7)) for t in x}
    assert {s['image_digest'] for s in tr}.isdisjoint(s['image_digest'] for s in dv)
    model_net,crit=model(startfile)
    low=[];high=[]
    for name,p in model_net.named_parameters():
        if name.startswith("backbone.0.encoder."):
            if any(f".layer.{idx}." in name for idx in (9,10,11)) or ".layernorm." in name:
                p.requires_grad_(True);low.append(p)
            else:p.requires_grad_(False)
        elif p.requires_grad:high.append(p)
    assert len(low)>20 and high
    params=low+high
    opt=torch.optim.AdamW([dict(params=low,lr=protocol["lr"][0]),dict(params=high,lr=protocol['lr'][1])],weight_decay=.0001)
    initial={n:p.detach().cpu().clone() for n,p in model_net.named_parameters() if p.requires_grad}
    B=plan["batch"]; steps=0;epochs=protocol["epochs"];N=epochs*math.ceil(len(tr)/B)
    base=validation()
    info=dict(label_source=sha(A/'real04.txt'),dev_and_test_labels=sha(A/'eval04.txt'),manifest=sha(RUN/'manual.json'),plan_sha=sha(A/"plan.json"),code_sha=sha(A/"train04.py"),generator_sha=sha(A/"build04.py"),design_sha=sha(A/"protocol04.json"),
              base_sha=sha(startfile),training=tm,development=dm,torch=str(torch.__version__).split("+")[0],
              rfdetr=version("rfdetr"),group_detr=GROUPS,trainable=sum(p.numel() for p in params),
              dino_trainable=sum(p.numel() for p in low),initial_dev=base)
    save(RUN/"setup.json",info)
    log(dict(start_gpu=True,train=len(tr),dev=len(dv),trainable=info["trainable"],dino=info["dino_trainable"],initial_F1=max(m["f1"] for m in base.values())))
    best=-1;start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model_net.train()
        order=np.random.permutation(len(tr))
        losses=[]
        for j in range(0,len(tr),B):
            steps+=1
            factor=min(1,steps/50)*(.15+.85*.5*(1+math.cos(math.pi*steps/N)))
            for group,lr in zip(opt.param_groups,protocol["lr"]):group["lr"]=lr*factor
            assert all(0<g["lr"]<=lr for g,lr in zip(opt.param_groups,protocol["lr"]))
            opt.zero_grad(set_to_none=True)
            x,targets=batch([tr[i] for i in order[j:j+B]])
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=model_net(x)
                terms=crit(out,targets)
                loss=sum(v*crit.weight_dict[k] for k,v in terms.items() if k in crit.weight_dict)
            assert "loss_mask_dice" in terms and "loss_mask_ce" in terms
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,.1,error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
            if steps in (1,10) or steps%64==0:
                log(dict(epoch=epoch,steps=steps,total=N,lr=[g['lr'] for g in opt.param_groups],loss=round(float(np.mean(losses[-64:])),4),
                    mask_dice_loss=round(float(terms["loss_mask_dice"].detach()),5),grad_norm=round(float(norm),4),
                    seconds=round(time.perf_counter()-start,1)))
            del out,terms,targets,x,loss
        scores=validation()
        cut=max(scores,key=lambda k:scores[k]["f1"])
        stat=scores[cut]
        save(RUN/f"dev-{epoch}.json",scores)
        changed=[n for n,p in model_net.named_parameters() if n in initial and not torch.equal(initial[n],p.detach().cpu())]
        ndino=sum(n.startswith("backbone.0.encoder.") for n in changed)
        assert ndino>0 and len(changed)>ndino
        log(dict(epoch=epoch,end_step=steps,mean_loss=round(float(np.mean(losses)),5),cut=cut,
                 dev=stat,changed=len(changed),dino_changed=ndino))
        if stat["f1"]>best:
            best=stat["f1"]; path=RUN/f"epoch-{epoch}.safetensors"
            save_file({k:v.detach().cpu().contiguous().clone() for k,v in model_net.state_dict().items()},str(path))
            selected=dict(epoch=epoch,cut=cut,metrics=stat,checkpoint=path.name,sha256=sha(path),changed=changed)
    save(RUN/"freeze.json",dict(**selected,setup_sha=sha(RUN/"setup.json"),updates=steps,
                    input_count=len(tr)*epochs,seconds=round(time.perf_counter()-start,1),automatic_approval=False))
    log(dict(frozen=True,epoch=selected["epoch"],sha256=selected["sha256"],best_dev_f1=best))
if __name__=="__main__":train()
