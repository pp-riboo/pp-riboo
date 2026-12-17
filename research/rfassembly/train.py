"""RF-DETR's native segmentation model, criterion and Hungarian matcher. Local PyTorch loop."""
from generate import A,P,D,SIZE,plan,read,sha,save,cv2,np
import os,sys,random,time,hashlib,json,math
os.environ.update(HF_HUB_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",DO_NOT_TRACK="1",WANDB_MODE="disabled",
                  MPLCONFIGDIR=str(P/"mpl"),TORCH_HOME=str(P/"torch"),RFDETR_CACHE_DIR=str(P/"cache"))
from importlib.metadata import version
import torch
from torch.nn import functional as F
from safetensors.torch import save_file,load_file
from rfdetr.config import RFDETRSegSmallConfig,SegmentationTrainConfig
from rfdetr.models.lwdetr import build_model_from_config,build_criterion_from_config
from rfdetr.models.weights import load_pretrain_weights
from collections import Counter,defaultdict
from scipy.optimize import linear_sum_assignment

PRE=P/"rf-detr-seg-small.pt"
RUN=P/plan["run"]
GROUPS=3
def seed():
    assert version("rfdetr")=="1.13.2" and torch.cuda.is_available()
    torch.set_num_threads(3)
    torch.manual_seed(plan["seed"]); np.random.seed(plan["seed"]); random.seed(plan["seed"])
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=True

def model(weights=None):
    assert sha(PRE)==plan["pretrain_sha256"]
    cfg=RFDETRSegSmallConfig(num_classes=1,group_detr=GROUPS,device="cuda",pretrain_weights=str(PRE))
    tc=SegmentationTrainConfig(dataset_dir=".",output_dir=".")
    m=build_model_from_config(cfg,tc)
    if weights is None: load_pretrain_weights(m,cfg)
    else: m.load_state_dict(load_file(str(weights),device="cpu"),strict=True)
    criterion,_=build_criterion_from_config(cfg,tc)
    return m.cuda(),criterion.cuda()

def load(split):
    folder=D/split
    labels=read(folder/"coco.json")
    meta=read(folder/"meta.json")
    bank=defaultdict(list)
    for a in labels["annotations"]:
        if a["area"]>=plan["min_train_pixels"]:bank[a["image_id"]].append(a)
    samples=[]
    dig=hashlib.sha256()
    for im,m in zip(labels["images"],meta,strict=True):
        i=im["id"]; assert i==m["id"] and len(bank[i])>0
        assert m["step"].startswith(dict(train="car-",dev="comet-",test="truck31146-")[split])
        f=folder/im["file_name"]; p=f.with_suffix(".png")
        rgb=cv2.imread(str(f))[:,:,::-1].copy()
        ids=cv2.imread(str(p),0)
        assert ids.shape==rgb.shape[:2]==(SIZE,SIZE)
        assert len(bank[i])<=100
        digest=hashlib.sha256(rgb.tobytes()).hexdigest()
        dig.update(bytes.fromhex(digest));dig.update(ids.tobytes())
        boxes=[];numbers=[]
        for a in bank[i]:
            x,y,w,h=a["bbox"]; boxes.append([(x+w*.5)/SIZE,(y+h*.5)/SIZE,w/SIZE,h/SIZE])
            numbers.append(a["instance_id"])
        samples.append(dict(rgb=rgb,mask=ids,boxes=np.array(boxes,np.float32),numbers=np.array(numbers,np.int64),
                            image_digest=digest,meta=m))
    return samples,dict(images=len(samples),instances=sum(len(i["boxes"]) for i in samples),
                        annotated=len(labels["annotations"]),images_and_ids=dig.hexdigest(),
                        coco=sha(folder/"coco.json"),meta=sha(folder/"meta.json"))

def normalize(frames):
    x=torch.from_numpy(np.stack(frames)).cuda().permute(0,3,1,2).contiguous().float()/255
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]

def batch(samples):
    xs=[];targets=[]
    for s in samples:
        boxes=s["boxes"].copy()
        mask=s["mask"]; rgb=s["rgb"]
        if random.random()<.5:
            mask=mask[:,::-1]; rgb=rgb[:,::-1];boxes[:,0]=1.-boxes[:,0]
        if random.random()<.25:
            rgb=cv2.convertScaleAbs(rgb,alpha=random.uniform(.75,1.18),beta=random.uniform(-5,9))
        xs.append(rgb)
        mats=torch.from_numpy(mask.copy()).cuda()[None]==torch.from_numpy(s["numbers"]).cuda()[:,None,None]
        targets.append(dict(labels=torch.zeros(len(boxes),dtype=torch.long,device="cuda"),
                            boxes=torch.from_numpy(boxes).cuda(),masks=mats))
    return normalize(xs),targets

def match(iou):
    if not iou.size:return 0
    good=iou>=.5
    rr,cc=linear_sum_assignment(-good.astype(float)*101-iou)
    return int(good[rr,cc].sum())

@torch.inference_mode()
def predictions(net,frames,floor):
    net.eval()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out=net(normalize(frames))
    prob=out["pred_logits"].float().sigmoid()[:,:,0]
    for i,score in enumerate(prob):
        chosen=(score>=floor).nonzero().flatten()
        masks=out["pred_masks"][i,chosen].float()
        masks=F.interpolate(masks[:,None],size=(SIZE,SIZE),mode="bilinear",align_corners=False)[:,0]>0
        yield score[chosen].cpu().numpy(),masks

@torch.inference_mode()
def masks_iou(masks,ids,numbers):
    truth=(torch.from_numpy(ids.copy()).cuda()[None]==torch.as_tensor(numbers,device="cuda")[:,None,None]).flatten(1).float()
    p=masks.flatten(1).float()
    inter=truth@p.T
    return (inter/(truth.sum(1,keepdim=True)+p.sum(1)-inter).clamp_min(1)).cpu().numpy()

def metrics(tp,n,gt):
    return dict(tp=tp,pred=n,gt=gt,precision=round(tp/max(n,1),5),recall=round(tp/max(gt,1),5),
                f1=round(2*tp/max(n+gt,1),5))
def validate(net,samples,grid,hook=None):
    totals={t:Counter() for t in grid}
    for k in range(0,len(samples),4):
        block=samples[k:k+4]
        for s,(pr,masks) in zip(block,predictions(net,[i["rgb"] for i in block],min(grid))):
            if hook is not None:hook(s,pr,masks)
            iou=masks_iou(masks,s["mask"],s["numbers"])
            for t in grid:
                keep=pr>=t
                totals[t].update(tp=match(iou[:,keep]),n=int(keep.sum()),gt=len(iou))
    return {t:metrics(**c) for t,c in totals.items()}

def log(row):
    with (RUN/"progress.jsonl").open("a",encoding="utf8") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
    print(json.dumps(row),flush=True)

def train():
    seed()
    assert not (RUN/"freeze.json").exists() and not (RUN/"progress.jsonl").exists()
    tr,tm=load("train");dv,dm=load("dev")
    assert not {s["image_digest"] for s in tr}&{s["image_digest"] for s in dv}
    model_net,crit=model()
    RUN.mkdir(exist_ok=True)
    low=[];high=[]
    for name,p in model_net.named_parameters():
        if name.startswith("backbone.0.encoder."):
            if any(f".layer.{idx}." in name for idx in (9,10,11)) or ".layernorm." in name:
                p.requires_grad_(True);low.append(p)
            else:p.requires_grad_(False)
        elif p.requires_grad:high.append(p)
    assert len(low)>20 and high
    params=low+high
    opt=torch.optim.AdamW([dict(params=low,lr=1.5e-5),dict(params=high,lr=1.5e-4)],weight_decay=.0001)
    initial={n:p.detach().cpu().clone() for n,p in model_net.named_parameters() if p.requires_grad}
    B=plan["batch"]; steps=0;epochs=plan["epochs"];N=epochs*math.ceil(len(tr)/B)
    base=validate(model_net,dv,plan["score_grid"])
    info=dict(plan_sha=sha(A/"plan.json"),code_sha=sha(A/"train.py"),generator_sha=sha(A/"generate.py"),
              base_sha=sha(PRE),training=tm,development=dm,torch=str(torch.__version__).split("+")[0],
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
            for group,lr in zip(opt.param_groups,(1.5e-5,1.5e-4)):group["lr"]=lr*factor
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
                log(dict(epoch=epoch,steps=steps,total=N,loss=round(float(np.mean(losses[-64:])),4),
                    mask_dice_loss=round(float(terms["loss_mask_dice"].detach()),5),grad_norm=round(float(norm),4),
                    seconds=round(time.perf_counter()-start,1)))
            del out,terms,targets,x,loss
        scores=validate(model_net,dv,plan["score_grid"])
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
