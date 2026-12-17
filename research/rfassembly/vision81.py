"""Continue the native RF-DETR-Seg Small decoder and the last internal DINOv2 block.
Sparse CAD masks are weak labels. They are never presented as measured instance contours.
"""
from lab81 import *
from sampling25 import seed25,rf21,START21,Sparse25,order25,cad25,cad_example25,mobile_example25,target25,photo25,full24,read24
from mix26 import mask_step26
from surface38 import confidence34,latest28
from crops35 import layers35
from query37 import model37
from grade38 import MATCH38
from metrics25 import camera25,cap25,associate25,sparse25,exposures25
from safetensors.torch import save,load
import torch
from concurrent.futures import ThreadPoolExecutor
OUT=V/'rf'
CONF=dict(seed=810203,updates=96,epochs=5,threshold=.35,real_per_batch=2,public_per_batch=2,
         augmentation='Per update full or detail resampled directly from up-to-720 RGB, one zoom, one public MobileBrick pose, one public CAD scene. Shared rotation, flip, illumination, rectangular partial cover, unknown mask.',
         min_pose=.82,min_train_area=60,lr=dict(rf=1.9e-5,dino=1.7e-6,projector=6e-6),
         preserve='Fixed .35. Score .34 local sparse box recall + .18 local small recall + .20 full mask recall + .20 public recall + .08 public small recall - off object penalty. No more than .35 extra background boxes/view vs base, at most 3pp drop on public/dev full recall. Retain epoch zero if needed.',
         mask='Label only healthy exposed CAD and unaltered parts outside a dilated visual ROI. Projection metadata is not an image feature. Ignore unknowns. Synthetic cover deletes corresponding visible pixels.',
         public='train subset v24 camera labels and v25 rendered assemblies. Development first 96 evenly spread by source, disjoint from historical trial.',automatic=False)
def qualified(row):
    stage=row.stage;g=model37(stage);q=row.pose
    if float(confidence34(q)[0])<CONF['min_pose']:return None
    r,t,f=(q[k][0,0]for k in ('rot','t','focal'))
    mask=layers35(g,r,t,f).ids[0].astype('u1')
    assert g.count<255
    foreground=cv2.dilate(np.uint8(mask>0),np.ones((9,9),'u1'))
    ignore=np.zeros_like(mask)
    if row.truth.box is not None:
        a,b,c,d=np.round(row.truth.box).astype(int)
        ignore[max(0,b-10):d+10,max(0,a-10):c+10]=1
        ignore[np.isin(mask,MATCH38[row.truth.step,row.truth.case])]=1
        foreground[ignore>0]=1
    counts=np.bincount(mask.ravel(),minlength=g.count+1)
    covered=np.bincount(mask[ignore>0].ravel(),minlength=g.count+1)
    ids=np.where((counts>=CONF['min_train_area'])&(covered==0))[0]
    ids=ids[ids!=0]
    if not len(ids):return None
    return NS(im=row.hi,meta=row.meta,x=row.x,ids=ids,mask=mask,fg=foreground,truth=row.truth)
def real(z):
    rows=[qualified(r)for r in fetch(z)if z=='train'or r.truth.kind=='normal']
    return [r for r in rows if r is not None]
def augmented(r,rng,detail):
    for attempt in range(4):
        if attempt==3:
            aff=np.eye(2,3)
        else:
            if detail:
                size=rng.uniform(112.,248.)
                mass=np.bincount(r.mask.ravel())[r.ids]
                prob=1./np.sqrt(mass);subject=rng.choice(r.ids,p=prob/prob.sum())
                x,y,w,h=cv2.boundingRect(np.uint8(r.mask==subject))
                ctr=np.float64([x+w*.5,y+h*.5])+rng.uniform(-.18,.18,2)*size
            else:
                size=rng.uniform(296.,438.)
                ctr=np.float64([192,192])+rng.uniform(-31,31,2)
            aff=cv2.getRotationMatrix2D(tuple(ctr),rng.uniform(-27,27)+90.*rng.integers(4),384./size)
            aff[:,2]+=192-ctr
            if rng.random()<.5:aff[0]=np.array([0,0,383])-aff[0]
        sx,sy=r.meta['scale'];dx,dy=r.meta['offset']
        true=aff@np.array([[sx,0,dx+.5*sx-.5],[0,sy,dy+.5*sy-.5],[0,0,1]])
        im=cv2.warpAffine(r.im,true,(384,384),borderValue=(127,127,127))
        m=cv2.warpAffine(r.mask,aff,(384,384),flags=0)
        fg=cv2.warpAffine(r.fg,aff,(384,384),flags=0)
        if attempt!=3 and rng.random()<.31:
            x,y=rng.integers(0,340,2);w,h=rng.integers(34,144,2)
            scene=np.s_[y:y+h,x:x+w]
            im[scene]=rng.integers(25,230,3);m[scene]=0;fg[scene]=1
        result=target25(im,m,r.ids,fg,limit=32)
        if result is not None:
            result['rgb']=photo25(im,rng)
            return result
    raise AssertionError('empty projected mask')
def public(z,n=96):
    out=[]
    for name,group in full24(z).items():
        for x in group['views']:
            if x['labels']:out.append((name,x))
    hold=[]
    for i in np.linspace(0,len(out)-1,min(n,len(out))).astype(int):
        name,x=out[i]
        fg=read24(z,name,x,'fg')
        sat=cv2.integral(cv2.dilate(np.uint8(fg>0),np.ones((7,7),'u1')))
        hold.append((read24(z,name,x,'rgb'),x['labels'],sat))
    return hold
def proxy(g):
    # The detector takes plain RGB. A projection is only consumed by the scorer.
    gold=[]
    for k in g.ids:
        mask=np.uint8(g.mask==k)
        x,y,w,h=cv2.boundingRect(mask)
        if min(w,h)>=3:gold.append(dict(box=[x,y,x+w,y+h],area=int(mask.sum()),shape=True))
    return (g.x,gold,cv2.integral(g.fg))
@torch.inference_mode()
def measure(net,items):
    counts=Counter()
    for j in range(0,len(items),2):
        chunk=items[j:j+2]
        boxes=camera25(net,[i[0]for i in chunk],CONF['threshold'])
        for (_,gold,sat),p in zip(chunk,boxes,strict=True):counts.update(sparse25(gold,cap25(p,CONF['threshold']),sat))
    return exposures25(counts)
@torch.inference_mode()
def masks(net,items):
    counts=Counter()
    for j in range(0,len(items),6):
        chunk=items[j:j+6]
        for g,(_,m)in zip(chunk,rf21.predictions(net,[q.x for q in chunk],CONF['threshold']),strict=True):
            iou=rf21.masks_iou(m,g.mask,g.ids)
            a,b=associate25(iou)
            tiny=np.bincount(g.mask.ravel())[g.ids]<350
            counts.update(n=len(g.ids),hits=len(a),small=int(tiny.sum()),tiny=int(tiny[a].sum()),proposed=len(m))
    return dict(**dict(counts),recall=round(counts['hits']/max(1,counts['n']),6))
def report(net,dev,pub):
    m=masks(net,dev);local=measure(net,[proxy(s)for s in dev]);other=measure(net,pub)
    sc=.34*local['recall']+.18*local['small']+.20*m['recall']+.20*other['recall']+.08*other['small']-.024*(local['extras']+other['extras'])
    return dict(masks=m,local=local,public=other,score=round(sc,6))
def allowed(r,b):
    return all(r[k]['extras']<=b[k]['extras']+.35 and r[k]['recall']>=b[k]['recall']-.03 for k in ('public','local'))
def params(net):
    parts=defaultdict(list);keys=[]
    for k,p in net.named_parameters():
        tag=None
        if not k.startswith('backbone.'):tag='rf'
        if k.startswith('backbone.0.encoder.encoder.encoder.layer.11.')or k.startswith('backbone.0.encoder.encoder.layernorm.'):tag='dino'
        if k.startswith('backbone.0.projector.'):tag='projector'
        p.requires_grad_(tag is not None)
        if tag:
            keys.append(k);parts[tag].append(p)
    assert set(parts)==set(CONF['lr'])
    return parts,keys
def update(net,epoch):
    if not epoch:return
    record=rd(OUT/'choice.json')
    check=record['history'][epoch]
    data=(OUT/('epoch-%d.safetensors'%epoch)).read_bytes()
    assert sha(data)==check['sha256']
    weights=load(data)
    assert set(weights)==set(params(net)[1])
    assert not net.load_state_dict(weights,strict=False).unexpected_keys
    net.eval()
def run():
    seed25(CONF['seed']);assert torch.cuda.is_available()
    net=latest28().net
    groups,keys=params(net)
    source={k:p.detach().cpu().clone()for k,p in net.named_parameters()if k in keys}
    print('trainable', {k:sum(p.numel()for p in g)for k,g in groups.items()},flush=True)
    train=real('train');dev=real('dev');pub=public('dev')
    ids=order25('train');cad=len(cad25('train'))
    original=dict(crops=len(train),exposed=sum(len(q.ids)for q in train),small=sum(int((np.bincount(q.mask.ravel())[q.ids]<350).sum())for q in train),dev=len(dev),development_controls=len(pub))
    print('mask supervision',original,flush=True)
    temp,criterion=rf21.model(START21/'detector.safetensors');del temp
    loss=Sparse25(criterion)
    opt=torch.optim.AdamW([dict(params=g,lr=CONF['lr'][k])for k,g in groups.items()],weight_decay=.02)
    n=CONF['epochs']*CONF['updates']
    seq=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[CONF['lr'][k]for k in groups],total_steps=n,pct_start=.12,final_div_factor=12.)
    def generator(index):
        i,j,m,c,s=index;rng=np.random.default_rng(s)
        return [augmented(train[i],rng,False),augmented(train[j],rng,True),mobile_example25(*ids[m],rng,s%2),cad_example25(c,rng)]
    r=np.random.default_rng(CONF['seed'])
    def cycle(sz,t):return np.concatenate([r.permutation(sz)for _ in range(1+t//sz)])[:t]
    pool=cycle(len(train),2*n)
    tasks=list(zip(pool[:n],pool[n:],cycle(len(ids),n),cycle(cad,n),r.integers(2**30,size=n),strict=True))
    generator(tasks[0])
    spec=dict(**original,recipe=CONF,parent=filehash(V/'protocol.json'),code=src('vision81','sampling25','mix26','metrics25'),public_RGB=len(set(q[2]for q in tasks)),public_CAD=len(set(q[3]for q in tasks)))
    freeze(OUT/'plan.json',spec)
    hist=[];start=time.time()
    for epoch in range(CONF['epochs']+1):
        values=[];digest=None;delta={}
        if epoch:
            k=CONF['updates']
            with ThreadPoolExecutor(max_workers=2)as executor:
                for j,items in enumerate(executor.map(generator,tasks[(epoch-1)*k:epoch*k])):
                    opt.zero_grad(set_to_none=True)
                    cost=mask_step26(net,loss,items)
                    cost.backward()
                    torch.nn.utils.clip_grad_norm_([p for ps in groups.values()for p in ps],.55,error_if_nonfinite=True)
                    opt.step();seq.step()
                    values.append(float(cost.detach()))
                    if (j+1)%48==0:print('CUDA',epoch,j+1,'loss',round(float(np.mean(values)),4),'elapsed',int(time.time()-start),flush=True)
            state={k:p.detach().cpu().contiguous().clone()for k,p in net.named_parameters()if k in keys}
            for group,ps in groups.items():
                names=[k for k,p in net.named_parameters()if any(p is x for x in ps)]
                delta[group]=sum(int((state[k]!=source[k]).sum())for k in names)
                assert delta[group]>0
            b=save(state);digest=sha(b);blob(OUT/('epoch-%d.safetensors'%epoch),b)
            del b,state
        ev=report(net,dev,pub)
        a=dict(epoch=epoch,changes=delta,loss=round(float(np.mean(values)),5)if values else None,sha256=digest,dev=ev,eligible=allowed(ev,hist[0]['dev'])if epoch else True)
        hist.append(a)
        print('dev',epoch,'mask',ev['masks']['recall'],'loc',ev['local']['recall'],'small',ev['local']['small'],'public',ev['public']['recall'],'eligible',a['eligible'],flush=True)
    best=max((x for x in hist if x['eligible']),key=lambda x:x['dev']['score'])
    freeze(OUT/'choice.json',dict(plan=filehash(OUT/'plan.json'),history=hist,choice=best['epoch'],steps=n,automatic=False))
    print('locked RF',best['epoch'],flush=True)
if __name__=='__main__':run()
