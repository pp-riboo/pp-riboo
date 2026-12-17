"""Train a dense normal-reference comparator using only 3 public train assemblies. Evaluate once per group."""
from match74 import *
from dense28 import Body28,branch28
from paired70 import report70
OUTPUT=M/'fit'
PLAN=dict(epochs=24,seeds=[74007,74029,74051],lr=.0008,batch=12,
   choose='Evaluate every fourth epoch. Take earliest highest 2*point_hit_rate+.35*error_recall-1.25*normal_FPR on Unicorn. At most 2/15 Unicorn normal alarms. Test never consulted. Three-seed mean logits, each network learned on training photos only.',
   heads='Mean, most similar and dispersion of 5 aligned observations; train support and localization with balanced BCE, Dice and top-16 logit loss. Alternate drop-nearest to tolerate a misleading intact photo. Frozen RF-DETR-Seg Small, DINOv2 and original CAD module.',
   reference='Requires healthy real references of same object for retrieval. These are not weight updates. Cannot stand for a manual alone. Never use queries as references.',
   output='A pixel for review and separate score, not a verified missing part ID. Do not use in app by default.',automatic=False)
def protocol74():
    return dict(method=PLAN,source=src('referencefit74','match74','reference74','paired70','dense28'),
         data=filehash(FOLDER/'verified.json'),splits=ROLES)
def read74(name):
    info=rd(FOLDER/'verified.json')
    assert info['config']==filehash(FOLDER/'policy.json')and rd(FOLDER/'policy.json')==plan()
    f=FOLDER/(name+'.npz')
    assert info['files'][name]==filehash(f)
    with np.load(f)as data:
        return data['pair'],data['transform']
def target74(name):
    if name in ROLES['test']:assert (OUTPUT/'sealed.json').is_file()
    entries={r['index']:r for r in rd(PUBLIC/'mad.json')['records']if r['category']==name}
    keys=inputs74()[name]['queries']
    y=np.int32([entries[i]['label']for i in keys])
    masks=np.zeros((len(keys),384,384),'u1')
    for j,key in enumerate(keys):
        if not y[j]:continue
        g=cv2.imread(str(PUBLIC/'frames'/f'{key}-gt.png'),0)
        assert g is not None and g.any();masks[j]=g>0
    return y,masks.astype(bool)
def warp74(masks,move):
    target=torch.as_tensor(masks,device='cuda',dtype=torch.float32)[:,None]
    coord=torch.as_tensor(move,dtype=torch.float32,device='cuda')
    grid=plane28(256)[None]*coord[:,None,None,2:]+coord[:,None,None,:2]
    density=F.avg_pool2d(grid28(target,grid),4)
    return density[:,0]
class Comparator(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Sequential(branch28(75,48,1),branch28(48,32),Body28(32))
        self.context=nn.Sequential(branch28(32,48,3,2),Body28(48),Body28(48))
        self.local=nn.Sequential(branch28(80,32),Body28(32),nn.Conv2d(32,1,1))
    def forward(self,comparison):
        x=self.input(comparison)
        r=F.interpolate(self.context(x),scale_factor=2,mode='bilinear',align_corners=False)
        return self.local(torch.cat([x,r],dim=1))[:,0]
def groups74(a):
    return torch.cat([a[:,0],a.mean(1),a.std(1)],1)
def score74(x):
    return x.flatten(1).topk(16,1).values.mean(1)
def criterion(x,t,y):
    present=t.sum((1,2)).clip(min=10)
    pos=-(F.logsigmoid(x)*t).sum((1,2))/present
    bg=-F.logsigmoid(-x)*(1.-t)
    neg=bg.mean((1,2))+.15*bg.flatten(1).topk(64,1).values.mean(1)
    p=x.sigmoid()
    dice=1.-(2*(p*t).sum((1,2))+1.)/((p+t).sum((1,2))+1.)
    image=F.binary_cross_entropy_with_logits(score74(x),y*.92+.04)
    return (.8*pos+2.6*neg+1.4*dice*y).mean()+.48*image
def archive74(f):
    with np.load(f,allow_pickle=False)as d:return dict(d)
def prepare():
    X=[];Y=[];T=[]
    for n in ROLES['train']:
        data,move=read74(n);y,masks=target74(n)
        x=torch.as_tensor(data,device='cuda').float()
        t=warp74(masks,move)
        X.append(torch.stack([groups74(x),groups74(x[:,1:]),groups74(x[:,:3])],1))
        T.append(t);Y.append(torch.as_tensor(y,device='cuda',dtype=torch.float32))
    allx=torch.cat(X);all_t=torch.cat(T);y=torch.cat(Y)
    center=allx[:,0].mean((0,2,3),keepdim=True)
    spread=allx[:,0].std((0,2,3),keepdim=True).clamp(min=.036)
    norm=dict(center=center,spread=spread)
    assert torch.isfinite(allx).all() and len(y)==113 and int(y.sum())==68
    data=((allx-center)/spread).clip(-5.,5.)
    return data.half(),all_t,y,norm
def norm74(a,norm):return ((a-norm['center'])/norm['spread']).clip(-5.,5.)
def inputs(name,norm):
    raw,move=read74(name)
    data=groups74(torch.as_tensor(raw,device='cuda').float())
    return norm74(data,norm),move
@torch.no_grad()
def outputs(logits,move):
    x=logits.float()
    score=score74(x).cpu().numpy()
    smooth=F.avg_pool2d(x[:,None],3,1,1,count_include_pad=False)
    idx=smooth.flatten(1).argmax(1).cpu().numpy()
    xy=np.stack([idx%64,idx//64],1)
    raw=(((xy+.5)/32-1.)*move[:,2:]+move[:,:2]+1.)*192.
    valid=np.all((raw>=0)&(raw<384),axis=1)
    u,v=raw.clip(0,383).astype('i').T
    return dict(x=u,y=v,confidence=score,valid=valid)
def threshold74(p,y):
    values=p['confidence'][(y==0)&p['valid']]
    return max(.0,float(np.sort(values)[::-1][2])+1.e-5)
def fit():
    initialize37();save(OUTPUT/'policy.json',protocol74())
    if (OUTPUT/'choice.json').is_file():return
    data,target,truth,norm=prepare()
    write(OUTPUT/'norm.safetensors',safebytes({k:v.cpu().contiguous()for k,v in norm.items()}))
    x,move=inputs('Unicorn',norm);y,mask=target74('Unicorn')
    batch=PLAN['batch'];n=PLAN['epochs']
    logs=defaultdict(list);start=time.perf_counter()
    steps=n*math.ceil(len(data)/batch)
    for seed in PLAN['seeds']:
        seed25(seed)
        net=Comparator().cuda()
        opt=torch.optim.AdamW(net.parameters(),lr=PLAN['lr'],weight_decay=.034)
        sch=torch.optim.lr_scheduler.OneCycleLR(opt,PLAN['lr'],total_steps=steps,pct_start=.16)
        for ep in range(1,n+1):
            order=np.random.default_rng(seed*100+ep)
            net.train();ids=order.permutation(len(truth));losses=[]
            for j in range(0,len(ids),batch):
                idx=ids[j:j+batch]
                pick=order.choice([0,1,2],size=len(idx),p=[.58,.25,.17])
                a=data[idx,pick].float();g=target[idx];b=truth[idx]
                turns=int(order.integers(4));flip=int(order.integers(2))
                if turns:a=a.rot90(turns,(2,3));g=g.rot90(turns,(1,2))
                if flip:a=a.flip(3);g=g.flip(2)
                a=a+torch.randn_like(a)*.038
                opt.zero_grad(set_to_none=True)
                pred=net(a)
                loss=criterion(pred,g,b);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.2,error_if_nonfinite=True)
                opt.step();sch.step();losses.append(float(loss.detach()))
            if ep%4:continue
            path=OUTPUT/f's{seed}e{ep}.safetensors'
            write(path,safebytes(raw28(net)))
            with torch.no_grad():p=net.eval()(x)
            logs[ep].append((p,dict(seed=seed,epoch=ep,loss=round(float(np.mean(losses)),6),file=path.name,hash=filehash(path))))
            print('seed',seed,'epoch',ep,'loss',round(float(np.mean(losses)),3),int(time.perf_counter()-start),'s',flush=True)
    records=[]
    for ep,versions in logs.items():
        q=outputs(torch.stack([i[0]for i in versions]).mean(0),move)
        cut=threshold74(q,y);score=report70(q,y,mask,cut)
        records.append(dict(epoch=ep,inputs=[i[1]for i in versions],cut=cut,dev=score))
        print('dev',ep,score,flush=True)
    best=max(records,key=lambda q:q['dev']['merit'])
    save(OUTPUT/'choice.json',dict(recipe=filehash(OUTPUT/'policy.json'),normalization=filehash(OUTPUT/'norm.safetensors'),
        rows=records,winner=best,trainable=sum(p.numel() for p in net.parameters()),updates_per_seed=steps,updates=steps*len(PLAN['seeds']),
        train_queries=len(truth),positives=int(truth.sum()),empty_after_zoom=int(((target.sum((1,2))<1)&truth.bool()).sum()),automatic=False))
@torch.no_grad()
def evaluate():
    initialize37()
    assert rd(OUTPUT/'policy.json')==protocol74()
    logs=rd(OUTPUT/'choice.json');selection=logs['winner']
    assert filehash(OUTPUT/'norm.safetensors')==logs['normalization'] and filehash(OUTPUT/'policy.json')==logs['recipe']
    norm=load_file(str(OUTPUT/'norm.safetensors'),device='cuda')
    package=[]
    for rec in selection['inputs']:
        model=Comparator().cuda()
        f=OUTPUT/rec['file'];assert filehash(f)==rec['hash']
        model.load_state_dict(load_file(str(f)));package.append(model.eval())
    files={}
    for name in ['Unicorn',*ROLES['test']]:
        x,move=inputs(name,norm)
        ensemble=torch.stack([m(x) for m in package]);avg=ensemble.mean(0)
        p=outputs(avg,move)
        if name=='Unicorn':assert report70(p,*target74(name),selection['cut'])==selection['dev']
        f=OUTPUT/(name+'.npz');archive(f,**p,heat=avg.half().cpu().numpy(),seeds=ensemble.half().cpu().numpy())
        files[name]=filehash(f)
    save(OUTPUT/'sealed.json',dict(selected=filehash(OUTPUT/'choice.json'),outputs=files))
    results={}
    for name in ROLES['test']:
        y,mask=target74(name);p=archive74(OUTPUT/(name+'.npz'))
        results[name]=report70(p,y,mask,selection['cut'])
    save(OUTPUT/'result.json',results)
    print('chosen',selection['epoch'],selection['cut'],results,flush=True)
if __name__=='__main__':
    if 'train'in sys.argv:fit()
    if 'eval'in sys.argv:evaluate()
