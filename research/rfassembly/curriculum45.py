"""Physically different states and simulated single-part edits. One starting point and one fixed comparison."""
from tally45 import *
from batches39 import schedule39, get39, editbatches39, batches35, forward_batch39, penalty35, block35
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from collections import deque

TRAIN45=dict(seed=459101,epochs=4,frames=8,site_limit=312,rate=.000072,real_factor=.50,temperature=1.8,
    anchoring=.52,field=.58,arms=['paired_states','retained'],
    training='Continue the same local two-surface verifier from the developmental selection of 39. A physical frame is reused with the correct target and eligible next target. Include all supported registered and perturbed physical views and normal-only scenes. Four-way dense loss, per-location decision, hardest-normal competition, Dice and within-photo ranking retained. No identity or search label inputs.',
    replay='Each epoch covers 1/3 of the 387 edited training products and a rotating slice of the earlier 352 training products. No audit cases. Use fresh matched augmentations on paired renders. Teacher remains fixed. Both arms see the exact same schedule, input augmentation and optimizer seed.',
    regularization='Only the retained arm also matches the original verifier on replay data, using student and frozen teacher on the identical augmented tensors. Penalize Huber discrepancy of raw site scores and temperature-scaled KL on the on-part pixel distribution. Do not force teacher decisions on the new real examples.',
    optimization='AdamW, weight decay 0.018, one cycle with 12% warm-up, gradient cap 1.15, bf16 CUDA activations. Classification, mask decoder and backbone weights are fixed here, updated separately in 43.')
def axes45(batch):
    idx=batch['index']
    assert len(batch['lengths'])%2==0
    assert np.array_equal(np.bincount(idx,minlength=len(batch['lengths'])),batch['lengths'])
    valid=np.bincount(idx,weights=batch['weight']>0,minlength=len(batch['lengths']))
    return np.flatnonzero(valid>0)
def schedule_info45(z='train'):
    assert z in ('train','dev')
    info={};count=0
    for name,spec in sorted(open_index44(z).items()):
        root=chunk44(z,spec['source'],spec['reference'])
        assert sha09(root.with_suffix('.json'))==spec['sha']
        paths=files44(root);hashes=read09(root.with_suffix('.json'))['checksums']
        subset={}
        for what,k in [('features',['index','lengths']),('targets',['weight'])]:
            if sha09(paths[what])!=hashes[what]:raise ValueError('changed input')
            with np.load(paths[what],allow_pickle=False)as payload:
                for t in k:subset[t]=payload[t]
        keys=axes45(subset)
        count+=int((subset['weight']>0).sum())
        info[name]=dict(frames=keys.tolist(),lengths=subset['lengths'].tolist())
    assert sum(v['training']for v in read09(BANK44/(z+'.json'))['totals'].values())==count
    return info
def curriculum45(info,epoch):
    rng=np.random.default_rng(TRAIN45['seed']+epoch*279)
    batches=[]
    for key,t in info.items():
        frames=rng.permutation(t['frames']).tolist()
        if not frames:continue
        rows=[];total=0;batch=[]
        for j in frames:
            n=t['lengths'][j];assert 0<n<=TRAIN45['site_limit']
            if len(batch)>=TRAIN45['frames']or total+n>TRAIN45['site_limit']:
                assert batch
                rows.append(batch);batch=[];total=0
            batch.append(j);total+=n
        if batch:rows.append(batch)
        assert sorted(j for b in rows for j in b)==sorted(t['frames'])
        batches.append(['record',key,rows,rng.integers(4,size=len(rows)).tolist()])
    source=schedule39(epoch)
    for unit in source:
        kind,idx=unit[:2]
        if kind=='edits':
            if idx%3==epoch%3:batches.append(unit)
        elif (idx//2)%2==epoch//2:batches.append(unit)
    rng.shuffle(batches)
    return batches
def summary45(allplans,detail):
    unique={z:set() for z in ['edits','old','record']}
    total=[];rows=[]
    for p in allplans:
        step=Counter()
        for kind,idx,items,turn in p:
            key=kind if kind in unique else'old'
            unique[key].add(idx)
            step[key]+=len(turn)
        rows.append(dict(step));total.append(sum(step.values()))
        assert step['record']>0 and step['edits']>0
    assert unique['edits']==set(range(387))and unique['old']==set(range(352))
    assert unique['record']=={k for k,v in detail.items()if v['frames']}
    return dict(steps=total,per_epoch=rows,distinct={k:len(v)for k,v in unique.items()},
                physical_views=sum(len(q['frames'])for q in detail.values()))
def prepare45(unit,dev=False):
    if unit[0]=='record':return region44('dev'if dev else'train',unit[1],True)
    assert not dev
    return get39(unit)
def real_batches45(data,unit):
    counts=data['lengths'];begins=np.r_[0,np.cumsum(counts)[:-1]]
    for ids,turn in zip(unit[2],unit[3],strict=True):
        seq=np.int32(ids);n=counts[seq]
        index=begins[seq,None]+np.arange(n.max())
        active=np.arange(n.max())<n[:,None]
        selection=index[active]
        links=np.full(index.shape,-1,'i')
        links[active]=np.arange(len(selection))
        assert len(selection)<=TRAIN45['site_limit'] and np.all(np.bincount(np.where(active)[0],weights=data['weight'][selection])>0)
        b=block35(data,selection,links)
        b['turn']=turn;b['physical']=True
        yield b
def stream45(units):
    series=iter(units)
    with ThreadPoolExecutor(max_workers=2)as workers:
        q=deque()
        for _ in range(min(4,len(units))):
            row=next(series);q.append((row,workers.submit(prepare45,row)))
        while q:
            unit,task=q.popleft();d=task.result()
            after=next(series,None)
            if after is not None:q.append((after,workers.submit(prepare45,after)))
            fn={'edits':editbatches39,'record':real_batches45}.get(unit[0],batches35)
            yield from fn(d,unit)
def retain45(prediction,teacher):
    scores,dense,site=prediction
    base,fields,valid=teacher
    assert scores.shape==base.shape and fields.shape==dense.shape
    # Both models receive identical stochastic transforms, including the optional color channel mask.
    delta=F.smooth_l1_loss(scores,base,beta=.7)
    temp=TRAIN45['temperature']
    teacher_prob=F.softmax(fields/temp,1)
    kl=F.kl_div(F.log_softmax(dense/temp,1),teacher_prob,reduction='none').sum(1,keepdim=True)
    spatial=(kl*site).sum((1,2,3))/site.sum((1,2,3)).clamp_min(1.)
    return delta+TRAIN45['field']*(temp**2)*spatial.mean()
def batch45(model,b,key,seed,reference=None):
    torch.cuda.manual_seed(seed)
    pred=forward_batch39(model,b)
    loss,items=penalty35(b,*pred)
    extra=loss.new_zeros(())
    if b.get('physical',False):loss=loss*TRAIN45['real_factor']
    elif key=='retained':
        assert reference is not None
        extra=retain45(pred,reference)
        loss=loss+TRAIN45['anchoring']*extra
    return loss,torch.stack([loss.detach(),items[0],extra.detach()])
@torch.no_grad()
def teacher45(frozen,b,seed):
    if b.get('physical',False):return None
    torch.cuda.manual_seed(seed)
    return forward_batch39(frozen,b)
if __name__=='__main__':
    init38()
    from copy import deepcopy
    teacher=shape45().eval()
    item=next((k for k,r in open_index44('dev').items()if r['role']=='pending'))
    sim=next(q for q in schedule39(0)if q[0]=='edits')
    unit=['record',item,[list(range(8))],[0]]
    for x in [unit,sim]:
        batch=next(real_batches45(prepare45(x,True),x))if x==unit else next(editbatches39(get39(x),x))
        ref=teacher45(teacher,batch,1017)
        model=deepcopy(teacher).requires_grad_(True).train()
        loss,metric=batch45(model,batch,'retained',1017,ref);loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all()for p in model.parameters())
        assert all(p.grad is None for p in teacher.parameters())
        print(x[0],len(batch['area']),metric.tolist(),flush=True)
