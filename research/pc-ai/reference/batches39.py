"""Train the same local model with and without within-slot matched comparison loss.
The pair label is available to the trainer only. Single-photo inference is unchanged.
"""
from metric39 import *
from fit35 import trained35,penalty35,block35,batches35,run35
from expert35 import input35
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import torch,torch.nn.functional as F
SPEC39=dict(seed=3981971,epochs=6,lr=.00022,replay=176,group_pairs=4,max_sites=362,margin=1.70,rank=.34,consistency=.055,
     compare=['ordinary','paired_rank'],
     application='Both arms receive the same normal and altered photos, crops, initial 35 two-surface verifier, matched variation, old training replay, algorithm and update count. Paired arm adds ranking the exact same slot across the matched clean/edited photos and maintaining unrelated slots. Inference always receives one RGB and expected 3D.',
     basic='Keep the four-way dense loss, missing prediction loss, within-image competition and hardest-normal penalty. Paired new examples always keep their color reference for color anomalies. Old replay alternates the calibrated-camera and synthetic-camera material dropout data. No user cases or test answers.',
     train='CUDA, deterministic algorithms, autocast BF16 for convolutions, AdamW, one cycle .12 warmup, 0.018 decay, gradient norm 1.15. Train local verifier only. Main detector retains the shared RF and DINOv2 weights from 26.')
def schedule39(epoch):
    rng=np.random.default_rng(SPEC39['seed']+epoch*53)
    rows=choices39()['train']
    units=[]
    for i,_ in enumerate(rows):
        note=read09(centers39('train',i).with_suffix('.json'))
        count=note['counts']['images']//2
        positions=rng.permutation(count)
        # The strict upper bound prevents giant models from expanding image batches unboundedly.
        fixed=min(SPEC39['group_pairs'],max(1,SPEC39['max_sites']//(2*max(note['counts']['max_count'],1))))
        cuts=[positions[j:j+fixed].tolist()for j in range(0,count,fixed)]
        units.append(['edits',i,cuts,rng.integers(4,size=len(cuts)).tolist()])
    # Complementary subsets in consecutive epochs so every source product returns.
    common=np.random.default_rng(SPEC39['seed']+907*(epoch//2)).permutation(352)
    target=SPEC39['replay']
    for j,v in enumerate(common[(epoch%2)*target:(epoch%2+1)*target]):
        zone='train'if (int(v)+epoch//2)%2==0 else 'extra'
        units.append([zone,int(v),rng.permutation(16).tolist(),rng.integers(4,size=2).tolist()])
    rng.shuffle(units);return units
def get39(unit):
    name,i=unit[:2]
    return fetch39('train',i)if name=='edits'else region_after35(name,i,'color')
def editbatches39(data,unit):
    lens=data['lengths'];order=data['paired']
    assert len(lens)==2*len(order)
    offset=np.r_[0,np.cumsum(lens)[:-1]]
    assert np.all(lens[order[:,0]]==lens[order[:,1]])
    for order_which,turn in zip(unit[2],unit[3],strict=True):
        normals,changes=order[order_which].T
        frames=np.r_[normals,changes]
        n=lens[frames].astype('i')
        assert n.sum()>0 and n.sum()<=SPEC39['max_sites']
        arr=np.arange(max(n))[None]
        parent=offset[frames,None]+arr
        valid=arr<n[:,None]
        selected=parent[valid]
        lookup=np.full_like(parent,-1);lookup[valid]=np.arange(len(selected))
        half=len(selected)//2
        for k in ['number','area','box']:
            assert np.array_equal(data[k][selected[:half]],data[k][selected[half:]])
        assert not data['positive'][selected[:half]].any()
        batch=block35(data,selected,lookup)
        batch['turn']=turn;batch['matched']=True
        yield batch
def stream39(plan):
    iterator=iter(plan)
    with ThreadPoolExecutor(2)as pool:
        pending=deque()
        for _ in range(min(len(plan),4)):
            unit=next(iterator)
            pending.append((unit,pool.submit(get39,unit)))
        while pending:
            item,task=pending.popleft()
            payload=task.result()
            add=next(iterator,None)
            if add is not None:pending.append((add,pool.submit(get39,add)))
            if item[0]=='edits':yield from editbatches39(payload,item)
            else:yield from batches35(payload,item)
def forward_batch39(net,batch):
    if not batch.get('matched',False):return run35(net,batch,True,True,True)
    # Both exposures use common lighting variation. No augmentation choice depends on whether the target is correct.
    raw=batch['pixels']
    axes=[d for b,d in [(1,3),(2,2)]if int(batch['turn'])&b]
    v=raw.flip(axes)if axes else raw.clone()
    for d in axes:
        for base in [8,11,19]:
            v[:,base+3-d]=255-v[:,base+3-d]
    n=len(v)//2
    a=torch.rand((n,5,1,1),device=v.device).repeat(2,1,1,1)
    tone=v[:,:3].float()/255.
    tone=(tone*(.91+.18*a[:,:3])+.035*a[:,3:4]-.018).clip(0.,1.).pow(.90+.22*a[:,4:5])
    v[:,:3]=(255.*tone+torch.randn_like(tone)*1.75).clip(0,255).round().to(v.dtype)
    z,site=input35(v,batch['box'][:,2],batch['area'].float(),True,True,False)
    with torch.autocast('cuda',dtype=torch.bfloat16):score,field=net(z,site)
    if axes:field=field.flip(axes);site=site.flip(axes)
    return score,field,site
def penalty39(batch,prediction,paired):
    loss,items=penalty35(batch,*prediction)
    score=prediction[0].float()
    rank=torch.zeros((),device=score.device);penalty=rank
    if batch.get('matched',False):
        good,bad=score.chunk(2)
        size=len(good)
        target=batch['positive'][size:].float()
        weights=batch['weight'][size:].float()
        positive=target*weights
        quiet=(1.-target)*weights
        full=batch['gold']
        # A moved piece may cover another slot. Never penalize learning about this different appearance.
        same=((full[:size]==full[size:])|(full[:size]==0)).flatten(1).all(1)
        quiet=quiet*same.float()
        rank=(F.softplus(SPEC39['margin']+good-bad)*positive).sum()/positive.sum().clamp_min(1.)
        penalty=(F.smooth_l1_loss(good,bad,reduction='none')*quiet).sum()/quiet.sum().clamp_min(1.)
        if paired:loss=loss+SPEC39['rank']*rank+SPEC39['consistency']*penalty
    expanded=torch.cat([items,torch.stack([rank,penalty]).detach()])
    expanded[0]=loss.detach()
    return loss,expanded
def smoke39():
    init38()
    net=trained35('warm','behind').train()
    sample=schedule39(0)
    largest=max(range(len(choices39()['train'])),key=lambda n:read09(centers39('train',n).with_suffix('.json'))['counts']['max_count'])
    unit=next(x for x in sample if x[1]==largest and x[0]=='edits')
    seen=0
    for batch in stream39([unit]+sample[:8]):
        loss,parts=penalty39(batch,forward_batch39(net,batch),True)
        net.zero_grad(set_to_none=True);loss.backward()
        assert torch.isfinite(parts).all()and all(p.grad is not None and torch.isfinite(p.grad).all()for p in net.parameters())
        seen+=len(batch['area'])
    print('paired loss and gradients',seen,'sites, valid',flush=True)
if __name__=='__main__':smoke39()
