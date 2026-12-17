"""Weak multiple-instance supervision, dense paired replay and small-part preservation.
The real group is ambiguous. At most one positive bag is trained, never every piece as missing.
"""
from detail81 import *
from batches39 import editbatches39,forward_batch39,penalty39
from expert35 import input35,block35
from regions39 import fetch39
from metric39 import truth39,measure39,chosenmetric39,basic35,histogram39,choices39
from sampling25 import seed25
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from safetensors.torch import load,save
import torch.nn.functional as F
O=V/'change'
RULE=dict(seed=811804,epochs=5,updates=92,lr=.000039,threshold='original 39 fixed. No threshold fitting from real errors',
    method='Shared original 39 weights, color-preserving exposure, random roll by reflection, weak group MIL on confirmed real changes vs hard intact sites. Loss for spatial peaks only inside manual evidence rectangles. Signed ranking and intact regularisation. Replay actual clean/changed OMR pairs and occluded targets with pixel labels. Full-resolution crop next to the old comparison.',
    guard='Fixed .70 minimum pose, .03 gap and earlier geometry, obstruction and proxy gates. Compare detail and half and full trained scores. Evaluate paired dev OMR with same original threshold. Reject if increases in normal real markers or wrong real locations, OMR alerts > max(old + 2, 6%), or exact dev missing falls by more than two. Ties favor earlier epoch. No step-specific thresholds.',
    selection='Weighted .23 visible guarded ROI, .12 correct group, .15 real change AUC, .13 small-visible OMR hits, .27 OMR exact hit fraction, .10 partially seen hit fraction - .65 false alarms - .20 raw normal alerts. Development only.',
    input='Pose frozen at pre-existing, per-photo v38 estimates computed without status labels, same original RF-v26 DINOv2 fields for baseline and verifier updates. New v81 detector evaluated separately to protect camera alignment. No training on held cases.',
    automatic=False)
def teach(s):
    q=s.hi;ids=q['number'];normal=not assigned(s)
    area=q['area'];site=q['pixels'][...,27]>0
    rel=site.copy()
    if not normal:
        u,v=cropgrid35(q['box']).transpose(3,0,1,2)
        a,b,c,d=s.truth.box
        rel&=(u>=a)&(v>=b)&(u<c)&(v<d)
        before=rel.sum((1,2))
        focus=np.isin(ids,assigned(s))&(area>=24)&(before>=8)&(before>=.08*site.sum((1,2)))
        # In ambiguous groups avoid accidental weak positives on an invisible side of the assembly.
        strength=area*before/np.maximum(1,site.sum((1,2)))
        focus&=strength>=.09*strength[focus].max(initial=0)
        safe=(before==0)&~np.isin(ids,assigned(s))
    else:
        focus=np.zeros(len(ids),bool);safe=np.ones(len(ids),bool)
    safe&=(area>=32)
    visible=np.isin(ids,s.added)
    return NS(s=s,active=focus,keep=safe,hint=rel,visible=visible,normal=normal)
def group(t,rng):
    # Two change groups and two matched or random unaffected photos. No explicit stage handed to the net.
    pos,neg=t
    chosen=[]
    for x in rng.choice(len(pos),2,replace=False):
        a=pos[x];chosen.append(a)
        possible=[b for b in neg if a.s.stage==b.s.stage]
        if not possible or rng.random()<.4:possible=neg
        chosen.append(possible[rng.integers(len(possible))])
    samples=[];spans=[];offset=0
    for s in chosen:
        q=s.s.lo if rng.random()<.17 else s.s.hi
        outer=np.flatnonzero(s.keep&~s.visible)
        take=np.r_[np.flatnonzero((s.keep&s.visible)|s.active),rng.permutation(outer)[:7]]
        if not len(take):continue
        ix=slice(offset,offset+len(take));offset+=len(take)
        spans.append((ix,s.active[take],s.keep[take],s.hint[take],s.normal))
        samples.append({key:q[key][take]for key in ('pixels','box','area')})
    data={k:np.concatenate([s[k]for s in samples])for k in samples[0]}
    batch=block35(data,slice(None));return batch,spans
def weak(net,batch,spans,rng):
    v=batch['pixels'].clone()
    axes=[j for j in (2,3)if rng.random()<.5]
    if axes:
        v=v.flip(axes)
        for d in axes:
            for k in (8,11,19):v[:,k+3-d]=255-v[:,k+3-d]
    # Each photograph gets a single color transform. This preserves piece-to-neighbour evidence.
    for ix,*_ in spans:
        x=v[ix,:3].float()/255.
        bias=torch.rand(1,3,1,1,device='cuda')
        x=(x*(.89+.22*bias)+rng.uniform(-.034,.034)).clip(0,1)**rng.uniform(.86,1.17)
        v[ix,:3]=(255*x+1.35*torch.randn_like(x)).round().clip(0,255).to(v.dtype)
    z,site=input35(v,batch['box'][:,2],batch['area'].float(),True,rng.random()>.13)
    with torch.autocast('cuda',dtype=torch.bfloat16):scores,pred=net(z,site)
    if axes:pred=pred.flip(axes);site=site.flip(axes)
    positives=[];hard=[];stable=[];evidence=[];clean=[]
    pix=pred.softmax(1)[:,1]
    for ix,ispos,isneg,loc,norm in spans:
        logits=scores[ix]
        if ispos.any():
            mask=torch.as_tensor(ispos,device='cuda')
            sim=logits[mask]
            # Average of the selected logits, weighted toward the most likely member of the group.
            a=F.softmax(sim.detach()/.7,dim=0)
            positives.append((a*sim).sum())
            good=torch.as_tensor(loc[ispos],device='cuda')
            view=pix[ix][mask]
            k=good.flatten(1).sum(1).clip(1,12).float()
            top=(view*good).flatten(1).topk(12,dim=1).values.sum(1)/k
            evidence.append(-(a*top.clamp(.0001,1.).log()).sum())
        if isneg.any():
            mask=torch.as_tensor(isneg,device='cuda')
            value=logits[mask]
            stable.append(F.softplus(value+.50).mean())
            peak=(pix[ix][mask]*site[ix,0][mask]).flatten(1).amax(1).mean()
            clean.append(peak)
            if norm:hard.append(value.max())
    high=torch.stack(hard);low=torch.stack(positives)
    pair=F.softplus(2.45+high[:,None]-low[None]).mean()
    miss=F.softplus(1.20-low).mean()
    safe=F.softplus(1.0+high).mean()+.40*torch.stack(stable).mean()
    return .84*miss+.88*safe+.32*pair+.40*torch.stack(evidence).mean()+.12*torch.stack(clean).mean()
def replay(d,rng):
    # Allocate up to half the batch to difficult small changes. Keep a regular stream of normal/covered negatives.
    n=len(d['paired'])
    count=max(1,min(4,n,int(270/(2*max(d['lengths'].max(),1)))))
    tiny=np.where((d['positive']>0)&(d['area']<350))[0]
    tiny=np.unique(d['index'][tiny]);slots=np.where(np.isin(d['paired'][:,1],tiny))[0]
    chosen=list(rng.permutation(slots)[:max(1,count//2)])
    rest=[v for v in rng.permutation(n)if v not in chosen]
    frames=chosen+rest[:count-len(chosen)]
    return next(editbatches39(d,['edits',0,[frames],[int(rng.integers(4))]]))
def replay_dev():
    for i in range(len(choices39()['dev'])):
        r=fetch39('dev',i)
        yield NS(lo=r,hi=r,context=colors35(r),labels=truth39('dev',i),i=i)
def sim_summary(items,cut):
    sub=[v for v in items if v['visible']]
    def stat(vals):
        return dict(n=len(vals),exact=sum(x['strict']and x['altered']>=cut for x in vals),paired=sum(x['strict']and x['altered']>=cut and x['nominal']<cut for x in vals))
    return dict(clean=len(items),false=sum(x['nominal']>=cut for x in items),hidden=sum(x['equal']for x in items),
        hidden_changed=sum(x['equal']and not x['consistent']for x in items),visible=stat(sub),
        missing=stat([x for x in sub if x['kind']=='missing']),small=stat([x for x in sub if x['small']]),partial=stat([x for x in sub if x['partial']]))
def eval_sim(net,dev,base,weights,cut,role='dev'):
    results={w:[]for w in weights}
    for j,s in enumerate(dev):
        out=forward39(net,s.hi,s.context)
        if base is None:s.before=out
        for w in weights:
            ctrl=s.before if base is None else base[j].before
            a=out if w==1 else fuse(ctrl,out,w)
            results[w].extend(measure39(role,s.i,basic35(a),s.labels))
    return {w:sim_summary(vals,cut)for w,vals in results.items()}
def eval_real(net,items,gate,weights,before=False):
    results={w:[]for w in weights}
    for s in items:
        out,c=single(s,net)
        if before:s.before,s.ctx=single(s,net,False)
        for w in weights:
            est=out if w==1 else fuse(s.before,out,w)
            results[w].append(measure(s,verdict(s,est,s.ctx if w==0 else c,gate)))
    return {w:summarize(r)for w,r in results.items()}
def qualify(row,ref):
    x=row['real'];old=ref['real'];q=row['sim'];prior=ref['sim']
    ok=(x['false_mark']<=old['false_mark']and x['wrong_mark']<=old['wrong_mark']and
        q['false']<=max(prior['false']+2,.06*q['clean'])and q['missing']['exact']>=prior['missing']['exact']-2)
    def hit(k):return q[k]['exact']/max(1,q[k]['n'])
    n=max(x['errors'],1)
    merit=(.23*x['marked_roi']/n+.12*x['marked_group']/n+.15*x['auc']+.13*hit('small')+.27*hit('visible')+.10*hit('partial')-.65*q['false']/q['clean']-.20*x['false_alarm']/x['normal'])
    return dict(eligible=bool(ok),merit=round(merit,6))
def load81(e,record=None):
    choice=rd(O/'training.json')if record is None else record
    item=choice['chosen'];epoch=item['epoch']
    e.extra=None;e.mix=item['weight']
    if epoch:
        data=(O/('epoch-%d.safetensors'%epoch)).read_bytes()
        assert sha(data)==choice['states'][str(epoch)]['sha']
        e.extra=deepcopy(e.model);e.extra.load_state_dict(load(data));e.extra.eval().requires_grad_(False)
    e.tag='81-checked'if epoch or e.mix else e.tag
    return e
def run():
    e=chosen47();seed25(RULE['seed'])
    initial=deepcopy(e.model).requires_grad_(False)
    train=[teach(s)for s in dataset('train',e.vision)]
    pos=[a for a in train if a.active.any()];neg=[b for b in train if b.normal and b.keep.any()]
    assert len(pos)>=13 and len(neg)>=20
    stats=dict(confirmed_changes=len(pos),healthy=len(neg),trained_sites=sum(int(s.active.sum())for s in pos))
    print('Weak real supervision',stats,flush=True)
    dev=list(dataset('dev',e.vision));sim=list(replay_dev())
    freeze(O/'design.json',dict(settings=RULE,source=filehash(V/'protocol.json'),engine=e.tag,gate=e.gate,counts=stats,
           code=src('fit81','detail81','lab81','batches39','expert35','metric39')))
    net=deepcopy(e.model).requires_grad_(True)
    optim=torch.optim.AdamW(net.parameters(),lr=RULE['lr'],weight_decay=.018)
    total=RULE['epochs']*RULE['updates']
    schedule=torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=RULE['lr'],total_steps=total,pct_start=.13,final_div_factor=14.)
    rng=np.random.default_rng(RULE['seed']);rng2=np.random.default_rng(8105)
    count=len(choices39()['train'])
    order=np.concatenate([rng2.permutation(count)for _ in range(1+total//count)])[:total]
    history=[];states={};seq=0
    timing=time.time();seen=Counter()
    for epoch in range(RULE['epochs']+1):
        if epoch:
            net.train();losses=[]
            def take(i):return fetch39('train',int(i))
            # Bound RAM by keeping at most three compressed batches in flight.
            from collections import deque
            with ThreadPoolExecutor(2)as pool:
                stop=seq+RULE['updates'];queue=deque()
                for index in range(seq,stop):
                    queue.append(pool.submit(take,order[index]))
                    if len(queue)<3 and index<stop-1:continue
                    while queue:
                        batch=replay(queue.popleft().result(),rng)
                        seen['sites']+=len(batch['area']);seen['pairs']+=len(batch['links'])//2
                        seen['small_changed']+=int(((batch['area']<350)&(batch['positive']>0)).sum())
                        seen['occluded_pixels']+=int((batch['gold']==3).sum())
                        optim.zero_grad(set_to_none=True)
                        x,spans=group((pos,neg),rng)
                        local=weak(net,x,spans,rng)
                        cost,_=penalty39(batch,forward_batch39(net,batch),True)
                        joint=cost+.39*local
                        joint.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                        optim.step();schedule.step();seq+=1
                        losses.append([float(cost.detach()),float(local.detach())])
                        if index<stop-1:break
            assert seq==stop
            state={k:v.detach().cpu().contiguous().clone()for k,v in net.state_dict().items()}
            blobdata=save(state)
            blob(O/('epoch-%d.safetensors'%epoch),blobdata)
            changes=sum(int((p-q).ne(0).sum())for p,q in zip(net.parameters(),initial.parameters()))
            states[str(epoch)]=dict(sha=sha(blobdata),changes=changes,loss=np.asarray(losses).mean(0).round(5).tolist())
            assert changes>0
        net.eval()
        weights=[.5,1.]if epoch else[0.,1.]
        reality=eval_real(net,dev,e.gate,weights,not epoch)
        comparison=eval_sim(net,sim,sim if epoch else None,weights,e.gate['ordinary'])
        for w in weights:
            item=dict(epoch=epoch,weight=w,real=reality[w],sim=comparison[w])
            item.update(qualify(item,history[0]if history else item));history.append(item)
            print('dev',epoch,w,'measured site',item['real']['marked_roi'],'auc',item['real']['auc'],'render',item['sim']['visible']['exact'],'fp',item['sim']['false'],'ok',item['eligible'],'score',item['merit'],int(time.time()-timing),'s',flush=True)
    best=max((r for r in history if r['eligible']),key=lambda q:q['merit'])
    seen['distinct_OMR_training_entries']=len(set(order));seen['updates']=seq
    assert seq==total
    freeze(O/'training.json',dict(plan=filehash(O/'design.json'),chosen=best,states=states,history=history,replay=dict(seen),automatic=False))
    print('locked comparator',best['epoch'],best['weight'],dict(seen),flush=True)
if __name__=='__main__':run()
