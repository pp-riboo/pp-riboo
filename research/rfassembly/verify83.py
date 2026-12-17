"""Train the same two-surface network from v81 with equal-budget replay control.
Keep a validation scorecard for each epoch; never consult regression labels in training."""
from fit81 import *
from detector83 import BASE,lock83,write83
from regions83 import get83,plan83,REG,targets82,init82
from collections import deque
from functools import lru_cache
from metric39 import measure39
from fractions import Fraction
SPEC=dict(seed=830203,epochs=3,lr=.000027,mix=.5,
    policy='V81 selected verifier as initial network, always blended with v39 at fixed 0.5. Full coverage passes of v82 paired RGB with perturbations + weak real MIL. Equal updates control draws v39 with same optimizer, real groups, and loss. Covered controls remain intact. No test-based thresholds.',
    objective='Modified crops replay dense target and within-pair ranking. True absence, structural change and obstruction not interchangeable. Clean occurrence maximum and pixel losses. Real MIL applied once per update with two correct/changed groups; common update count, no extra real shots.',
    selection='Base eligible. Require no increase in marked wrong/normal real or raw normal alerts, preserve real located count, OMR false alarms within one nominal, covered within one, omission exact at least baseline. Score 28% omission, 15% small, 14% partial, 15% all strict, 12% real AUC and 16% real exact, minus nominal and covered false alerts. Fixed threshold, 296 fresh and 390 prior development RGB. Repeated conditions are regression, not independent products.',
    trial='Reserve entire 75 v39 OMR products for new-view blind regression, separately evaluate v81 held stages. No layer jointly fine-tuned with camera. No automatic approval.')
def vpath(which):
    assert which in ('paired','control')
    return BASE/('change-'+which)
def plan_epoch(s,which,epoch):
    names=len(choices39()['train'])
    chunks=[]
    rng=np.random.default_rng(SPEC['seed']+38*epoch)
    for i in range(names):
        length,maximum=s[i]
        capacity=min(4,max(1,175//maximum))
        assignments=rng.permutation(length)
        chunks.append((i,[assignments[j:j+capacity].tolist()for j in range(0,length,capacity)]))
    rng.shuffle(chunks)
    if which=='paired':return chunks
    return [(i,[None]*len(rows)) for i,rows in chunks]
def tally83():
    # Only lengths are retained, not pixel features or answers.
    out=[]
    for ix in range(len(choices39()['train'])):
        meta=rd(REG/'train'/('%04d.json'%ix))
        with np.load(REG/'train'/('%04d.npz'%ix),allow_pickle=False)as data:
            n=len(data['paired']);m=int(data['lengths'].max())
            assert 2*n==meta['counts']['images']and 0<m<180
            out.append([n,m])
    return out
def stream83(plan,which,epoch):
    def retrieve(i):
        return get83('train',i)if which=='paired'else fetch39('train',i)
    rng=np.random.default_rng(830082+epoch)
    with ThreadPoolExecutor(2)as pool:
        it=iter(plan);q=deque()
        def enqueue():
            item=next(it,None)
            if item is not None:q.append((item,pool.submit(retrieve,item[0])))
        for j in range(4):enqueue()
        while q:
            (i,batches),task=q.popleft()
            enqueue()
            v=task.result()
            if which=='paired':
                assert sorted(j for b in batches for j in b)==list(range(len(v['paired'])))
                unit=['edits',i,batches,rng.integers(4,size=len(batches)).tolist()]
                yield from editbatches39(v,unit)
            else:
                for _ in batches:yield replay(v,rng)
def dev83():
    for i in range(len(choices39()['dev'])):
        d=get83('dev',i)
        yield NS(hi=d,context=colors35(d),labels=targets82('dev',i),i=i,origin='added')
    for s in replay_dev():
        s.origin='previous';yield s
def aggregate83(rows,cut):
    sim=sim_summary(rows,cut)
    neg=[x for x in rows if x['kind']=='covered']
    sim['obstructed']=dict(n=len(neg),alerts=sum(x['altered']>=cut for x in neg))
    for k in ['shift','rotate','replace','paint']:
        mask=[x for x in rows if x['kind']==k and x['visible']]
        sim[k]=dict(n=len(mask),exact=sum(v['strict']and v['altered']>=cut for v in mask))
    return sim
def evaluate83(e,net,sim,realdata,first):
    xs=[];ys=[]
    for i,s in enumerate(realdata):
        if first:s.before=single(s,e.model,False)[0]
        b,ctx=single(s,net)
        merged=fuse(s.before,b,e.mix)
        xs.append(measure(s,verdict(s,merged,ctx,e.gate)))
    for s in sim:
        if first:s.before=forward39(e.model,s.hi,s.context)
        second=forward39(net,s.hi,s.context)
        joined=basic35(fuse(s.before,second,e.mix))
        ys.extend(measure39('dev',s.i,joined,s.labels))
    return dict(real=summarize(xs),sim=aggregate83(ys,e.gate['ordinary']))
def qualify83(row,ref):
    x=row['real'];b=ref['real'];q=row['sim'];prev=ref['sim']
    safe=(all(x[k]<=b[k]for k in ['wrong_mark','false_mark','false_alarm'])and x['marked_roi']>=b['marked_roi']and
         q['false']<=prev['false']+1 and q['obstructed']['alerts']<=prev['obstructed']['alerts']+1 and
         q['missing']['exact']>=prev['missing']['exact'])
    def rate(k):return q[k]['exact']/max(q[k]['n'],1)
    merit=(.28*rate('missing')+.15*rate('small')+.14*rate('partial')+.15*rate('visible')+.12*x['auc']+.16*x['marked_roi']/max(1,x['errors'])-
       q['false']/q['clean']-.18*q['obstructed']['alerts']/max(1,q['obstructed']['n']))
    return dict(eligible=bool(safe),score=round(merit,7))
def train83(which):
    dest=vpath(which)
    if (dest/'selection.json').exists():return
    init82()
    e=load81(chosen47());seed25(SPEC['seed'])
    assert e.extra is not None and e.mix==SPEC['mix']
    sampled=[teach(s)for s in dataset('train',e.vision)]
    groups=([a for a in sampled if a.active.any()],[b for b in sampled if b.normal and b.keep.any()])
    dev=list(dataset('dev',e.vision))
    sim=list(dev83())
    assert len(sim)==74
    sizes=tally83();n=SPEC['epochs']
    plans=[plan_epoch(sizes,which,j)for j in range(n)]
    steps=sum(len(chunk)for plan in plans for i,chunk in plan)
    summary=dict(arm=which,updates=steps,settings=SPEC,initial=filehash(O/'training.json'),counts=[len(g)for g in groups],dev=len(dev),
            recipe=filehash(REG/'train.json'),camera=e.tag,params=src('verify83','regions83','fit81','batches39','expert35'),gate=e.gate)
    lock83(dest/'plan.json',summary)
    print('ready',which,len(dev),len(sim),'steps',steps,flush=True)
    net=deepcopy(e.extra).requires_grad_(True)
    opt=torch.optim.AdamW(net.parameters(),lr=SPEC['lr'],weight_decay=.018)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=SPEC['lr'],total_steps=steps,pct_start=.12,final_div_factor=14.)
    timing=time.time();traces=[];seen=Counter();rng=np.random.default_rng(SPEC['seed'])
    for epoch in range(n+1):
        errors=[];delta=0;h=None
        if epoch:
            net.train()
            for batch in stream83(plans[epoch-1],which,epoch):
                opt.zero_grad(set_to_none=True)
                realbatch,spans=group(groups,rng)
                supervised=weak(net,realbatch,spans,rng)
                penalty,_=penalty39(batch,forward_batch39(net,batch),True)
                mixed=penalty+.25*supervised
                mixed.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step();scheduler.step()
                errors.append([float(penalty.detach()),float(supervised.detach())])
                seen['steps']+=1;seen['sites']+=len(batch['area']);seen['pairs']+=len(batch['links'])//2
                seen['positives']+=int(batch['positive'].sum())
                seen['occluded_pixels']+=int((batch['gold']==3).sum())
                if seen['steps']%150==0:print('GPU',which,epoch,seen['steps'],steps,seen['pairs'],'pairs',np.mean(errors,0).round(3),int(time.time()-timing),'s',flush=True)
            if which=='paired':assert seen['pairs']==2500*epoch
            params={k:p.cpu().contiguous().clone()for k,p in net.state_dict().items()}
            b=save(params);h=sha(b);write83(dest/('net-%d.safetensors'%epoch),b)
            delta=sum(int((p!=q).sum())for p,q in zip(net.parameters(),e.extra.parameters(),strict=True));assert delta>0
        net.eval()
        row=evaluate83(e,net,sim,dev,epoch==0)
        row.update(qualify83(row,traces[0]if traces else row))
        row.update(epoch=epoch,sha256=h,changed=delta,loss=np.mean(errors,0).round(6).tolist()if epoch else None,seen=dict(seen))
        traces.append(row)
        lock83(dest/('val-%d.json'%epoch),row)
        print('dev',which,epoch,row['real']['marked_roi'],row['sim']['visible'],'omissions',row['sim']['missing'],'fp',row['sim']['false'],'guard',row['eligible'],row['score'],flush=True)
    assert seen['steps']==steps
    choice=max((c for c in traces if c['eligible']),key=lambda child:child['score'])
    lock83(dest/'selection.json',dict(plan=filehash(dest/'plan.json'),history=traces,choice=choice,stats=dict(seen)))
    print('local choice',which,choice['epoch'],flush=True)
def freeze83():
    branches={w:rd(vpath(w)/'selection.json')for w in ('control','paired')}
    base=branches['control']['history'][0];assert branches['paired']['history'][0]==base
    pick=[('base',base)]+[(k,x['choice'])for k,x in branches.items()]
    selected=max(pick,key=lambda x:x[1]['score'])
    lock83(BASE/'locked.json',dict(arm=selected[0],selected=selected[1],plans={a:filehash(vpath(a)/'selection.json')for a in branches},
           detector=filehash(BASE/'detector.json'),fit=src('verify83','detector83'),automatic=False))
    print('locked',selected[0],selected[1]['epoch'],flush=True)
def use83(e,which=None,challenger=None):
    spec=rd(BASE/'locked.json')
    assert filehash(BASE/'detector.json')==spec['detector']
    if which is None:which=spec['arm']
    if which=='base':return e
    d=vpath(which)
    assert filehash(d/'selection.json')==spec['plans'][which]
    q=rd(d/'selection.json')
    c=q['choice']if challenger is None else q['history'][challenger]
    if c['epoch']==0:return e
    b=(d/('net-%d.safetensors'%c['epoch'])).read_bytes()
    assert sha(b)==c['sha256']
    e.extra.load_state_dict(load(b),strict=True);e.extra.eval()
    return e
if __name__=='__main__':
    for a in sys.argv[1:]:
        if a=='lock':freeze83()
        else:train83(a)
