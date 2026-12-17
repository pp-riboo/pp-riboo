"""GPU contrast of single-slot and within-photo training, with frozen mobile geometry.
Synthetic oversight uses only train/dev. Real replay is memory-only.
"""
import copy, time, math, sys
from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
from stress86 import (matrix86,make_dev86,scores86,stats85,init82,seed25,torch,nn,loss as F,
    training85,batch85,photo85,mobile85,reality85,export84,log85,supported85,predictions85)
from mobile84 import save,load,new84,json84,src,sha,rd,filehash,P
from twins89 import stream,F as FRAME
from rules89 import A89,RUN,plan,WEIGHTS
ARMS=('control','twins')
def build_bank():
    records=[];weights=[];cover=[];stats=Counter()
    for _,q in stream('train'):
        a,b=map(int,q['target'])
        assert a!=b
        good=[supported85(q['x'][j],q['aux'][j],q['skip'],q['p'][j])&(q['iou'][j]>=.5) for j in range(4)]
        if good[3][a]:cover.append(q['x'][3,a])
        for j,i,other in ((1,a,b),(2,b,a)):
            stats['tried']+=1
            if not (good[0][i] and good[j][i] and good[j][other] and good[0][other]):continue
            if np.array_equal(q['x'][0,i],q['x'][j,i]):continue
            # Do not treat the intact neighbour as an independent easy negative.
            # All three share the lighting, projection and acquisition conditions.
            records.append(np.stack([q['x'][0,i],q['x'][j,i],q['x'][j,other]]))
            twin,same=map(int,q['flags']);small=int(q['area'][i]<350)
            weights.append(1+.50*twin+.30*small+.20*same)
            stats.update(valid=1,twins=twin,colour=same,small=small)
    stats['cover']=len(cover)
    assert len(cover)>0 and len(records)>0
    return NS(triples=torch.from_numpy(np.stack(records)).cuda(),covered=torch.from_numpy(np.stack(cover)).cuda(),
        stats=dict(stats),p=np.array(weights)/sum(weights))
def twin_dev():
    data=[];rows=[]
    for k,q in stream('dev'):
        a,b=map(int,q['target'])
        for j,i,sib in ((0,a,b),(1,a,b),(2,b,a),(3,a,b)):
            sup=supported85(q['x'][j],q['aux'][j],q['skip'],q['p'][j])
            sl=slice(len(data),len(data)+len(sup))
            data.extend(q['x'][j])
            rows.append(NS(sl=sl,role=[0,1,1,6][j],active=i,other=sib,
                small=bool(q['area'][i]<350),twin=bool(q['flags'][0]),same=bool(q['flags'][1]),
                geom=q['iou'][j,i]>=.5,mask=sup))
    return rows,torch.from_numpy(np.stack(data)).cuda()
@torch.no_grad()
def assess(net,bank,cut):
    rows,x=bank;pred=predictions85(net,x)
    result={k:Counter() for k in ['normal','covered','missing','small','twins','colour']}
    for r in rows:
        prob=pred[r.sl]
        eligible=r.mask&(prob[:,6:8].sum(1)<.4)
        score=np.where(eligible,prob[:,1:6].sum(1),-1)
        top=int(score.argmax());alarm=score[top]>=cut
        if r.role!=1:
            result['normal'if r.role==0 else'covered'].update(n=1,fp=int(alarm),all=int(eligible.all()))
            continue
        for g in ['missing']+(['small']if r.small else[])+(['twins']if r.twin else[])+(['colour']if r.same else[]):
            hit=bool(alarm and top==r.active and r.geom)
            result[g].update(n=1,hit=int(hit),wrong=int(alarm and not hit),neighbour=int(alarm and top==r.other),
               eligible=int(eligible[r.active]and r.geom),geom=int(r.geom),best=int(r.geom and top==r.active and eligible[top]))
    return {k:dict(c)for k,c in result.items()}
@torch.no_grad()
def metrics(net,dev,cut):
    net.eval()
    return dict(original=stats85(scores86(net,dev[0],False),cut)['stats'],
                handheld=stats85(scores86(net,dev[1],False),cut)['stats'],twins=assess(net,dev[2],cut))
def gates(at,base):
    reasons=[]
    for key,r in at.items():
        s=base[key]
        for cl,lab,sign in [('normal','fp',1),('covered','fp',1),('missing','wrong',1),('structure','wrong',1),
                    ('missing','hit',-1),('structure','hit',-1),('small','hit',-1),('real_normal','any',1),
                    ('real_error','wrong',1),('real_error','hit',-1)]:
            if not s.get(cl):continue
            assert r[cl]['n']==s[cl]['n']
            if (r[cl][lab]-s[cl][lab])*sign>0:reasons.append(key+'/'+cl+'/'+lab)
    if at['twins']['missing']['hit']<=base['twins']['missing']['hit']:reasons.append('twins/missing/no-gain')
    total=lambda a:sum(v['missing']['hit']for v in a.values())
    if total(at)<=total(base):reasons.append('total/no-gain')
    return dict(pass_all=not reasons,failures=reasons,strict=total(at))
def photo_group(t,n,rng):
    idx=torch.LongTensor(rng.choice(len(t.triples),n,p=t.p)).cuda()
    group=t.triples[idx].float().permute(0,1,4,2,3)/255.
    def rnd(d):return torch.rand(n,1,d,1,1,device='cuda')
    rgb=group[:,:,:3]
    noise=torch.randn_like(rgb[:,:1])*.010
    rgb=((rgb*(.9+.2*rnd(1))*(.95+.1*rnd(3))+.05*rnd(1)-.025).clip(0,1)**(.91+.18*rnd(1)))
    group[:,:,:3]=(rgb+noise).clip(0,1)
    if rng.random()<.5:group=group.flip(3)
    if rng.random()<.5:group=group.flip(4)
    return group.reshape(n*3,12,24,24)
def learn(net,frozen,data,rng,paired):
    old,new,t,real=data
    x,y,soft=batch85(old,rng)
    pr=new.pairs[rng.choice(len(new.pairs),20,p=new.prob)]
    ix=torch.LongTensor(np.r_[pr.T.reshape(-1),rng.choice(new.neg,28),rng.choice(new.hard,12)]).cuda()
    mobile=photo85(new.x[ix]);cy=new.y[ix]
    if rng.random()<.5:mobile=mobile.flip(2)
    if rng.random()<.5:mobile=mobile.flip(3)
    n=26
    triples=photo_group(t,n,rng)
    extra=photo85(t.covered[torch.LongTensor(rng.choice(len(t.covered),12)).cuda()])
    tlabels=torch.cat([torch.tensor([0,1,0],device='cuda').repeat(n),torch.full((len(extra),),6,dtype=torch.long,device='cuda')])
    groups=[real.groups[j]for j in rng.integers(len(real.groups),size=3)]
    samples=np.concatenate([rng.choice(real.neg,10),*groups])
    weak=photo85(real.x[torch.LongTensor(samples).cuda()])
    if rng.random()<.5:weak=weak.flip(3)
    batch=torch.cat([x,mobile,triples,extra,weak]).contiguous(memory_format=torch.channels_last)
    a,b,c,d=net(batch).split([len(x),len(mobile),len(tlabels),len(weak)])
    def ce(scores,labels):
        binary=F.binary_cross_entropy_with_logits(log85(scores),((labels>0)&(labels<6)).float())
        return .45*F.cross_entropy(scores,labels)+.65*binary
    with torch.no_grad():
        ref=(frozen(batch[:len(x)+len(mobile)])/1.5).softmax(1)
    replay=F.kl_div((torch.cat([a,b])/1.5).log_softmax(1),ref,reduction='batchmean')*2.25
    prev=ce(a,y)+.24*F.binary_cross_entropy_with_logits(log85(a),soft)
    p=log85(b)
    m=ce(b,cy)+.22*F.softplus(1.5+p[:20]-p[20:40]).mean()
    tg=ce(c,tlabels)
    if paired:
        normal,absent,other=log85(c[:3*n]).reshape(n,3).unbind(1)
        tg=tg+.37*F.softplus(1.8+other-absent).mean()+.20*F.softplus(1.35+normal-absent).mean()
    logits=log85(d)
    pos=torch.stack([torch.logsumexp(g,0)-math.log(len(g))for g in logits[10:].split([len(g)for g in groups])])
    neg=logits[:10]
    mil=F.softplus(.55-pos).mean()+F.softplus(neg+.9).mean()+.3*F.softplus(1.5+neg[:,None]-pos[None]).mean()
    return .50*prev+.79*m+.43*tg+.23*mil+.58*replay
def binary(net):
    return save({k:v.detach().cpu().contiguous()for k,v in net.state_dict().items()})
def fit(arm,seed,rules,data,initial):
    name=RUN/(arm+'-'+str(seed))
    checkpoint=name.with_suffix('.safetensors')
    details=name.with_suffix('.json')
    if details.is_file():
        rep=rd(details)
        assert rep['recipe']==filehash(RUN/'recipe.json')and rep['checkpoint']==filehash(checkpoint)
        return load(checkpoint.read_bytes()),rep
    assert not checkpoint.is_file()
    seed25(seed);rng=np.random.default_rng(seed)
    net=copy.deepcopy(initial).eval()
    net.requires_grad_(True)
    for block in list(net.blocks)[:3]:block.requires_grad_(False)
    pars=[p for p in net.parameters()if p.requires_grad]
    for p in net.modules():
        if isinstance(p,nn.BatchNorm2d):assert not p.training
    opt=torch.optim.AdamW(pars,lr=rules['lr'],weight_decay=.012)
    sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=rules['lr'],total_steps=rules['updates'],pct_start=.16)
    hist=[]
    for i in range(rules['updates']):
        opt.zero_grad(set_to_none=True)
        obj=learn(net,initial,data,rng,arm=='twins')
        obj.backward()
        torch.nn.utils.clip_grad_norm_(pars,1.3,error_if_nonfinite=True)
        opt.step();sched.step();hist.append(float(obj.detach()))
    assert all(math.isfinite(v)for v in hist)
    for k,v in net.state_dict().items():
        if ('running_'in k or 'batches_'in k or int(k.split('.')[1])<3):assert torch.equal(v,initial.state_dict()[k])
    drift=sum(float((p.detach()-q.detach()).square().sum())for p,q in zip(net.parameters(),initial.parameters()))**.5
    assert drift>0
    blob=binary(net)
    rep=dict(seed=seed,arm=arm,updates=len(hist),start=round(np.mean(hist[:50]).item(),5),end=round(np.mean(hist[-50:]).item(),5),
        trainable=sum(t.numel()for t in pars),delta_L2=round(drift,6),recipe=filehash(RUN/'recipe.json'),checkpoint=sha(blob))
    new84(checkpoint,blob);json84(details,rep)
    print(arm,seed,'first 50',rep['start'],'last 50',rep['end'],'L2',rep['delta_L2'],flush=True)
    return load(blob),rep
def run(preflight=False):
    init82();assert torch.cuda.is_available()
    control=plan();assert rd(A89/'rules.json')==control
    model=mobile85().requires_grad_(False)
    export84(model,RUN/'baseline.bytes',b'RBC5')
    assert filehash(RUN/'baseline.bytes')==control['baseline']
    initial=model.cuda().to(memory_format=torch.channels_last)
    seed25(control['seeds'][0])
    t=build_bank()
    print('train',t.stats,flush=True)
    dev=[make_dev86(),make_dev86(True),twin_dev()]
    base=metrics(initial,dev,control['threshold'])
    print('deployed',[(k,v['normal']['fp'],v['missing']['hit'],v['missing']['wrong'])for k,v in base.items()],flush=True)
    if preflight:return
    data=(training85(),matrix86(),t,reality85())
    info=dict(source=src('train89','rules89','twins89','student85','refit85','stress86','mobile84','augment86','phone85','patch85'),
        cuda=True,config=filehash(A89/'rules.json'),banks={s:filehash(FRAME/s/'ready.json')for s in ('train','dev')},
        counts=t.stats,replay=data[1].stats,omr=len(data[0].x),real_train_groups=len(data[-1].groups))
    json84(RUN/'recipe.json',info)
    records={'baseline':dict(dev=base,engine=control['baseline'])}
    for arm in ARMS:
        trials=[fit(arm,seed,control,data,initial)for seed in control['seeds']]
        state=copy.deepcopy(initial).cpu().eval()
        merged={}
        for name,val in state.state_dict().items():
            xs=[record[0][name]for record in trials]
            merged[name]=xs[0]if all(torch.equal(v,xs[0])for v in xs)else torch.stack(xs).double().mean(0).to(val.dtype)
        state.load_state_dict(merged)
        new84(RUN/(arm+'.safetensors'),binary(state))
        export84(state,RUN/(arm+'.bytes'),b'RBC5')
        measures=metrics(state.cuda().to(memory_format=torch.channels_last),dev,control['threshold'])
        keep=gates(measures,base)
        print(arm,[(k,v['normal']['fp'],v['missing']['hit'],v['missing']['wrong'])for k,v in measures.items()],keep,flush=True)
        records[arm]=dict(endpoints=[v[1]for v in trials],engine=filehash(RUN/(arm+'.bytes')),dev=measures,gates=keep)
    candidates=[a for a in ARMS if records[a]['gates']['pass_all']]
    chosen=max(candidates,key=lambda a:(records[a]['gates']['strict'],a=='twins'),default='baseline')
    json84(RUN/'decision.json',dict(recipe=filehash(RUN/'recipe.json'),arms=records,candidate=chosen,apk_changed=False))
    print('candidate',chosen,'app unchanged',flush=True)
if __name__=='__main__':run('preflight'in sys.argv)
