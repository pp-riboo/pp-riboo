"""Continue the 39 local comparator with explicit real point supervision and within-part ranking on separate normal views."""
from real70 import *
from expert35 import block35,run35,penalty35,torch,F,region_after35
from crops35 import cropgrid35
from target67 import digest28,raw28,seed25,safebytes,load_file
from copy import deepcopy
from functools import lru_cache
ROOT=R70/'compare'
LEARN=dict(seed=701701,updates=210,save_every=35,max_lr=.000044,synthetic_stages=48,foreground_area=24,
   fixed='No modification of RF-DETR-Seg Small, DINOv2, pose or production 39. Copy Local35. Train decoder, change/point, vote and deep features. Original visibility thresholds retained.',
   procedure='Bird train only, real projected mask supervision and appearance ranking against nearest estimated normal view of same part. Replay 48 old OMR train products. Normal partners are separate photos, not pixel-registered duplicates. No test masks or camera labels in any model inputs.',
   selection='Unicorn development only. 3 cuts (original, no more than two dev normal alerts, no more than four); score 2*location_recall + .35*marked_recall - 1.25*normal_FPR. Earliest maximum and old on tie. Report original and calibrated parent. Secondary single-replay evaluation on Pig/Elephant after method frozen.',automatic=False)
def rules70():
    return dict(plan=LEARN,source=src('paired70','real70','surface38','crops35','expert35','palette35','localize35'),
       raw=filehash(AUX/'method.json'),prior=filehash(P/'v39/model/checkpoints.json'),replay=filehash(P/'v35/regions/train.json'))
def y70(name):
    if ROLES[name]=='legacy-test':assert (ROOT/'test-lock.json').exists()
    meta,masks=packet11(name,True)
    ids=rd(P/'v66/mad'/(name+'-input.json'))['indices']
    y=np.int32([meta[i]['label']for i in ids])
    assert set(y)=={0,1}
    return y,masks[ids].astype(bool)
def supervision(r,name='Bird'):
    assert ROLES[name]=='train'
    label,masks=y70(name)
    locations=cropgrid35(r['box'])
    coords=locations.astype('i').clip(0,383)
    match=masks[r['index'][:,None,None],coords[...,1],coords[...,0]]
    site=r['pixels'][...,27]>0
    frac=(match&site).sum((1,2))/site.sum((1,2)).clip(1)
    change=(frac>=.20)&(r['area']>=24)
    active=np.flatnonzero(change)
    # Annotations are 2D and do not identify a particular brick. Never use a partially matching slot as a confirmed negative.
    weight=np.where(change,np.sqrt(frac),np.where(frac<.04,1.,0.)).astype('f')
    gold=np.where(site,1+np.int8(match),0).astype('u1')
    gold[(frac>=.04)&~change]=0
    pairs=[]
    for j in active:
        standard=np.flatnonzero((label[r['index']]==0)&(r['number']==r['number'][j])&(r['area']>24))
        if not len(standard):continue
        dr=((r['rot'][r['index'][standard]]*r['rot'][r['index'][j]]).sum((1,2)))
        err=3.-dr+.23*np.abs(np.log(r['area'][standard]/r['area'][j]))
        pairs.append([int(j),*map(int,standard[np.argsort(err)[:3]])])
    assert len(pairs)>2
    save(ROOT/'training.json',dict(real_normal=int((label==0).sum()),real_missing=int(label.sum()),
        supported_images=len(set(r['index'][active])),regions=len(r['area']),matching=len(active),paired_slots=len(pairs),
        paired_images=len({r['index'][k[0]]for k in pairs}),rehearsal=LEARN['synthetic_stages'],unknown=int((weight==0).sum())))
    return dict(**r,gold=gold,positive=change,weight=weight),pairs
def collect(r,frames):
    sizes=r['lengths'];starts=np.r_[0,np.cumsum(sizes)[:-1]]
    take=starts[frames,None]+np.arange(max(sizes[frames]))[None]
    ok=np.arange(take.shape[1])[None]<sizes[frames,None]
    ids=take[ok];at=np.full(take.shape,-1);at[ok]=np.arange(len(ids))
    return block35(r,ids,at),ids
def loss_real(model,real,pairs,rng):
    selected=[pairs[j]for j in rng.choice(len(pairs),min(3,len(pairs)),replace=False)]
    comp=[(k[0],rng.choice(k[1:]))for k in selected]
    involved=np.unique(real['index'][np.array(comp).reshape(-1)])
    indices=np.r_[involved,rng.integers(0,len(real['lengths']),3)]
    batch,ids=collect(real,indices)
    batch['turn']=int(rng.integers(4))
    val,heat,site=run35(model,batch,True,True,True)
    objective,_=penalty35(batch,val,heat,site)
    table={i:j for j,i in enumerate(ids)}
    pa,ne=zip(*[(table[i],table[j])for i,j in comp])
    rank=F.softplus(1.2-val[list(pa)]+val[list(ne)]).mean()
    return objective+.48*rank
def forecast(model,r):
    # Labels and match pair indices are not accepted by this path.
    assert not any(k in r for k in ('gold','positive','weight'))
    clean={k:r[k]for k in ['pixels','area','box','number','index','lengths']}
    evidence=colors35(clean,256)
    out=direct38(model,True,evidence,clean,256)['neighbor']
    rank=np.argsort(-out['confidence'],axis=1,kind='stable')[:,:2]
    rows=np.arange(len(rank));a=rank[:,0];conf=out['confidence'][rows,a]
    risk=dict(**{k:out[k]for k in ['area','obstruction','wrong']},agreement=evidence['agreement'])
    n=int(r['number'].max())
    from types import SimpleNamespace
    core=guard38(SimpleNamespace(count=n),'transfer',out['confidence'],risk,r['support'],out['x'],out['y'],dict(ordinary=-.1,cautious=1.1),False)
    return dict(slot=core['number'][:,0],x=core['x'][:,0],y=core['y'][:,0],valid=core['slot_valid'],confidence=conf)
def report70(p,y,mask,cut):
    pos=(y==1)
    shown=(p['confidence']>=cut)&p['valid'];raw=p['confidence']>=cut
    location=mask[np.arange(len(y)),p['y'],p['x']]
    n=int((~pos).sum());m=int(pos.sum())
    marked=int((pos&shown).sum());fp=int((~pos&shown).sum());hits=int((shown&location&pos).sum())
    return dict(missing=m,normal=n,alert=int((raw&pos).sum()),alert_fp=int((raw&~pos).sum()),marked=marked,
        fp=fp,hit=hits,unfiltered=int((pos&location).sum()),merit=round((2*hits+.35*marked)/m-1.25*fp/n,7))
def train():
    initialize37();seed25(LEARN['seed']);save(ROOT/'policy.json',rules70())
    if (ROOT/'choice.json').exists():return
    e=chosen47();parent=e.model.eval().requires_grad_(False)
    ref=digest28(parent)
    b=deepcopy(parent)
    for name,p in b.named_parameters():p.requires_grad_(not name.startswith(('sense.','ctx.')))
    before=digest28(b);assert before==ref
    rng=np.random.default_rng(LEARN['seed'])
    real,pairs=supervision(regions70('Bird'))
    dev=regions70('Unicorn');y,mask=y70('Unicorn')
    replay=[int(j)for j in rng.choice(352,LEARN['synthetic_stages'],replace=False)]
    old={i:region_after35('train',i,'color')for i in replay}
    plan=dict(start=before,trainable=sum(p.numel()for p in b.parameters()if p.requires_grad),
          replay=replay,dev=filehash(AUX/'Unicorn.json'),train=filehash(AUX/'Bird.json'),setup=filehash(ROOT/'policy.json'))
    save(ROOT/'init.json',plan)
    print(rd(ROOT/'training.json'),flush=True)
    initial=e.gate['ordinary']
    optimizer=torch.optim.AdamW((p for p in b.parameters()if p.requires_grad),lr=LEARN['max_lr'],weight_decay=.012)
    schedule=torch.optim.lr_scheduler.OneCycleLR(optimizer,LEARN['max_lr'],total_steps=LEARN['updates'],pct_start=.16)
    history=[];tic=time.perf_counter();s=0.
    for it in range(LEARN['updates']+1):
        if it:
            b.train()
            optimizer.zero_grad(set_to_none=True)
            l=loss_real(b,real,pairs,rng)
            r=old[replay[(it-1)%len(replay)]]
            f,ids=collect(r,rng.choice(len(r['lengths']),4,replace=False));f['turn']=int(rng.integers(4))
            orig,_,_=run35(parent,f,True,True,False)
            preserve,_,_=run35(b,f,True,True,False)
            add,_=penalty35(f,*run35(b,f,True,True,True))
            loss=l+.66*add+.08*F.smooth_l1_loss(preserve,orig.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(b.parameters(),1.,error_if_nonfinite=True)
            optimizer.step();schedule.step();s+=float(loss.detach())
        if it%LEARN['save_every']:continue
        b.eval();pred=forecast(b,dev)
        val=np.sort(pred['confidence'][(y==0)&pred['valid']])[::-1]
        cuts=[float(initial)]+[float(np.nextafter(float(val[n]),np.inf)+1e-6)if len(val)>n else float(initial) for n in [2,4]]
        path=ROOT/f'local{it}.safetensors';write(path,safebytes(raw28(b)))
        stamp=digest28(b);assert (before==stamp)==(it==0)
        for k,cut in enumerate(cuts):
            quality=report70(pred,y,mask,cut)
            rec=dict(step=it,style=['original','two','four'][k],cut=cut,result=quality,file=path.name,hash=filehash(path),tensor=stamp,avg_loss=s/max(it,1))
            history.append(rec)
        print('step',it,'development',[(r['result']['hit'],r['result']['fp'])for r in history[-3:]],round(time.perf_counter()-tic),'s',flush=True)
    assert digest28(parent)==ref
    winner=max(history,key=lambda v:v['result']['merit'])
    candidate=max([q for q in history if q['step']],key=lambda v:v['result']['merit'])
    bestold=max(history[:3],key=lambda v:v['result']['merit'])
    save(ROOT/'choice.json',dict(selection=winner,trained=candidate,prior=history[0],prior_calibrated=bestold,history=history,original_unchanged=True,automatic=False))
    for r in (candidate,bestold):
        b.load_state_dict(load_file(str(ROOT/r['file'])))
        assert digest28(b)==r['tensor']and report70(forecast(b.eval(),dev),y,mask,r['cut'])==r['result']
    print('choice',winner['step'],candidate['step'],flush=True)
def evaluate():
    assert rd(ROOT/'policy.json')==rules70()
    reproduction=rd(AUX/'verified.json')
    q=rd(ROOT/'choice.json')
    names=['Pig','Elephant'];versions=['prior','prior_calibrated','trained']
    initialize37();e=chosen47();b=deepcopy(e.model)
    for name in names:
        data=regions70(name)
        for key in versions:
            v=q[key];f=ROOT/v['file'];assert filehash(f)==v['hash']
            b.load_state_dict(load_file(str(f)))
            pred=forecast(b.eval(),data)
            archive(ROOT/'replay'/(name+'-'+key+'.npz'),**pred)
    seal={p.name:filehash(p)for p in (ROOT/'replay').glob('*.npz')}
    save(ROOT/'test-lock.json',dict(choice=filehash(ROOT/'choice.json'),outputs=seal,automatic=False))
    result={}
    for name in names:
        y,mask=y70(name);result[name]={}
        for key in versions:
            with np.load(ROOT/'replay'/(name+'-'+key+'.npz'))as pred:
                result[name][key]=report70(pred,y,mask,q[key]['cut'])
    save(ROOT/'scores.json',result)
    print(result)
if __name__=='__main__':
    if 'train'in sys.argv:train()
    if 'eval'in sys.argv:evaluate()
