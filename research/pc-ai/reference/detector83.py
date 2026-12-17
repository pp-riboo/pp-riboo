"""Continue the v81 detector, including its internal DINOv2 block 11.
Compare the new CAD distribution against equal steps of the old CAD sampler.
No ground-truth transfer to the pose path or to inference."""
from vision81 import *
from audit82 import answers82,rgb82,sealed82,index82,init82
from functools import lru_cache
from collections import deque
BASE=P/'v83'
PLAN=dict(epochs=5,updates=160,seed=830917,lr=dict(rf=1.36e-5,dino=1.35e-6,projector=5e-6),
          objective='Same RF-DETR seg small architecture. Sparse supervision, training-only projected masks on 31146 with uncertainty removed, MobileBrick and actual visible synthetic instance masks. Keep original camera stream frozen.',
          comparison='Both arms start at selected 81. Two real + one public + one synthetic per update. Synthetic alternates exposure from new paired OMR observations vs v25 CAD control. Same seed, optimizer steps, gradient clipping and development set; no step number input, no hold pixels.',
          adoption='fixed 0.35. Max dev score from vision81. Retain local and public recall within 0.012, no increase local off-target, public off-target increase <=0.08, no local small recall decrease. No automatic approval.',
          flow='Only changes the candidate-localisation path. Select independently of the local verifier from dev only.')
def write83(path,data):
    assert path.resolve()==path and path.is_relative_to(BASE)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert sha(data)==filehash(path)
    else:
        with path.open('xb')as f:f.write(data)
def lock83(path,thing):
    write83(path,json.dumps(thing,sort_keys=True,indent=1,allow_nan=False).encode())
def examples83():
    pool=[]
    for i in range(sealed82('train')['stats']['products']):
        from audit82 import path82
        count=rd(path82('train',i)/'sealed.json')['n']
        pool.append((i,count))
    # Round-robin assembly coverage, shuffled without replacement.
    random=np.random.default_rng(PLAN['seed']+230)
    order=[random.permutation(n).tolist()for i,n in pool]
    return [(int(i),order[i][j])for j in range(max(map(len,order)))for i in random.permutation(len(pool))if j<len(order[i])]
@lru_cache(6)
def elements83(i):
    q=answers82('train',i)
    return rgb82('train',i),q.observed.reshape(-1,384,384)[q.order]
def cad83(idx,rng):
    i,j=idx
    images,masks0=elements83(i)
    flip=rng.random()<.5
    # A covered control can cover the entire assembly. It stays in the verifier
    # stream, but cannot supervise an instance mask. Cycle within this product.
    for advance in range(len(images)):
        pos=(j+advance)%len(images)
        im,m=images[pos],masks0[pos]
        if flip:im=im[:,::-1];m=m[:,::-1]
        keys=np.unique(m);keys=keys[keys!=0]
        out=target25(im,m,keys,fg=np.uint8(m>0),limit=24)
        if out is None:continue
        assert 0<len(out['numbers'])<=100
        out['rgb']=photo25(im,rng,True);out['observed']=(i,pos)
        return out
    raise ValueError('No visible annotated instance for training product')
def valid83(r,old):
    return bool(all(r[k]['recall']>=old[k]['recall']-.012 for k in ('local','public'))and
        r['local']['small']>=old['local']['small']and r['local']['extras']<=old['local']['extras']and r['public']['extras']<=old['public']['extras']+.08)
def detdir(which):
    assert which in ('control','paired')
    return BASE/('rf-visible-'+which)
def arm(which):
    dest=detdir(which)
    if (dest/'selection.json').exists():return
    init82();seed25(PLAN['seed']);assert torch.cuda.is_available()
    net=latest28().net
    parent=rd(OUT/'choice.json')['choice'];update(net,parent)
    groups,keys=params(net)
    names={label:[name for name,p in net.named_parameters()if any(p is x for x in ps)]for label,ps in groups.items()}
    initial={k:v.detach().cpu().clone()for k,v in net.named_parameters()if k in keys}
    print(which,'start RF',parent,{g:sum(p.numel()for p in ps)for g,ps in groups.items()},flush=True)
    train=real('train');dev=real('dev');pub=public('dev')
    ids=order25('train');new=examples83();cad=len(cad25('train'))
    unused,criterion=rf21.model(START21/'detector.safetensors');del unused
    loss=Sparse25(criterion)
    opt=torch.optim.AdamW([dict(params=g,lr=PLAN['lr'][k]) for k,g in groups.items()],weight_decay=.02)
    total=PLAN['epochs']*PLAN['updates']
    cyc=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=[PLAN['lr'][k] for k in groups],total_steps=total,pct_start=.12,final_div_factor=12.)
    rng=np.random.default_rng(PLAN['seed'])
    def loop(n):return np.concatenate([rng.permutation(n)for _ in range(1+total//n)])[:total]
    tasks=list(zip(loop(len(train)),loop(len(train)),loop(len(ids)),loop(cad),rng.integers(2**30,size=total),range(total),strict=True))
    def builder(task):
        i,j,m,c,s,num=task;rr=np.random.default_rng(s)
        return [augmented(train[i],rr,False),augmented(train[j],rr,True),mobile_example25(*ids[m],rr,int(s%2)),
                cad83(new[num],rr)if which=='paired'else cad_example25(c,rr)]
    spec=dict(recipe=PLAN,which=which,start=filehash(OUT/'choice.json'),real=len(train),dev=len(dev),public_dev=len(pub),unique_public=len({e[2]for e in tasks}),
       requested_CAD=len(set(new[:total]))if which=='paired'else len({e[3]for e in tasks}),parent_data=filehash(index82('train')),code=src('detector83','vision81','sampling25','mix26'))
    lock83(dest/'plan.json',spec)
    start=time.time();hist=[];seen=0;realized=set();substitutions=0
    for epoch in range(PLAN['epochs']+1):
        vals=[];changed={};digest=None
        if epoch:
            width=PLAN['updates']
            with ThreadPoolExecutor(2)as pool:
                feed=iter(tasks[(epoch-1)*width:epoch*width])
                pending=deque([pool.submit(builder,next(feed))for _ in range(4)])
                while pending:
                    inputs=pending.popleft().result()
                    if which=='paired':
                        realized.add(inputs[-1]['observed'])
                        substitutions+=int(inputs[-1]['observed']!=new[seen])
                    seen+=1
                    task=next(feed,None)
                    if task is not None:pending.append(pool.submit(builder,task))
                    opt.zero_grad(set_to_none=True)
                    cost=mask_step26(net,loss,inputs)
                    cost.backward()
                    torch.nn.utils.clip_grad_norm_([p for ps in groups.values()for p in ps],.55,error_if_nonfinite=True)
                    opt.step();cyc.step()
                    vals.append(float(cost.detach()))
                    if seen%40==0:print('GPU',which,seen,total,'loss',round(float(np.mean(vals)),4),'sec',int(time.time()-start),flush=True)
            state={k:p.detach().cpu().contiguous().clone()for k,p in net.named_parameters()if k in keys}
            changed={g:sum(int((state[n]!=initial[n]).sum())for n in names[g])for g in groups}
            assert min(changed.values())>0
            b=save(state);digest=sha(b);write83(dest/('rf-%d.safetensors'%epoch),b);del b,state
        info=report(net,dev,pub)
        item=dict(epoch=epoch,dev=info,changes=changed,loss=round(float(np.mean(vals)),6)if vals else None,sha256=digest,
                  eligible=valid83(info,hist[0]['dev'])if epoch else True)
        lock83(dest/('val-%d.json'%epoch),item)
        hist.append(item)
        print('dev',which,epoch,info['local']['recall'],info['local']['small'],info['public']['recall'],info['public']['extras'],item['eligible'],info['score'],flush=True)
    assert seen==total
    choice=max((r for r in hist if r['eligible']),key=lambda r:r['dev']['score'])
    lock83(dest/'selection.json',dict(plan=filehash(dest/'plan.json'),choice=choice,history=hist,steps=seen,replacements=substitutions,distinct=len(realized)if which=='paired'else spec['requested_CAD']))
    print('local selection',which,choice['epoch'],flush=True)
    elements83.cache_clear()
def decide():
    table={a:rd(detdir(a)/'selection.json')for a in ('control','paired')}
    start=table['control']['history'][0]
    assert table['paired']['history'][0]==start
    options=[('base',start)]+[(a,q['choice'])for a,q in table.items()]
    name,win=max(options,key=lambda t:t[1]['dev']['score'])
    lock83(BASE/'detector.json',dict(parent=filehash(OUT/'choice.json'),arm=name,selected=win,sources={k:filehash(detdir(k)/'selection.json')for k in table}))
    print('detector lock',name,win['epoch'],win['dev']['score'],flush=True)
def apply83(net,arm=None):
    # Caller has already opened the v81 detector in a separate copy of the camera weights.
    result=rd(BASE/'detector.json')
    if arm is None:arm=result['arm']
    if arm=='base':return net
    d=detdir(arm)
    assert filehash(d/'selection.json')==result['sources'][arm]
    q=rd(d/'selection.json')['choice']
    if not q['epoch']:return net
    b=(d/('rf-%d.safetensors'%q['epoch'])).read_bytes()
    assert sha(b)==q['sha256'];s=load(b)
    assert set(s)==set(params(net)[1])
    assert not net.load_state_dict(s,strict=False).unexpected_keys
    return net.eval().requires_grad_(False)
if __name__=='__main__':
    for a in sys.argv[1:]:
        if a=='lock':decide()
        else:arm(a)
