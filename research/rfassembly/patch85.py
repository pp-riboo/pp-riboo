"""Distill the unmodified 81 patch ensemble to a tiny color+geometry student.
Only project synthetic training pairs on disk. Anonymous approved train checks in RAM."""
from mobile84 import M,P,src,rd,filehash,new84,json84,export84,unit,sha,init82
from regions83 import get83,REG,answers82,save82,load30,choices39
from fit81 import load81,chosen47,fetch39,seed25,torch,dataset,teach,NS
from regions39 import answers39
from localize35 import serial35
import time,sys,numpy as np
from collections import Counter,deque
from concurrent.futures import ThreadPoolExecutor
B=P/'v85'
T=B/'teacher'
CHANNELS=[0,1,2,14,15,16,22,23,24,18,26,27]
TYPES=['normal','missing','shift','rotate','replace','paint','covered','misaligned']
SPEC=dict(teacher='V81 v39 plus 81/2 calibrated high-detail verifier at fixed half. Neither teacher output nor RGB retained for private real shots. Raw synthetic RGB + projected nominal and behind colors, masks, observed foreshortened slot. No RF or geometry index as input to student.',
    hard='All foreground crops with enough visible material, retain every supervised positive, its intact opposite number, and high-scoring nominal negatives; subsample regular easy negatives. Occlusion and projection errors are negatives for change.',
    recipe='Paired OMR crops train only, two banks with historical v39 family allocation. No test or dev for learning. A weak RGB assigned group never identifies a unique design.',channels=CHANNELS,classes=TYPES)
def down85(d):
    # Center of each 2x2 cell. Matches the exact 48-sample coordinate formula in crops35.
    return np.ascontiguousarray(d['pixels'][:,1::2,1::2][:,:,:,CHANNELS])
@torch.inference_mode()
def teach85(d,engine):
    a=serial35(engine.model,d,True,True)
    b=serial35(engine.extra,d,True,True)
    return (1.-engine.mix)*a['prob']+engine.mix*b['prob']
def label85(data,q,engine,index):
    prob=teach85(data,engine)
    n=len(prob);indices=data['index']
    tags=np.zeros(n,'u1');gold=data['gold']
    visible=(gold>0).sum((1,2))
    coverage=(gold==3).sum((1,2))/visible.clip(1)
    bad=(gold==4).sum((1,2))/visible.clip(1)
    active=(data['positive']>0)&(data['weight']>.0)
    conf=(data['weight']>.0)&(visible>=12)
    tags[coverage>.25]=6;tags[bad>.42]=7
    kinds=np.array([TYPES.index(l['kind'])for l in q.rows])
    order=q.order[indices]
    tags[active]=kinds[order[active]//2]
    assert np.all((order[active]%2)==1)and np.max(tags[active],initial=0)<=5
    rng=np.random.default_rng(index+850067)
    chosen=set(np.where(active)[0].tolist())
    for frame in range(len(data['lengths'])):
        present=np.flatnonzero((indices==frame)&conf)
        if len(present)==0:continue
        chosen.update(present[np.argsort(-prob[present])[:3]].tolist())
        chosen.update(rng.permutation(present)[:2].tolist())
        difficult=present[tags[present]>=6]
        chosen.update(rng.permutation(difficult)[:2].tolist())
    paired=[]
    for p in np.flatnonzero(active):
        f=data['paired'][order[p]//2,0];other=np.flatnonzero((indices==f)&(data['number']==data['number'][p]))
        a,=other.tolist()
        chosen.add(a);paired.append([a,int(p)])
    take=np.int32(sorted(chosen))
    mapping=np.full(n,-1,'i');mapping[take]=np.arange(len(take))
    links=mapping[np.int32(paired).reshape(-1,2)]
    assert not np.any(links<0)
    return dict(x=down85(dict(pixels=data['pixels'][take])),y=tags[take],soft=prob[take],links=links,
          area=data['area'][take].astype('f'),gap=bad[take].astype('f'))
def chunk85(batches):
    start=0;alllinks=[]
    for d in batches:
        alllinks.append(d['links']+start);start+=len(d['x'])
    return {k:np.concatenate([d[k]for d in batches]) if k!='links'else np.concatenate(alllinks)for k in batches[0]}
def teacher85():
    init82();seed25(85007);e=load81(chosen47())
    json84(T/'design.json',dict(settings=SPEC,source=src('patch85','fit81','localize35'),parent=filehash(P/'v81/change/training.json'),latest=filehash(REG/'train.json')))
    tic=time.time();entries={};sums=Counter()
    for bank in ('new','previous'):
        def get(i):return (get83('train',i),answers82('train',i))if bank=='new'else(fetch39('train',i),answers39('train',i))
        n=len(choices39()['train'])
        with ThreadPoolExecutor(2)as pool:
            for begin in range(0,n,16):
                key=bank+'-%03d'%begin
                path=T/(key+'.npz')
                if not path.exists():
                    rows=[];pending=deque();ix=iter(range(begin,min(n,begin+16)))
                    def more():
                        j=next(ix,None)
                        if j is not None:pending.append((j,pool.submit(get,j)))
                    for _ in range(3):more()
                    while pending:
                        j,task=pending.popleft();more()
                        d,q=task.result()
                        rows.append(label85(d,q,e,j))
                    d=chunk85(rows);h=save82(path,d)
                else:h=filehash(path);d=load30(path,h)
                entries[key]=h
                counts=Counter([TYPES[j]for j in d['y']]);sums.update(counts)
                if begin%64==0:print('teacher',bank,begin,sum(sums.values()),sums['missing'],int(time.time()-tic),'s',flush=True)
    json84(T/'sealed.json',dict(plan=filehash(T/'design.json'),entries=entries,counts=dict(sums)))
    print('Teacher ready',dict(sums),flush=True)
if __name__=='__main__':teacher85()
