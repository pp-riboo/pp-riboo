"""Scan a complete manual sequence rather than picking between two pre-labelled steps."""
from local36 import rough36,local36,SEARCH36,FINDER36,preferred36,save30,load30,seed25,many28,latest28,canvas28,SEED29,torch
from sequence37 import *
from pose32 import CAM32
from collections import Counter
BROAD37=S37/'coarse'
RANK37=S37/'candidates'
BASIS37=BROAD37/'algorithm.json'
PRE37=dict(SEARCH36,focus=CAM32['base'])
SHORT37=dict(FINDER36,radius=9,initial=5,iterations=9)
def acquisition37():
    assert read09(SIMDEF37)==generator37()
    return dict(rough=PRE37,detail=SHORT37,manual=sha09(INDEX37),images=sha09(SIMDEF37),source=codes24('reader37 gallery36 search36 books37 local36 optimize29 observe28'),
        logic='All manual states are compared to RGB by geometry and material. At most nine recognized stages go to the next round. Include only predicted views and the public inventory. Never look at the target or missing part to refine stage candidates.')
def pad37(x):
    return np.stack([canvas28(im)[0]for im in x])
def see37(images,model=None):
    if model is None:model=latest28()
    assert images.shape[1:]==(384,384,3)
    return many28(model,images)
def expand37(q):
    return {key:np.stack([record[key]for record in q],axis=1)for key in q[0]}
def rank37(base):
    rank=base['score'][:,:,0]
    return preferred36(rank,min(rank.shape[1],SHORT37['radius']))
def solve_entry37(stage,prepared,observations,base,j,idx):
    g=model37(stage)
    p=local36(g,prepared,observations,base,j,idx,PRE37['focus'],SHORT37)
    return dict(**p,index=idx)
def stack37(choice,items):
    result={}
    for j,entry in items:
        ix=entry['index']
        q=(choice[ix]==j).argmax(1)
        assert np.all(choice[ix,q]==j)
        for k,v in entry.items():
            if k=='index':continue
            a=result.setdefault(k,np.zeros((*choice.shape,*v.shape[1:]),v.dtype))
            a[ix,q]=v
    assert np.allclose(np.linalg.det(result['rot']),1.,atol=.0001)
    return dict(**result,choice=choice)
def quick37(z):
    if z=='build':assert LOCK37.exists()
    seed25(SEED29);cv2.setNumThreads(1);torch.set_num_threads(2)
    frozen_file(BASIS37,acquisition37())
    tick=perf_counter()
    root=BROAD37/z;images=bank37(z)
    field=root/'fields.npz';data=field.with_suffix('.json')
    source=sha09(SIM37/(z+'.json'))
    if not data.exists():
        signals=see37(images)
        signature=save30(field,signals,S37)
        frozen_file(data,dict(method=sha09(BASIS37),hash=signature,source=source))
    else:signals=readsignals37(z)
    registry={}
    print(z,len(images),'observations',int(perf_counter()-tick),'s',flush=True)
    for i,key in enumerate(book37(z)):
        dest=root/(key+'.npz');stamp=dest.with_suffix('.json')
        if not stamp.exists():
            q=rough36(model37(key),images,signals,PRE37)
            sig=save30(dest,q,S37)
            frozen_file(stamp,dict(input=sha09(data),hash=sig))
        v=read09(stamp)
        assert v['input']==sha09(data)and v['hash']==sha09(dest)
        registry[key]=sha09(stamp)
        if i==0 or (i+1)%8==0:print('manual',z,i+1,len(book37(z)),int(perf_counter()-tick),'seconds',flush=True)
    frozen_file(BROAD37/(z+'.json'),dict(input=sha09(data),records=registry))
def readsignals37(z):
    f=BROAD37/z/'fields.npz';d=read09(f.with_suffix('.json'))
    assert d['method']==sha09(BASIS37)and d['source']==sha09(SIM37/(z+'.json'))
    return load30(f,d['hash'])
def scanbook37(z):
    table=read09(BROAD37/(z+'.json'))
    assert table['input']==sha09(BROAD37/z/'fields.json')
    records=[]
    for stage in book37(z):
        f=BROAD37/z/(stage+'.npz');p=f.with_suffix('.json')
        assert table['records'][stage]==sha09(p)
        records.append(load30(f,read09(p)['hash']))
    return expand37(records)
def refine37(z):
    if z=='build':assert LOCK37.exists()
    seed25(SEED29);cv2.setNumThreads(1);torch.set_num_threads(2)
    assert read09(BASIS37)==acquisition37()
    tic=perf_counter();root=RANK37/z
    images=bank37(z);obs=readsignals37(z);base=scanbook37(z)
    accept=rank37(base);signature=sha09(BROAD37/(z+'.json'));data=[]
    for j,key in enumerate(book37(z)):
        use=np.where((accept==j).any(1))[0]
        if not len(use):continue
        f=root/(key+'.npz');p=f.with_suffix('.json')
        if not p.exists():
            row=solve_entry37(key,images,obs,base,j,use)
            h=save30(f,row,S37)
            frozen_file(p,dict(source=signature,hash=h))
        a=read09(p)
        assert a['source']==signature
        v=load30(f,a['hash']);assert np.array_equal(v['index'],use)
        data.append((j,v))
        if j==0 or(j+1)%6==0:print('checking',z,j+1,int(perf_counter()-tic),'s',flush=True)
    overview=stack37(accept,data)
    digest=save30(RANK37/(z+'.npz'),overview,S37)
    frozen_file(RANK37/(z+'.json'),dict(source=signature,hash=digest))
    print('manual candidates ready',z,len(images),flush=True)
def readrank37(z):
    p=RANK37/(z+'.npz');d=read09(p.with_suffix('.json'))
    assert d['source']==sha09(BROAD37/(z+'.json'))
    return load30(p,d['hash'])
def gallery_rank37(actual,seq,conditions):
    rows=[]
    for i,(meta,_)in enumerate(actual):
        if meta['changed']:continue
        j=seq.index(meta['stage'])
        wins={key:(int(np.flatnonzero(value[i]==j)[0])+1 if j in value[i]else 999)for key,value in conditions.items()}
        rows.append(wins)
    return {k:dict(n=len(rows),success=[sum(q[k]<=u for q in rows)for u in [1,2,3,5,9]])for k in conditions}
def ordering37(base,refined):
    x=np.argsort(-refined['rank'][:,:,0],axis=1,kind='stable')
    return dict(geometry=preferred36(base['score'][:,:,-1],9),color=preferred36(base['score'][:,:,0],9),
                refined=np.take_along_axis(refined['choice'],x,axis=1))
def trial37():
    ranks=ordering37(scanbook37('control'),readrank37('control'))
    results=gallery_rank37(bank37('control',True),book37('control'),ranks)
    print('manual development',results,flush=True)
if __name__=='__main__':
    for x in sys.argv[1:]:
        if x=='trial':trial37()
        else:quick37(x);refine37(x)
