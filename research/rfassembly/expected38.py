"""A separately supplied target from the manual. Infer focal length and cameras; do not use the camera labels.
Only phase steps, not suspected errors, ordering or class flags may enter local inspection.
"""
from query37 import initialize37,book37,model37,readchoice37,predictions37
from reader37 import bank37,SIM37,readsignals37,SEED37,SEED29,P,A,NS,sha09,read09,frozen_file,save30,load30,codes24
from refocus35 import solve35,break35,RECIPE35,camera_keys34
from pose32 import multilens32,CAM32
from pilot29 import guess29
from time import perf_counter
import numpy as np,sys
S38=P/'v38'
CAMERAS38=S38/'cameras'
PROTO38=CAMERAS38/'policy.json'
FOCUS38=dict(style='color',cameras=3,query='Supply a single intended reference to the detector, independently of any visible-step recommendation. No desired changes, case labels, part IDs, pairings or image sequence positions. Predict 12 cameras from RGB, then refine the top camera with seven continuous parameters. Same settings for manual 10696 and the 31146 vehicle with helicopter.')
def cameradesign38():
    return dict(form=FOCUS38,program=codes24('expected38 books37 geometry29 pilot29 pose32 refocus35 optimize29'),basis=sha09(RECIPE35),config=CAM32)
def fit38(g,rgb,obs):
    initial=guess29(g,obs,CAM32['base'])
    q=multilens32(g,rgb,obs,initial)
    narrow=break35(solve35(g,rgb,obs,q,['color']),'color')
    reduced=camera_keys34(q,3,True)
    assert np.array_equal(reduced['original'][:,0],narrow['primary'])
    for k in ['t','rot','focal']:
        reduced['first_'+k]=reduced[k][:,0].copy()
        reduced[k][:,0]=narrow[k]
    reduced['tuned_quality']=narrow['signals']
    reduced['tuned_gain']=narrow['gain']
    assert np.isfinite(reduced['t']).all()and np.allclose(np.linalg.det(reduced['rot']),1.,atol=.0001)
    return reduced
def subset38(d,index):return {k:v[index]for k,v in d.items()}
def offered38(z):
    # The manifest records only the number of images made for each intended stage.
    # No labels, exact camera, per-case file, or pair order are read.
    if z in ['control','build']:
        data=read09(SIM37/(z+'.json'))
        pool=[]
        for key,h in data['rows'].items():
            f=SIM37/z/key/'manifest.json'
            assert sha09(f)==h
            pool.extend([key]*read09(f)['shots'])
        assert len(pool)==data['images']
        order=np.random.default_rng(SEED37+391).permutation(len(pool))
        keys=[pool[i]for i in order]
        return NS(book=z,ids=np.arange(len(pool)),target=keys,signature=sha09(SIM37/(z+'.json')))
    if z=='past':
        from prelabels38 import ready38
        return ready38()
    raise ValueError('unregistered source')
def inputs38(z,with_obs=True):
    entry=offered38(z)
    if z in ['control','build']:
        pics=bank37(z);obs=readsignals37(z)if with_obs else None
    else:
        from query37 import earlier37,see37
        pics=earlier37()[entry.ids];obs=see37(pics)if with_obs else None
    assert len(pics)==len(entry.target)
    return entry,pics,obs
def prepare38(z,partial=None):
    initialize37()
    if z=='build':readchoice37()
    frozen_file(PROTO38,cameradesign38())
    tic=perf_counter();src,rgb,obs=inputs38(z)
    registry={};count=0
    for j,stage in enumerate(book37(src.book)):
        ids=np.flatnonzero(np.asarray(src.target)==stage)
        if not len(ids)or (partial is not None and (j<partial[0]or j>=partial[1])):continue
        dest=CAMERAS38/z/(stage+'.npz')
        stamp=dest.with_suffix('.json')
        if not stamp.exists():
            parts=[]
            for a in range(0,len(ids),12):
                ix=ids[a:a+12]
                q=fit38(model37(stage),rgb[ix],subset38(obs,ix))
                parts.append(q)
            payload={k:np.concatenate([p[k]for p in parts])for k in parts[0]}
            digest=save30(dest,dict(**payload,indices=ids),S38)
            frozen_file(stamp,dict(hash=digest,source=src.signature,method=sha09(PROTO38)))
        note=read09(stamp)
        assert note['hash']==sha09(dest)and note['source']==src.signature and note['method']==sha09(PROTO38)
        registry[stage]=sha09(stamp);count+=len(ids)
        if len(registry)==1 or len(registry)%6==0:
            print('intended camera',z,len(registry),'targets',count,'images',round(perf_counter()-tic,1),'s',flush=True)
    if partial is None:
        assert count==len(rgb)
        frozen_file(CAMERAS38/(z+'.json'),dict(policy=sha09(PROTO38),source=src.signature,n=count,records=registry))
    print('fitted',z,len(registry),'targets',count,'frames',round(perf_counter()-tic,1),'s',flush=True)
def recovered38(z,key):
    data=read09(CAMERAS38/(z+'.json'))
    path=CAMERAS38/z/(key+'.npz')
    stamp=path.with_suffix('.json')
    assert data['policy']==sha09(PROTO38)and sha09(stamp)==data['records'][key]
    record=read09(stamp)
    assert record['source']==data['source']and record['method']==data['policy']
    return load30(path,record['hash'])
if __name__=='__main__':
    for arg in sys.argv[1:]:
        p=arg.split(':')
        assert len(p)in [1,3]
        prepare38(p[0],None if len(p)==1 else list(map(int,p[1:])))
