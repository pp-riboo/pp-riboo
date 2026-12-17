"""Recover true parent of each installation, even across a separate sub-assembly or manual. Predict poses from RGB only."""
from source67 import *
from books37 import layout37,model37,book37
from reader37 import see37
from expected38 import fit38
from inspect47 import chosen47
from query37 import initialize37
from predecessor49 import lift49,transition49
from functools import lru_cache
U=P/'v71'
J=U/'alignment'
@lru_cache(1)
def parents():
    # Exact common-site rigid coordinates required; never map sequential numbers blindly.
    catalog={k:transition49(k)for k in book37('build')}
    joined={}
    for target,(current,inserted)in catalog.items():
        matches=[key for key,(base,_)in catalog.items() if set(base)==set(current)-inserted
                 and len(base)>0 and all(base[j]==current[j]for j in base)]
        if len(matches)==1:joined[target]=matches[0]
    return joined
def links71():
    return {k:v for k,v in parents().items() if len(layout37(k)['added'])>=3}
def policy():
    return dict(links=links71(),all=parents(),procedures=src('join71','predecessor49','expected38','reader37','books37'),source=filehash(S/'views/index.json'),
        design='From a target with 3+ additions select the rigid parent by matching the unchanged installed UIDs. For each request fit BOTH alternatives from RGB independently. Use no synthetic camera, file number, annotation, other view or identity label during pose estimation. Shuffle and save the order separately. Real photos reserved.',
        counts={'train':4,'dev':2},automatic=False)
def examples71(z,k):
    assert z in ('train','dev')
    cases=[]
    for label,key in enumerate([k,links71()[k]]):
        with np.load(S/'views'/z/(key+'.npz'))as d:
            for image in d['rgb'][:4 if z=='train'else 2]:
                cases.append((sha(image.tobytes()),label,image))
    cases.sort(key=lambda q:q[0])
    return np.stack([a[2]for a in cases]),np.int32([a[1]for a in cases])
def alignment(e,before,goal,ims):
    obs=see37(ims,e.vision)
    left=fit38(before,ims,obs);right=fit38(goal,ims,obs)
    return obs,left,right
def reg71(z):
    initialize37();save(J/'recipe.json',policy())
    jobs=links71();tic=time.perf_counter();engine=chosen47()
    rows={}
    for n,(after,pre) in enumerate(jobs.items()):
        path=J/z/(after+'.npz')
        if not path.exists():
            ims,_=examples71(z,after)
            obs,prior,current=alignment(engine,model37(pre),model37(after),ims)
            archive(path,obs=obs['combined'],**{'b_'+k:v for k,v in prior.items()},**{'g_'+k:v for k,v in current.items()})
        rows[after]=filehash(path)
        if n%5==0:print(z,n+1,'of',len(jobs),after,round(time.perf_counter()-tic),'s',flush=True)
    save(J/(z+'.json'),dict(files=rows,protocol=filehash(J/'recipe.json')))
if __name__=='__main__':
    for role in sys.argv[1:]:reg71(role)
