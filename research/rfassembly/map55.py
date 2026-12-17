"""A manual location projected into a photograph is a reference only.
No click, answer mask, part id, or known camera pose is used to register the model.
"""
from types import SimpleNamespace as NS
import numpy as np
from ribbon30 import reference30,projection30
from surface38 import confidence34
from verify38 import COMPARE38

def expected55(g,pose,index=0,rank=0):
    r,t,f=(pose[k][index,rank] for k in ('rot','t','focal'))
    lens=NS(side=384,fx=float(f)*192.,pp=np.float64([192.,192.]))
    p=projection30(reference30(g),lens,np.float64(r),np.float64(t))
    assert p.ids.shape==(384,384) and p.ids.min()>=0 and p.ids.max()<=g.count
    return p.ids.astype('uint16')

def supported55(pose):
    return confidence34(pose)>=COMPARE38['minimum_pose']

def reference55(g,pose,index,meta):
    """Return a compact run-length representation of the *guide*, not any camera pixels."""
    allowed=bool(supported55(pose)[index])
    result=dict(automatic=False,source='expected_geometry',stage=g.name,available=allowed)
    if not allowed:
        return result
    u,v=meta['offset']
    w,h=meta['dimensions']
    ids=expected55(g,pose,index)[v:v+h,u:u+w].copy()
    slots=[r['uid'] if r['source']=='ldraw' else None for r in g.rows]
    assert len(slots)==g.count and ids.shape==(h,w)
    ids[np.isin(ids,[i+1 for i,k in enumerate(slots) if k is None])]=0
    # Suppress tiny projected handles consistently with the stage checker.
    ids[np.bincount(ids.ravel())[ids]<COMPARE38['min_area']]=0
    a=ids.ravel()
    boundaries=np.r_[0,np.flatnonzero(a[1:]!=a[:-1])+1,len(a)]
    start=boundaries[:-1]
    run=np.column_stack((start,np.diff(boundaries),a[start]))
    run=run[run[:,2]>0]
    if not len(run):
        return dict(result,available=False)
    return dict(result,width=w,height=h,slots=slots,runs=run.tolist())

def decode55(reference):
    if not reference['available']:
        return None
    w,h=reference['width'],reference['height']
    ids=np.zeros(w*h,'uint16')
    previous=0
    for start,size,code in reference['runs']:
        assert size>0 and previous<=start<start+size<=w*h
        assert 1<=code<=len(reference['slots']) and reference['slots'][code-1] is not None
        ids[start:start+size]=code
        previous=start+size
    return ids.reshape(h,w)
