"""Raw-pixel detail sampling with the original letterbox transform. No stored photo features."""
from lab81 import *
from query37 import model37,see37,initialize37
from surface38 import confidence34,colors35,direct38
from expected38 import fit38
from verify38 import guard38
from crops35 import packcrop35,cropgrid35,bilinear35,poolcrop35
from inspect47 import chosen47
from grade38 import MATCH38
from observe28 import canvas28
from metric39 import forward39
from vision81 import update,OUT as RF81
import torch
def zoom(row,raw,meta):
    if not len(row['box']):return row
    uv=cropgrid35(row['box'])
    coords=(uv-np.float32(meta['offset']))/np.float32(meta['scale'])
    patch=bilinear35(raw,coords)
    # Use native pixels on small details. Avoid aliasing when sampling very wide pieces.
    w=np.clip((132.-row['box'][:,2])/72.,0.,1.)[:,None,None,None]
    out=dict(row,pixels=row['pixels'].copy())
    x=out['pixels'][...,:3]
    x[:]=np.rint(x*(1-w)+patch*w).clip(0,255).astype('u1')
    return out
def capture(g,s,fields,cam):
    q=packcrop35(g,s.x,fields,*(cam[k][0,0]for k in ('rot','t','focal')))
    lo=poolcrop35([q]);hi=zoom(lo,s.hi,s.meta)
    return NS(lo=lo,hi=hi,context=colors35(hi,max(256,g.count+1)),pose=cam,stage=g.name,
              added=g.added,meta=s.meta,truth=s.truth)
def dataset(z,vision,repose=False):
    items=list(fetch(z))
    obs=see37(np.stack([a.x for a in items]),vision)
    for i,s in enumerate(items):
        g=model37(s.stage)
        cam=fit38(g,s.x[None],{k:a[i:i+1]for k,a in obs.items()})if repose else s.pose
        yield capture(g,s,obs['combined'][i],cam)
def single(s,net,detail=True):
    g=model37(s.stage);width=max(256,g.count+1)
    row=s.hi if detail else s.lo
    ctx=s.context if detail else colors35(row,width)
    out=direct38(net,True,ctx,row,width)['neighbor']
    return out,ctx
def fuse(o,a,weight):
    # Preserve a single projected pixel from the stronger contribution to the decision.
    assert np.array_equal(o['area'],a['area'])
    return {k:np.where(a['confidence']*weight>o['confidence']*(1.-weight),a[k],x)if k in ['x','y','area']else
        x*(1.-weight)+weight*a[k]for k,x in o.items()}
def verdict(s,out,ctx,gate,last=True):
    g=model37(s.stage)
    risk={k:out[k]for k in ['area','wrong','obstruction']}
    risk['agreement']=ctx['agreement']
    checks=guard38(g,'81',out['confidence'],risk,confidence34(s.pose),out['x'],out['y'],gate,last)
    return dict(all=checks,instances=dict(**risk,score=out['confidence'],x=out['x'],y=out['y']))
def assigned(s):
    if s.truth.kind=='normal':return []
    return MATCH38[s.truth.step,s.truth.case]
def measure(s,result):
    q=result['all'];t=s.truth;good=t.kind=='normal'
    slot=int(q['number'][0,0]);x,y=[int(q[k][0,0])for k in ('x','y')]
    near=False
    if not good:
        a,b,c,d=t.box;near=bool(a<=x<c and b<=y<d)
    related=slot in assigned(s)
    mark=bool(q['marked'][0]);alarm=bool(q['alert'][0])
    strength=float(q['confidence'][0,0])
    return dict(normal=good,change=t.kind,step=t.step,proposed=slot,score=round(strength,5),
           alarm=alarm,mark=mark,group=related,box=near,good=int(related and near and mark),
           margin=round(strength-float(q['confidence'][0,1]),5),
           supported=int(q['supported'][0]),visible=int(q['visible'][0]),total=int(q['expected'][0]),
           unsure=bool(not mark and (alarm or q['pose'][0]<.70 or q['supported'][0]<q['expected'][0])))
def summarize(rows):
    c=[r for r in rows if r['normal']];d=[r for r in rows if not r['normal']]
    pos=np.float32([r['score']for r in d])
    neg=np.float32([r['score']for r in c])
    z=pos[:,None]-neg[None]
    return dict(normal=len(c),errors=len(d),false_alarm=sum(t['alarm']for t in c),false_mark=sum(t['mark']for t in c),
            raw=sum(t['alarm']for t in d),raw_group=sum(t['alarm']and t['group']for t in d),rank=sum(t['group']for t in d),
            marked=sum(t['mark']for t in d),marked_group=sum(t['mark']and t['group']for t in d),
            marked_roi=sum(t['good']for t in d),wrong_mark=sum(t['mark']and not t['group']for t in d),
            low_support=sum(t['unsure']for t in d),auc=round(float(((z>0)+.5*(z==0)).mean()),5)if z.size else None)
def trial():
    e=chosen47()
    for z in ('train','dev'):
        a=list(dataset(z,e.vision))
        for detail in (False,True):
            rows=[]
            for s in a:
                out,context=single(s,e.model,detail)
                r=measure(s,verdict(s,out,context,e.gate))
                rows.append(r)
                if detail and not r['normal']:
                    print(z,r['step'],r['change'],[(k,int(out['area'][0,k]),round(float(out['confidence'][0,k]),2))for k in assigned(s)],'mark',r['mark'],flush=True)
            print(z,detail,summarize(rows),flush=True)
if __name__=='__main__':trial()
