"""Run the unchanged v33 global camera/appearance verifier on **all** slots.
Slot numbers are integer addresses. They are not appearance labels. Keep slot 256 distinct from the background.
"""
from expected38 import *
from forecast34 import channels34,digest34,predict34,branch34,load33,TAGS34,confidence34,torch
from maps33 import fields33,signals33,BASE33,edge28
from ribbon30 import reference30,projection30
from localize35 import basic35,nominate35,localize35
from crops35 import packcrop35,poolcrop35
from palette35 import colors35,mix35
from stable33 import deterministic33
from query37 import latest28
from pilot29 import seed25
GLOBAL38=dict(divide=254,fallback=255,engine='Same RGB and reference masks for every group. Compute contours with the original instance indices. Map 254 entries at a time, keep all other surfaces as foreground, discard their pooled outputs before restoring full IDs.')
def init38():
    deterministic33();initialize37()
def render38(g,r,t,f):
    if g.count<256:return fields33(g,r,t,f).astype('i2')
    sz=BASE33
    q=NS(side=sz,fx=float(f)*sz*.5,pp=np.float64([sz*.5]*2))
    draw=projection30(reference30(g),q,np.float64(r),np.float64(t))
    ids=draw.ids.copy()
    # Only the address channel is wider. The learned verifier still receives the same 8 image planes.
    draw.ids=np.minimum(ids,255)
    out=signals33(g,draw,r,t).astype('i2')
    out[:,:,7]=edge28(draw.norm,draw.mask,ids)*draw.mask
    out[:,:,8]=ids
    assert np.array_equal(out[:,:,8]>0,draw.mask)
    return out
def project38(g,q):
    n=len(q['rot'])
    assert q['rot'].shape==(n,3,3,3)
    out=np.empty((n,3,BASE33,BASE33,9),'i2')
    for j in range(n):
        for h in range(3):
            out[j,h]=render38(g,q['rot'][j,h],q['t'][j,h],q['focal'][j,h])
    return out
def windows38(fields,count):
    # On a large assembly the other groups are pooled into ID 255. Since all non-zero IDs give exactly
    # the same foreground encoding in derive33, their presence must remain unchanged.
    assert fields.ndim==5 and fields.shape[-1]==9
    ids=fields[...,8]
    assert 0<=ids.min()<=ids.max()<=count
    if count<=255:
        yield 0,255,fields.astype('u1')
        return
    for start in range(0,count,254):
        end=min(count,start+254)
        inside=(ids>start)&(ids<=end)
        view=fields.clip(0,255).astype('u1')
        view[...,8]=np.where(inside,ids-start,np.where(ids==0,0,255))
        assert np.array_equal(ids>0,view[...,8]>0)
        assert np.array_equal(ids[inside],view[...,8][inside].astype('i')+start)
        yield start,end,view
@torch.inference_mode()
def global38(g,images,q,model,head):
    # Deterministic address restoration in the original 3D index space for each input and each of its 3 cameras.
    fields=project38(g,q)
    out={};width=max(256,g.count+1)
    for a,b,packed in windows38(fields,g.count):
        parts=[]
        for i in range(0,len(images),8):
            parts.append(channels34(images[i:i+8],packed[i:i+8],'color',model,head))
        for k in parts[0]:
            values=np.concatenate([p[k]for p in parts])
            assert values.shape[-1]==256
            if k not in out:out[k]=np.zeros((*values.shape[:-1],width),dtype=values.dtype)
            out[k][...,a+1:b+1]=values[...,1:b-a+1]
            if a==0:out[k][...,0]=values[...,0]
    record=digest34(q,out)
    for name in TAGS34:
        scored=branch34(record,name)
        ids,x,y=(scored[v]for v in ('number','x','y'))
        seen=fields[np.arange(len(images))[:,None],0,y//2,x//2,8]
        assert ((ids==0)|(seen==ids)).all()and not (ids>g.count).any()
    return dict(**record,area=out['pixels'][:,0],obstruction=out['obstructed'][:,0],observed_risk=out['mean'][:,0],maximum=out['peak'][:,0],
            x=out['x'][:,0]*2+1,y=out['y'][:,0]*2+1)
def details38(g,images,fields,q):
    assert len(images)==len(fields)==len(q['rot'])
    rows=[]
    for i,rgb in enumerate(images):
        r,t,f=(q[k][i,0]for k in ('rot','t','focal'))
        rows.append(packcrop35(g,rgb,fields[i],r,t,f))
    return poolcrop35(rows)
@torch.inference_mode()
def direct38(model,back,colors,regions,width):
    aware=localize35(model,regions,back,True,width)
    neutral=localize35(model,regions,back,False,width)
    return dict(color=aware,neutral=neutral,neighbor=mix35(aware,neutral,colors))
def check38():
    init38()
    from reader37 import readsignals37
    z='control'
    target='robot-08'
    q=recovered38(z,target)
    ix=q.pop('indices')
    rgb=bank37(z)[ix];g=model37(target);obs=readsignals37(z)['combined'][ix]
    net,head=load33()
    x=global38(g,rgb,q,net,head)
    q['features']=project38(g,q).astype('u1')
    reference=predict34(g,rgb,q,'color',net,head)
    for k,v in x.items():assert np.array_equal(v,reference[k]),k
    print('unchanged small verifier confirmed',len(x),'outputs',flush=True)
    crop=details38(g,rgb,obs,q)
    print('manual candidates',len(rgb),len(crop['area']),flush=True)
def address38():
    init38()
    from sequence37 import camera32
    g=model37('helicopter-33')
    assert g.count==270 and len(g.rows)==g.count
    a=np.zeros((1,3,1,271,9),'i2');a[...,8]=np.arange(271)
    visited=[]
    for lo,hi,v in windows38(a,270):
        visited.extend((v[0,0,0,lo+1:hi+1,8].astype('i')+lo).tolist())
    assert visited==list(range(1,271))
    seen=set()
    for j in range(10):
        r,t,f=camera32(g,np.random.default_rng(38019+j),'angled')
        u=render38(g,r,t,f)
        for a,b,p in windows38(u[None,None],270):
            indices=p[0,0,:,:,8].astype('i')
            w=(indices>0)&(indices<255)
            seen.update((indices[w]+a).tolist())
            assert np.array_equal((indices+a)[w],u[:,:,8][w])
    assert any(k>255 for k in seen)
    print('all 270 addresses reversible. Projected slots above 255',sorted(i for i in seen if i>255),flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='wide':address38()
        elif key=='parity':check38()
        else:raise ValueError('unknown check')
