"""Transfer sparse component labels into RGB by calibrated z-buffer projection. Only students see the RGB."""
from surface24 import *
from camera10 import accepted
from time import perf_counter
from itertools import product
def rotation_score24(n,m,t):
    a,_,_=scan(n);b,_,_=scan(m)
    return np.median(cKDTree(b).query(a@np.float64(t['R'])+np.float64(t['t']))[0])
@lru_cache(8)
def paths24(n):
    if '_'not in n:return [(n,np.eye(3),np.zeros(3),1.)]
    out={}
    for q in accepted(role(n)):
        if q['goal']!=n:continue
        u=np.float64(q['R']);v=np.float64(q['t'])
        assert rotation_score24(q['start'],n,q)<1.
        for k,a,b,score in paths24(q['start']):
            now=(k,a@u,b@u+v,float(score*q['inlier']))
            if k not in out or now[-1]>out[k][-1]:out[k]=now
    return list(out.values())
def linked24(n,parts=None,sources=None):
    x,t,c=scan(n)
    if parts is None:parts=paths24(n)
    if sources is None:sources=base24
    assert parts
    if '_'not in n:
        q=sources(n)
        return NS(n=n,x=x,t=t,c=c,rows=[dict(r,origin=n,canonical=r['index'])for r in q.rows],
                  ids=q.ids,matched=[n])
    p=np.mean(x[t],axis=1)
    d=np.full(len(t),1.64);inst=np.zeros(len(t),'i')
    rows=[];verified=[]
    for sub,a,b,score in sorted(parts,key=lambda q:q[0]):
        r=sources(sub)
        assert role(sub)==role(n)
        pts=(r.g.x@a+b)[r.g.t].mean(1)
        if np.mean(cKDTree(p).query(pts)[0]<1.7)<.78:continue
        dist,ii=cKDTree(pts).query(p)
        keep=(dist<d)
        d[keep]=dist[keep]
        ids=r.ids[ii[keep]]
        inst[keep]=np.where(ids,ids+len(rows),0)
        offset=len(rows)
        verified.append(sub)
        rows.extend(dict(u,index=u['index']+offset,origin=sub,canonical=u['index'])for u in r.rows)
    assert inst.max()<255 and inst.max()<=len(rows)
    return NS(n=n,x=x,t=t,c=c,rows=rows,ids=inst,matched=verified)
def poses24(n,k):
    def a(typ):return np.loadtxt(io.BytesIO(existing(n,typ+'/'+k+'.txt')))
    e=a('pose');K=a('intrinsic')
    e[:3,3]*=1000
    assert np.isfinite(e).all()and np.isfinite(K).all()and np.max(abs(e[:3,:3].T@e[:3,:3]-np.eye(3)))<.001
    return e,K
def readpixel24(n,k):
    def grab(s,b):return cv2.imdecode(np.frombuffer(existing(n,s),'u1'),b|cv2.IMREAD_IGNORE_ORIENTATION)
    im=grab('image/'+k+'.jpg',cv2.IMREAD_COLOR)
    mask=grab('mask/'+k+'.png',cv2.IMREAD_GRAYSCALE)
    assert im.shape[:2]==(1440,1920)==mask.shape
    return im[:,:,::-1].copy(),(mask>0).astype('u1')
def projection24(g,e,K,width=768):
    ratio=width/1920
    xyz=(g.x-e[:3,3])@e[:3,:3]
    assert xyz[:,2].min()>0
    xy=xyz@K.T
    uv=(xy[:,:2]/xy[:,2:])*ratio
    depth=-xyz[:,2]
    ids=np.arange(1,len(g.t)+1)
    codes=np.column_stack((ids%256,(ids//256)%256,ids//65536)).astype('u1')
    assert len(ids)<500000 and width%4==0
    raw=worker23().render(width,uv[g.t],depth[g.t],codes,0)
    tags=raw[:width*3//4].astype('i')@np.int32([1,256,65536])
    assert tags.max()<=len(g.t)
    return tags-1
def frame24(g,k,width=768):
    e,K=poses24(g.n,k)
    mid=projection24(g,e,K,width)
    rgb,m=readpixel24(g.n,k)
    shape=(mid.shape[1],mid.shape[0])
    rgb=cv2.resize(rgb,shape,interpolation=cv2.INTER_AREA)
    outer=cv2.resize(m,shape,interpolation=cv2.INTER_NEAREST_EXACT)>0
    sam=mid>=0
    agree=(sam&outer).sum()/max(1,(sam|outer).sum())
    hit=np.where(sam&outer,g.ids[mid],0).astype('u1')
    return NS(im=rgb,full=outer,mesh=sam,mask=hit,agreement=agree,face=mid,e=e,K=K)
def board24(n,k=0,w=640):
    g=linked24(n);img=frame24(g,seq_stems(n)[k],w)
    ids=img.mask
    a=img.im[:,:,::-1].copy()
    a[~img.full]=231
    b=a.copy()
    rng=np.random.default_rng(705)
    lut=rng.uniform(64.,233.,(256,3))
    lut[0]=0.
    b[ids>0]=.60*lut[ids[ids>0]]+.4*b[ids>0]
    edge=cv2.dilate(ids,None)!=cv2.erode(ids,None)
    b[edge]=[5,19,20]
    b[img.mesh^img.full]=[60,30,235]
    for q in g.rows:
        if q['usable']!='geometry':continue
        y,x=np.nonzero(ids==q['index'])
        if len(y)<95:continue
        p=(int(x.mean())-7,int(y.mean())+5)
        for ink,t in [((250,250,250),3),((22,30,40),1)]:cv2.putText(b,str(q['index']),p,0,.4,ink,t,cv2.LINE_AA)
    x,y,s,h=cv2.boundingRect(np.uint8(img.full|img.mesh))
    return np.hstack([u[y:y+h,x:x+s]for u in [a,b]])
def test24():
    for split in ['train','dev']:
        summary=[]
        for n in groups(split):
            if not paths24(n):continue
            geo=linked24(n)
            if not geo.matched:continue
            views=[frame24(geo,k,512)for k in samples(seq_stems(n),3)]
            q=np.array([[v.agreement,float((v.mask>0).sum()/v.full.sum())]for v in views])
            summary.extend(q)
            print(n,len(geo.matched),len(geo.rows),q.mean(0).round(3),round(q[:,0].min(),3))
        print(split,len(summary),np.quantile(summary,[0,.1,.5,.9,1.],axis=0).round(4))
if __name__=='__main__':test24()
