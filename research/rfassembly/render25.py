"""Contextual CAD render data. Lighting and occlusions change the pixels, never the owner map of an exposed face."""
from reserve25 import *
from look23 import basis23,project23,shade23,layers23,frame23
from scatter21 import material21,COLOR21
import copy
CAD25=S25/'context'
GEN25=dict(train=8,dev=4,audit=6)
def image25(path,im):
    assert path.resolve()==path and path.is_relative_to(CAD25)and not path.is_symlink()
    ok,data=cv2.imencode('.png',im,[cv2.IMWRITE_PNG_COMPRESSION,1])
    assert ok
    path.parent.mkdir(exist_ok=True,parents=True)
    if not path.exists():
        with path.open('xb')as f:f.write(data.tobytes())
    h=hashlib.sha256(data.tobytes()).hexdigest()
    assert h==sha09(path)
    return h
def recipe25():
    return dict(generator=sha09(A/'render25.py'),poses=sha09(EXTRA25),code=codes24('look23 layout23 omrshape10 scatter21'),
                settings=GEN25,source='OMR stage geometry. Authored random light, camera, table texture, shadows and optional card. Fully generated scenes separate from mobile photographs. ID from LDraw design. Lighting and occlusion can only degrade observability.')
def cam25(mesh,rng,phase,size=576):
    a=rng.uniform(-180.,180.)
    e=rng.uniform(12.,68.)*(1 if phase%3 else -1.)
    angle=rng.uniform(-175.,175.) if phase%2==0 else rng.uniform(-36.,36.)
    frac=rng.uniform(.43,.68)if phase%4==0 else rng.uniform(.66,.94)
    d=np.linalg.norm(np.ptp(mesh.xyz,0))*rng.uniform(1.62,4.8)
    proj=project23(mesh,basis23(a,e,angle),size,frac,d)
    delta=np.float32(rng.uniform(-1.,1.,2)*size*.47*(1-frac))
    proj.p+=delta;proj.offset+=delta
    return proj,dict(angles=[float(q)for q in [a,e,angle]],fraction=float(frac),distance=float(d),shift=delta.tolist())
def palette25(m,rng,idx):
    palette=m.rgb.copy()
    if idx%4==1:
        l=rng.integers(0,len(COLOR21),len(palette));palette=COLOR21[l].copy()
    elif idx%4==2:
        num=rng.integers(1,4);subset=COLOR21[rng.integers(len(COLOR21),size=num)]
        palette=subset[rng.integers(num,size=len(palette))].copy()
    palette=np.clip((palette+5)*np.float32(rng.uniform(.93,1.07,(len(palette),1))),9.,248.)
    return palette
def sheet25(rng,s,fg):
    oc=np.zeros((s,s),'u1');color=rng.uniform(20.,220.,size=3)
    yy,xx=np.where(fg)
    if len(yy)<100:return oc,color
    for _ in range(15):
        oc.fill(0)
        x,y=rng.integers(len(yy)),rng.integers(len(yy))
        ctr=(float(xx[x]),float(yy[y]))
        w=s*rng.uniform(.12,.42);h=s*rng.uniform(.07,.24)
        ang=float(rng.uniform(0.,180.))
        cv2.fillConvexPoly(oc,np.int32(cv2.boxPoints((ctr,(w,h),ang))),1)
        ratio=oc[fg].mean()
        if .06<ratio<.36:return oc,color
    return oc*0,color
def compose25(m,seed,idx):
    rng=np.random.default_rng(seed)
    obj=copy.copy(m);obj.rgb=palette25(m,rng,idx)
    proj,meta=cam25(m,rng,idx)
    light=(float(rng.uniform(-.85,.85)),float(rng.uniform(-.95,.3)),float(rng.uniform(.44,1.1)))
    ink=shade23(obj,proj,light=light)
    view=frame23(m,proj,ink).astype('f')
    ids,depth=layers23(m,proj)
    fg=ids>0
    s=proj.size
    owners=ids.astype('f')
    edge=((owners!=cv2.erode(owners,None))|(owners!=cv2.dilate(owners,None))).astype('f')
    edge=cv2.GaussianBlur(edge,(3,3),.76)
    ao=np.zeros_like(edge)
    for diam in (5,17):
        back=cv2.dilate(depth,np.ones((diam,diam),'u1')).astype('f')
        ao+=cv2.GaussianBlur((back-depth>4+diam*.56).astype('f'),(diam,diam),diam/4.)*.5
    # Occlusion shading is an approximation. No depth or label channel goes into the detector.
    view*=np.float32(1-edge*rng.uniform(.10,.42)-ao*rng.uniform(.13,.32))[:,:,None]
    bg=material21(rng,s)
    yy,xx=np.ogrid[:s,:s]
    if rng.random()<.33:
        scale=rng.uniform(.17,.72)
        sheet=np.sin(xx*scale+np.cos(yy*.34))*(2+np.round(np.cos(yy*.32)))
        bg+=np.float32(sheet[:,:,None]*rng.uniform(2.,12.))
    sx,sy=np.int32(np.rint(np.array(light[:2])*(-rng.uniform(5,17))))
    shadow=cv2.warpAffine(fg.astype('f'),np.float32([[1,0,sx],[0,1,sy]]),(s,s))
    bg*=1.-rng.uniform(.15,.46)*cv2.GaussianBlur(shadow,(21,21),6.)[:,:,None]
    bg[fg]=view[fg]
    if idx%4==3:
        occ,shade=sheet25(rng,s,fg)
        bg[occ>0]=shade
    else:occ=np.zeros((s,s),'u1')
    allids=ids.astype('u1')
    marked=allids.copy();marked[occ>0]=0
    count=np.bincount(allids.ravel(),minlength=len(m.rgb));vis=np.bincount(marked.ravel(),minlength=len(m.rgb))
    assert (vis[1:]<=count[1:]).all()
    meta.update(extent=count[1:].tolist(),visible=vis[1:].tolist(),occluded=int((count[1:]-vis[1:]).sum()),same_palette=idx%4==2,seed=int(seed))
    bg=cv2.GaussianBlur(bg,(5,5),rng.uniform(.28,.95))
    bg*=np.float32(rng.uniform(.85,1.10,size=3)*rng.uniform(.83,1.08))
    bg+=rng.normal(0.,rng.uniform(.9,5.),(s,s,1)).astype('f')
    return np.clip(bg,0,255).astype('u1'),marked,meta
def key25(split,item):return CAD25/split/f'{item:04}'
def generate25(split):
    assert split in GEN25
    rows=reserve25()[split]
    entries=[];seen=set();allp=Counter();tick=perf_counter()
    plan=recipe25()
    for i,b in enumerate(rows):
        root=key25(split,i)
        path=root/'views.json'
        if not path.is_file():
            mesh=cook23(b['part'])
            views=[]
            for j in range(GEN25[split]):
                seed=int(hashlib.sha256((str(SEED25)+'|'+split+'|'+str(i)+'|'+str(j)).encode()).hexdigest()[:13],16)
                rgb,mask,meta=compose25(mesh,seed,j)
                assert mask.max()<=len(b['part'])and(mask>0).sum()>100
                meta['rgb']=image25(root/(str(j)+'-rgb.png'),rgb[:,:,::-1])
                meta['ids']=image25(root/(str(j)+'-id.png'),mask)
                meta['digest']=hashlib.sha256(rgb.tobytes()).hexdigest()
                views.append(meta)
            frozen_file(path,dict(split=split,i=i,config=plan,geometry=b['geometry'],frames=views))
        book=read09(path)
        assert book['config']==plan and book['geometry']==b['geometry']
        for j,m in enumerate(book['frames']):
            assert m['digest']not in seen
            seen.add(m['digest'])
            assert m['rgb']==sha09(root/(str(j)+'-rgb.png'))and m['ids']==sha09(root/(str(j)+'-id.png'))
            allp.update([q['design']for q,p in zip(b['part'],m['visible'],strict=True)if p>=64])
        entries.append(sha09(path))
        if (i+1)%32==0:print('CAD',split,i+1,len(seen),sum(allp.values()),int(perf_counter()-tick),'seconds',flush=True)
    frozen_file(CAD25/(split+'.json'),dict(plan=plan,files=entries,unique=len(seen),visible_over_64=sum(allp.values()),labels=dict(allp)))
    print(split,'OMR products',len(rows),'generated',len(seen),'visible parts over 64 px',sum(allp.values()),'distinct shapes',len(allp),flush=True)
@lru_cache(4)
def cad25(split):
    records=read09(CAD25/(split+'.json'))
    assert records['plan']==recipe25()
    source=reserve25()[split];out=[]
    for i,h in enumerate(records['files']):
        root=key25(split,i)
        assert sha09(root/'views.json')==h
        meta=read09(root/'views.json')
        for j,row in enumerate(meta['frames']):out.append((source[i],row,i,j))
    return out
def readcad25(split,row,i,j):
    root=key25(split,i)
    def grab(s,key):
        f=root/(str(j)+'-'+s+'.png')
        assert sha09(f)==row[key]
        a=cv2.imdecode(np.frombuffer(f.read_bytes(),'u1'),cv2.IMREAD_UNCHANGED)
        assert a.shape[:2]==(576,576)
        return a
    return grab('rgb','rgb')[:,:,::-1].copy(),grab('id','ids')
if __name__=='__main__':
    cv2.setNumThreads(1)
    for name in sys.argv[1:]:
        assert name in ('train','dev')
        generate25(name)
