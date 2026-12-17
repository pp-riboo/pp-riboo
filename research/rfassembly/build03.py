"""Matched RGB and per-brick masks from StableText2Brick + LDraw, single-photo pseudo silhouettes."""
from sources02 import P,json
from pathlib import Path
import sys,re,hashlib
import numpy as np, cv2
from functools import lru_cache
from collections import Counter
import generate as g
sys.path.insert(0,str(P.parents[3]/'tools'))
from omr_import import Importer
S=384
SOURCE=P
P=P/'corrected'
P.mkdir(exist_ok=True)
D=P/'data'
C=np.float32([[180,30,22],[26,40,49],[240,242,230],[51,85,160],[235,160,20],[30,119,62],[144,146,150]])
files={(1,1):3005,(1,2):3004,(1,4):3010,(1,6):3009,(1,8):3008,(2,2):3003,(2,4):3001,(2,6):2456}
@lru_cache(None)
def geometry(d):
    path=P/(str(d)+'.ldr')
    if not path.exists():path.write_text(f'1 4 0 0 0 1 0 0 0 1 0 0 0 1 {d}.dat\n')
    p=Importer(path,SOURCE/'lib').convert(str(d))['parts'][0]
    return np.array(p['vertices'],np.float32).reshape(-1,3),np.array(p['triangles'],np.int32).reshape(-1,3)[::2].copy()
def collect():
    seen=set();pools={'train':[],'dev':[],'test':[]}
    for f in sorted(SOURCE.glob('structures*.json')):
        for rec in g.read(f):
            if rec['obj'] in seen:continue
            seen.add(rec['obj'])
            cells=set();bricks=[];ok=True
            for line in rec['shape'].strip().splitlines():
                a,b,x,y,z=map(int,re.findall(r'-?\d+',line))
                grid={(x+i,y+j,z) for i in range(a) for j in range(b)}
                if grid&cells:ok=False;break
                cells|=grid;bricks.append([a,b,x,y,z])
            if not ok or len(bricks)<10:continue
            split={'04379243':'test','04256520':'dev'}.get(rec['category'],'train')
            pools[split].append(dict(cat=rec['category'],bricks=bricks,hash=hashlib.sha256(rec['shape'].encode()).hexdigest()))
    return pools
pools=collect()
base_meshes=g.meshes
@lru_cache(4)
def meshes(key):
    if not key.startswith("shape_"):return base_meshes(key)
    _,split,index,n,mono,seed=key.split('_')
    row=pools[split][int(index)];rng=np.random.default_rng(int(seed))
    parts=[];color=C[rng.integers(len(C))]
    for i,(a,b,x,y,z) in enumerate(row['bricks'][:int(n)],1):
        design=files[tuple(sorted((a,b)))]
        v,t=geometry(design)
        if a<b:v=v[:,[2,1,0]]
        assert np.allclose(np.ptp(v,axis=0)[[0,2]],np.array([a,b])*.008,atol=1e-6)
        center=np.float32([(x+a*.5)*.008,z*.0096,(y+b*.5)*.008])
        if not int(mono) and rng.random()<.72:color=C[rng.integers(len(C))]
        parts.append((i,str(i),str(design)+'.dat',v+center,t,color))
    v=np.concatenate([p[3] for p in parts])
    return parts,(v.max(0)+v.min(0))/2,np.linalg.norm(np.ptp(v,axis=0)),row['hash']
g.meshes=meshes
def scene(key,view,rng):
    buf,pal=g.raster(key,view); ids=buf[:,:,0].copy()
    im=g.paint(buf,pal,rng,'fixed')
    seam=(cv2.erode(ids,np.ones((3,3),np.uint8))!=ids)&(ids!=0)
    im[seam]=(im[seam]*rng.uniform(.67,.95)).astype('uint8')
    return im,ids
def real_parts():
    bank=[]
    for f in sorted((SOURCE/'real').glob('*.png')):
        im=cv2.imread(str(f))[:,:,::-1].copy()
        h,w=im.shape[:2]
        if max(w,h)>350:continue
        bg=np.concatenate([im[:3].reshape(-1,3),im[-3:].reshape(-1,3),im[:,:3].reshape(-1,3),im[:,-3:].reshape(-1,3)])
        dist=np.linalg.norm(im.astype(float)-np.median(bg,axis=0),axis=2)
        mask=cv2.morphologyEx((dist>48).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        blobs=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        if not blobs:continue
        blob=max(blobs,key=cv2.contourArea)
        x,y,b,c=cv2.boundingRect(blob)
        mask[:]=0;cv2.drawContours(mask,[blob],-1,1,-1)
        if not .22<mask.mean()<.8 or mask.sum()/(b*c)<.48 or max(mask[0].mean(),mask[-1].mean(),mask[:,0].mean(),mask[:,-1].mean())>.25:continue
        bank.append((f.stem,im[y:y+c,x:x+b],mask[y:y+c,x:x+b]))
    return bank
def composite(bank,rng):
    bg=rng.integers(55,240,3).astype('float32')
    img=cv2.resize(rng.normal(0,13,(6,6,3)).astype('float32'),(S,S))+bg
    ids=np.zeros((S,S),np.uint8);sources=[]
    m=int(rng.choice([3,4,5,6,7,8]))
    scale=S//m
    for i,p in enumerate(rng.choice(m*m,int(m*m*rng.uniform(.48,.97)),replace=False),1):
        name,rgb,mask=bank[int(rng.integers(len(bank)))]
        if rng.random()<.5:rgb=rgb[:,::-1];mask=mask[:,::-1]
        w0,h0=rgb.shape[:2][::-1];factor=scale*rng.uniform(.48,1.25)/max(w0,h0)
        w,h=int(w0*factor),int(h0*factor)
        x=int(np.clip(scale*(p%m+rng.uniform(.28,.72))-w/2,0,S-w))
        y=int(np.clip(scale*(p//m+rng.uniform(.28,.72))-h/2,0,S-h))
        cut=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)>0
        img[y:y+h,x:x+w][cut]=cv2.resize(rgb,(w,h))[cut]
        ids[y:y+h,x:x+w][cut]=i;sources.append(name)
    out=cv2.GaussianBlur(img,(3,3),rng.uniform(.36,.89))+rng.normal(0,2.4,img.shape)
    return np.clip(out,0,255).astype('uint8'),ids,sources

def build(split):
    dest=D/split;dest.mkdir(parents=True,exist_ok=True)
    assert not (dest/'index.json').exists()
    rng=np.random.default_rng({'train':8023,'dev':9927,'test':51076}[split])
    rows=[]
    def emit(rgb,ids,**extra):
        assert np.bincount(ids.ravel())[1:].max()>=64
        name=f'{len(rows):04}'
        assert cv2.imwrite(str(dest/(name+'.jpg')),rgb[:,:,::-1])
        assert cv2.imwrite(str(dest/(name+'.png')),ids)
        rows.append(dict(name=name,**extra))
    n={'train':400,'dev':40,'test':80}[split]
    for i in range(n):
        k=i%len(pools[split])
        mono=int(i%3!=1)
        key=f"shape_{split}_{k}_{rng.integers(12,49)}_{mono}_{i+218}"
        view=[rng.uniform(-180,180),rng.uniform(10,65),rng.uniform(.53,1.14),bool(i%2),rng.uniform(-20,20)]
        im,ids=scene(key,view,rng)
        emit(im,ids,kind='geometry',key=key,view=view,mono=mono,source=pools[split][k]['hash'])
        if i%100==0:print(split,i,flush=True)
    if split=='train':
        bank=real_parts();print("real foregrounds",len(bank),flush=True)
        for i in range(288):
            rgb,ids,sources=composite(bank,rng)
            emit(rgb,ids,kind='pseudo',photos=sources)
        for i in rng.choice(768,176,replace=False):
            old=g.D/'train'/f'{i+1:04}'
            emit(cv2.imread(str(old)+'.jpg')[:,:,::-1],cv2.imread(str(old)+'.png',0),kind='replay',source=int(i+1))
    g.save(dest/'index.json',rows)
    print(split,len(rows),flush=True)
if __name__=="__main__":
    print({s:len(p) for s,p in pools.items()},flush=True)
    for s in ('dev','train'):
        if not (D/s/'index.json').exists():build(s)
