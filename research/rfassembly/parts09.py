"""Paired, geometry-controlled data from approved local meshes. No camera or part labels enter inference."""
from sources09 import *
import generate as gen
from functools import lru_cache
from build03 import meshes as from_source,pools
from hashlib import sha256
def split_allowed(split):
    if split=='test':assert (D9/'sealed.json').exists()
    assert split in ['train','dev','test']
def families(split):
    split_allowed(split)
    fixed=dict(train=[f'car-step-{i:02}' for i in range(2,22)],dev=[f'comet-step-{i:02}' for i in range(2,6)],
               test=['truck31146-step-02','truck31146-step-03','truck31146-repair-11','truck31146-repair-40'])
    clashed={r['hash'] for s in pools if s!=split for r in pools[s]}
    chosen=[];seen=set()
    for i,v in enumerate(pools[split]):
        if v['hash'] in seen or v['hash'] in clashed:continue
        k=len(chosen);n=min(len(v['bricks']),14+k%20)
        pattern=f'shape_{split}_{i}_{n}_{int(k%4==0)}_{63248+i}'
        sub=sha256(json.dumps(v['bricks'][:n]).encode()).hexdigest()
        if sub in seen:continue
        chosen.append(pattern);seen.update([v['hash'],sub])
        if len(chosen)==dict(train=28,dev=5,test=6)[split]:break
    return fixed[split]+chosen
@lru_cache(2)
def clouds(key):
    # One normalized orientation convention for Unity and LDraw sources. z up in the pose library.
    parts,mid,diag,source=from_source(key)
    vertices=[];tint=[];indices=[];names=[]
    for i,name,design,v,tri,color in parts:
        pos=(v-mid)[tri]/diag*.40
        pos=pos[:,:,[0,2,1]]*np.float32([1,-1,1])
        vertices.append(pos);indices.append(np.full(len(tri),i,dtype='int64'))
        tint.append(np.tile(np.float32(color)/255,(len(tri),1)));names.append(str(design))
    return np.concatenate(vertices),np.concatenate(tint),np.concatenate(indices),names,source
def mesh_pixels(key):
    parts,mid,diag,source=from_source(key)
    inds=[];vs=[];cs=[];ix=[];k=0
    for i,name,design,v,tri,color in parts:
        vs.append((v-mid)/diag);inds.append(tri+k);k+=len(v)
        cs.append(np.float32(color));ix.append(np.full(len(tri),i,dtype='uint8'))
    return np.concatenate(vs),np.concatenate(inds),np.vstack([[0,0,0],*cs]),np.concatenate(ix)
def surface(mesh,rng):
    v,tri,colors,ids=mesh
    yaw,elev,roll=rng.uniform(-179,179),rng.uniform(9,78),rng.uniform(-18,18)
    scale=rng.uniform(.54,.93)
    a,b,t=np.deg2rad([yaw,elev,roll])
    basis=np.float32([[np.cos(a),0,-np.sin(a)],[-np.sin(a)*np.sin(b),-np.cos(b),-np.cos(a)*np.sin(b)],[-np.sin(a)*np.cos(b),np.sin(b),-np.cos(a)*np.cos(b)]])
    basis[:2]=np.float32([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@basis[:2]
    v=v@basis.T;xyz=v[tri]
    ns=np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])
    ns/=np.maximum(np.linalg.norm(ns,axis=1,keepdims=True),1e-10)
    ns[ns[:,2]<0]*=-1
    light=np.float32([rng.uniform(-.75,.25),rng.uniform(-.68,-.3),.68])
    lum=ns@light
    tint=np.stack([ids,np.clip(155+lum*94,68,248),np.clip(225*np.maximum(lum,0)**16,0,240)],1).astype('uint8')
    depth=1/(2.5-v[:,2]);pos=v[:,:2]*2.5*depth[:,None]*scale
    loc=384*(pos+.5+rng.uniform(-.025,.025,2))
    points=loc[tri];z=depth[tri]
    intact=gen.depth.render(384,points,z,tint,0)
    counts=np.bincount(intact[:,:,0].ravel(),minlength=len(colors))
    eligible=np.flatnonzero(counts>=480);eligible=eligible[eligible>0]
    if len(eligible)==0:eligible=np.array([1+counts[1:].argmax()])
    target=int(rng.choice(eligible))
    good=ids!=target
    assert good.any()
    edited=gen.depth.render(384,points[good],z[good],tint[good],0)
    gt=intact[:,:,0]==target
    assert (edited[:,:,0]!=intact[:,:,0]).sum()==gt.sum() and gt.any() and not (edited[:,:,0]==target).any()
    return intact,edited,target,dict(view=[yaw,elev,roll,scale],px=int(gt.sum()))
def card(buf,col,noise,bg,shine):
    # The same camera, illumination, material and background within each comparison pair.
    ids=buf[:,:,0];m=(ids>0)
    cast=cv2.GaussianBlur(np.float32(m),(17,17),3)
    color=col[ids]*(buf[:,:,1,None].astype('f')/206)+buf[:,:,2,None]*.2
    rim=(cv2.erode(ids,np.ones((3,3),np.uint8))!=ids)&m
    color[rim]*=.85
    rgb=np.where(m[:,:,None],color,bg*(1-.23*np.roll(cast,(5,7),(0,1)))[:,:,None])
    return np.clip(cv2.GaussianBlur(np.float32(rgb*shine),(3,3),.7)+noise,0,255).astype('uint8')
def create(split):
    cv2.setNumThreads(1);keys=families(split)
    records=[]
    for k,key in enumerate(keys):
        file=D9/f'mesh-{split}-{k:02}.npz'
        if not file.exists():
            rng=np.random.default_rng(293800+1000*['train','dev','test'].index(split)+k)
            mesh=mesh_pixels(key);color=mesh[2]
            rgb=[];ids=[];ed=[];rows=[]
            for i in range(dict(train=10,dev=10,test=16)[split]):
                intact,edited,part,meta=surface(mesh,rng)
                bg=cv2.resize(rng.normal(0,10,(7,7,3)).astype('f'),(384,384))+rng.integers(58,226,3)
                if i%3==0:
                    for _ in range(14):
                        x,y=rng.integers(0,350,2)
                        bg[x:x+30,y:y+30]=20;bg[x+6:x+24,y+6:y+24]=206
                noise=rng.normal(0,2,(384,384,3)).astype('f')
                light=rng.uniform(.82,1.17,3).astype('f')
                a=card(intact,color,noise,bg,light);b=card(edited,color,noise,bg,light)
                rgb.append(a);ed.append(b);ids.append(intact[:,:,0])
                rows.append(dict(**meta,target=part,design=str(from_source(key)[0][part-1][2])))
            with file.open('xb') as f:np.savez(f,normal=rgb,removed=ed,ids=ids,meta=json.dumps(rows))
        with np.load(file) as pack:rows=json.loads(str(pack['meta']))
        records.append(dict(index=k,key=key,source=from_source(key)[3],rows=rows,sha=sha09(file)))
        if k%10==0:print(split,k+1,len(keys),flush=True)
    path=D9/f'mesh-{split}.json'
    if not path.exists():save09(path,records)
    else:assert read09(path)==records
def load_group(split,index):
    split_allowed(split)
    item=read09(D9/f'mesh-{split}.json')[index]
    path=D9/f'mesh-{split}-{index:02}.npz'
    assert sha09(path)==item['sha']
    with np.load(path,allow_pickle=False) as a:
        return a['normal'],a['removed'],a['ids'],item
if __name__=='__main__':
    create('train');create('dev')
