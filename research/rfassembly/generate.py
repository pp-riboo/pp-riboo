"""Rebuild project scenes with visible instance IDs and RGB in the same depth pass."""
from pathlib import Path
from functools import lru_cache
from collections import Counter
import sys, hashlib, json, os, subprocess
import numpy as np
import cv2
from pycocotools import mask as coco
A=Path(__file__).resolve().parent
R=A.parent
P=A/"private"
D=P/"dataset"
ASSETS=R.parents[1]/"riboo-release31146/unity/Assets/Yaneodo/Resources/Lego"
sys.path.insert(0,str(R/"body31146"))
import depth
depth.WORKER=P/"Raster.exe"
def read(p): return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    with p.open("x",encoding="utf8") as f: json.dump(d,f,ensure_ascii=True,allow_nan=False)
plan=read(A/"plan.json")
SIZE=plan["input"]
cv2.setNumThreads(1)

@lru_cache(maxsize=32)
def meshes(key):
    src=ASSETS/(key+".json")
    m=read(src)
    assert m["instruction_mapping_reviewed"] and m["model_key"]==key
    parts=[]
    for i,p in enumerate(m["parts"],1):
        v=np.array(p["vertices"],np.float32).reshape(-1,3)
        indices=np.array(p["triangles"],np.int32).reshape(-1,3)
        assert 0<=indices.min() and indices.max()<len(v)
        parts.append((i,p["id"],p["part_file"],v,indices,np.array(p["base_color"][:3])*255))
    assert len(parts)<255 and len(set(x[1] for x in parts))==len(parts)
    v=np.concatenate([p[3] for p in parts])
    return parts,(v.max(0)+v.min(0))/2,np.linalg.norm(np.ptp(v,axis=0)),sha(src)

def raster(key,view,change="",target=""):
    parts,center,diag,source=meshes(key)
    if change and change!="normal": assert target in {p[1] for p in parts}
    yaw,pitch,scale,persp,roll=view
    a,b,t=np.deg2rad([yaw,pitch,roll])
    sa,ca,sb,cb=np.sin(a),np.cos(a),np.sin(b),np.cos(b)
    basis=np.array([[ca,0,-sa],[-sa*sb,-cb,-ca*sb],[-sa*cb,sb,-ca*cb]],np.float32)
    basis[:2]=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])@basis[:2]
    pts=[];inks=[];palette=np.zeros((256,3),np.float32)
    for i,name,design,v,tri,color in parts:
        palette[i]=color
        if name==target:
            if change=="missing": continue
            if change=="wrong_position": v=v+np.array([.008,.006,0],np.float32)
            if change=="wrong_orientation":
                c=(v.max(0)+v.min(0))/2
                v=(v-c)[:,[2,1,0]]*[1.,1.,-1.]+c
        xyz=((v-center)@basis.T/diag).astype(np.float32)
        f=xyz[tri]
        normal=np.cross(f[:,1]-f[:,0],f[:,2]-f[:,0])
        normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
        # Both windings occur in LDraw. Orient normals towards the camera.
        normal[normal[:,2]<0]*=-1
        lit=normal@np.array([-.43,-.65,.62],np.float32)
        colors=np.empty((len(f),3),np.uint8)
        colors[:,0]=i
        colors[:,1]=np.clip(159+lit*92,58,255).astype(np.uint8)
        colors[:,2]=np.clip(255*np.maximum(lit,0)**15,0,255).astype(np.uint8)
        if persp:
            inv=1/(2.5-xyz[:,2:3])
            xyz[:,:2]*=inv*2.5
            xyz[:,2]=inv[:,0]
        xyz[:,:2]=SIZE*(.5+xyz[:,:2]*scale)
        pts.append(xyz[tri]);inks.append(colors)
    v=np.concatenate(pts)
    out=depth.render(SIZE,v[:,:,:2],v[:,:,2],np.concatenate(inks),0)
    return out,palette

def paint(buf,palette,rng,code,original=None):
    ids=buf[:,:,0]
    bg=rng.integers(35,238,3)
    # Low-frequency colour and lighting variation. Never expose the ID pass to training.
    wall=cv2.resize(rng.normal(0,12,(6,6,3)).astype("float32"),(SIZE,SIZE),interpolation=cv2.INTER_CUBIC)
    wall+=bg
    cv2.ellipse(wall,(int(rng.integers(SIZE)),int(rng.integers(SIZE))),(60,190),45,0,360,tuple(map(int,bg*.8)),-1)
    shade=cv2.GaussianBlur((ids>0).astype("float32"),(0,0),6)
    wall*=1-.35*np.roll(shade,(7,5),(0,1))[:,:,None]
    colors=palette.copy()
    if code=="train" and rng.random()<.45:
        inks=np.array([[24,27,29],[199,31,20],[38,88,161],[250,199,25],[218,219,213],[108,110,117],[29,135,87]])
        colors=inks[rng.integers(len(inks),size=len(palette))]
    rgb=colors[ids]*(buf[:,:,1:2].astype("float32")/206)+buf[:,:,2:3].astype("float32")*.20
    if original is not None:
        # Only the high-overlap camera matches contribute actual Unity foreground colours.
        rgb=.15*rgb+.85*original
    frame=np.where((ids>0)[:,:,None],rgb,wall)
    frame=frame.astype("float32")*rng.uniform(.87,1.13,3)+rng.uniform(-6,6)
    frame=cv2.GaussianBlur(frame,(3,3),rng.uniform(.32,.91))
    return np.clip(frame+rng.normal(0,2.3,frame.shape),0,255).astype(np.uint8)

def original_for(img,ids):
    raw=cv2.imread(str(img))
    assert raw.shape[:2]==(224,224)
    raw=cv2.resize(raw[:,:,::-1],(SIZE,SIZE))
    fg=np.max(np.abs(raw.astype(float)-np.median(np.vstack([raw[0],raw[-1]]),0)),axis=2)>18
    ov=(fg & (ids>0)).sum()/max(1,(fg | (ids>0)).sum())
    return (raw if ov>=.96 else None),float(ov)

def train_cases(rng):
    index=R/"assembly_reuse/synthetic-review.json"
    assert sha(index)==read(R/"assembly_reuse/results.json")["index"]["sha256"]
    selected=read(index)
    base=R/"guide_v40"
    assert sha(base/"records.json")==selected["source_sha256"]
    records={r["id"]:r for r in read(base/"records.json")["records"]}
    for kind in ("normal","missing","wrong_position","wrong_orientation"):
        choices=[r for r in selected["entries"] if r["step"].startswith("car-step-") and r["kind"]==kind]
        for k in rng.permutation(len(choices))[:plan["train_rows_per_state"]]:
            e=choices[k];src=records[e["id"]]
            img=(base/src["image"]).resolve()
            assert img.parent in {R/"guide_v40/renders",R/"guide_v39/renders"} and sha(img)==e["image_sha256"]
            assert src["split"]=="train" and src["guide_id"]=="lego-31040-car"
            assert src["part_id"]==e["instance"] and src["kind"]==kind and src["model_key"]==e["step"]
            perspective=int(e["id"].split("train-")[1][:2])%3==0
            exact=perspective and rng.random()<.86
            scale=1/(5*np.tan(np.deg2rad(17.5))) if exact else rng.uniform(.82,1.03)
            view=[src["yaw"],src["pitch"],scale,perspective,0 if exact else rng.uniform(-15,15)]
            yield e["step"],view,kind,e["instance"],e["id"],img if exact else None
    for i in range(plan["extra_early"]):
        key=f"car-step-{1+i%12:02}"
        view=[rng.uniform(-175,175),rng.uniform(9,69),rng.uniform(.79,1.01),bool(i%2),rng.uniform(-30,30)]
        yield key,view,"normal","","",None

def generate(split):
    folder=D/split
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"coco.json").exists():raise FileExistsError("Split already sealed")
    rng=np.random.default_rng(plan["seed"]+["train","dev","test"].index(split))
    images=[]; anns=[]; meta=[];counts=Counter()
    def emit(key,view,buf,palette,kind,target="",row="",img=None,pair=None):
        idx=len(images)+1;tag=f"{idx:04}"
        ids=buf[:,:,0].copy()
        ref=None
        if img is not None:
            ref,ov=original_for(img,ids)
            if ref is not None: counts["unity_colour"]+=1
        rgb=paint(buf,palette,rng,split,ref)
        assert cv2.imwrite(str(folder/(tag+".jpg")),rgb[:,:,::-1],[cv2.IMWRITE_JPEG_QUALITY,94])
        assert cv2.imwrite(str(folder/(tag+".png")),ids)
        parts,_,_,asset_hash=meshes(key)
        images.append(dict(id=idx,width=SIZE,height=SIZE,file_name=tag+".jpg"))
        decoded=np.zeros_like(ids)
        areas=np.bincount(ids.ravel(),minlength=len(parts)+1)
        for i,name,design,*_ in parts:
            if not areas[i]: continue
            assert not (target==name and kind=="missing")
            encoded=coco.encode(np.asfortranarray((ids==i).astype(np.uint8)))
            box=coco.toBbox(encoded).tolist()
            bit=coco.decode(encoded).astype(bool)
            assert not decoded[bit].any() and int(areas[i])==int(coco.area(encoded))
            decoded[bit]=i
            encoded["counts"]=encoded["counts"].decode("ascii")
            anns.append(dict(id=len(anns)+1,image_id=idx,category_id=1,segmentation=encoded,
                             bbox=box,area=int(areas[i]),iscrowd=0,instance_id=i,
                             scene_instance=name,part_file=design))
        assert np.array_equal(decoded,ids)
        meta.append(dict(id=idx,step=key,view=view,kind=kind,changed=target,source_case=row,
                         asset_sha256=asset_hash,unity_colour=ref is not None,pair=pair))
        counts[kind]+=1
        if idx%128==0:print(split,idx,len(anns),dict(counts),flush=True)
    if split=="train":
        for key,view,kind,target,row,img in train_cases(rng):
            buf,pal=raster(key,view,kind,target)
            emit(key,view,buf,pal,kind,target,row,img)
    else:
        keys=(["comet-step-02","comet-step-03","comet-step-04","comet-step-05"] if split=="dev"
              else ["truck31146-step-02","truck31146-step-03","truck31146-repair-11","truck31146-repair-40"])
        n=plan["development_views" if split=="dev" else "test_views"]
        for j in range(n):
            key=keys[j%len(keys)]
            view=[rng.uniform(-100,100),rng.uniform(16,64),rng.uniform(.8,.99),bool(j%2),rng.uniform(-12,12)]
            buf,pal=raster(key,view)
            count=np.bincount(buf[:,:,0].ravel())
            ids=[i for i in range(1,len(count)) if count[i]>=plan["min_probe_pixels"]]
            assert ids
            target=meshes(key)[0][int(rng.choice(ids))-1][1]
            emit(key,view,buf,pal,"normal",pair=j)
            missing,pal=raster(key,view,"missing",target)
            emit(key,view,missing,pal,"missing",target,pair=j)
    save(folder/"meta.json",meta)
    save(folder/"coco.json",dict(images=images,annotations=anns,categories=[dict(id=1,name="part")]))
    print(split,len(images),len(anns),dict(counts),sha(folder/"coco.json"),flush=True)

if __name__=="__main__":
    assert not (set(plan["train"]) & set(plan["dev"] + plan["test"])) and set(plan["dev"]).isdisjoint(plan["test"])
    P.mkdir(exist_ok=True)
    if not depth.WORKER.exists(): depth.build()
    depth.check()
    for split in ("dev","train"):
        if not (D/split/"coco.json").exists(): generate(split)
