"""Render just the flight vehicles from the three original OMR sets on CPU."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import sys
import urllib.error
import urllib.request
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[1]
sys.path.insert(0,str(PROJECT/"tools"))
from omr_import import Importer,safe_name
from fetch_omr_dependencies import BASE,DEST,SHA,refs
sys.path.insert(0,str(PROJECT/"research/alignment_v20"))
import render20

SOURCES={"918":"https://library.ldraw.org/media/omr_models/116/918-1.mpd?v=1758937607",
         "924":"https://library.ldraw.org/media/omr_models/118/924-1.mpd?v=1758937607",
         "928":"https://library.ldraw.org/media/omr_models/784/928-1.mpd?v=1758937628"}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def dep(name):
    name=safe_name(name)
    for prefix in ("parts/","p/"):
        for directory in (DEST,PROJECT/"research/real_v51_data/ldraw",HERE/"ldraw"):
            p=directory/(prefix+name)
            if p.is_file():return name,p
    for prefix in ("parts/","p/"):
        rel=prefix+name
        try:
            with urllib.request.urlopen(BASE+rel,timeout=25) as f:raw=f.read(2_000_001)
        except urllib.error.HTTPError as e:
            if e.code==404:continue
            raise
        assert len(raw)<2_000_001 and raw.startswith(b"0 ")
        p=HERE/"ldraw"/rel;p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(raw)
        return name,p
    raise ValueError("Unknown LDraw file "+name)

def model_geometry(model,root,parts):
    @lru_cache(None)
    def geo(name):
        lines=model.sections[name] if name in model.sections else parts[name].read_text(encoding="utf-8-sig").splitlines()
        faces=[]
        for line in lines:
            words=line.split()
            if not words:continue
            if words[:2] in (["0","!DATA"],["0","!TEXMAP"]):
                raise ValueError("Unsupported embedded data")
            if words[0]=="1":
                child=safe_name(line.split(maxsplit=14)[14])
                pts=geo(child)
                if len(pts):
                    pos=np.array(words[2:5],np.float32);rot=np.array(words[5:14],np.float32).reshape(3,3)
                    faces.append(pts@rot.T+pos)
            if words[0] in ("3","4"):
                poly=np.array(words[2:],np.float32).reshape(-1,3)
                faces.append(poly[[0,1,2]][None])
                if words[0]=="4":faces.append(poly[[0,2,3]][None])
        return np.concatenate(faces) if faces else np.zeros((0,3,3),np.float32)
    return geo(root).copy()

def main():
    models={k:Importer(HERE/(k+".mpd"),DEST) for k in SOURCES}
    allsections={n:lines for m in models.values() for n,lines in m.sections.items()}
    roots={k:k+" - space ship.ldr" for k in SOURCES}
    pending=set(roots.values());resolved={};visited=set()
    with ThreadPoolExecutor(max_workers=5) as pool:
        while pending:
            prior=pending;pending=set();visited.update(prior)
            for name,p in pool.map(dep,sorted(prior-allsections.keys())):
                resolved[name]=p
            for name in prior:
                lines=allsections[name] if name in allsections else resolved[name].read_text(encoding="utf-8-sig").splitlines()
                pending.update(set(refs(lines))-visited)
            assert len(visited)<800
            print("CAD dependency files",len(resolved),flush=True)
    out={}
    for k,m in models.items():
        faces=model_geometry(m,roots[k],resolved)
        faces[:,:,1]*=-1
        low,high=faces.min((0,1)),faces.max((0,1));diam=np.linalg.norm(high-low)
        faces=(faces-(low+high)/2)/diam
        vectors=np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
        weight=np.linalg.norm(vectors,axis=1).astype(float); weight/=weight.sum()
        normals=vectors/np.maximum(np.linalg.norm(vectors,axis=1)[:,None],1e-12)
        rng=np.random.default_rng(int(k));ids=rng.choice(len(faces),180000,p=weight)
        uv=rng.uniform(size=(len(ids),2));uv[uv.sum(1)>1]=1-uv[uv.sum(1)>1]
        points=faces[ids,0]+uv[:,0:1]*(faces[ids,1]-faces[ids,0])+uv[:,1:2]*(faces[ids,2]-faces[ids,0])
        folder=HERE/"renders"/k;folder.mkdir(exist_ok=True,parents=True)
        items=[]
        for i,(e,a) in enumerate((e,a) for e in [-75,-45,-15,15,45,75] for a in range(0,360,30)):
            e,a=np.radians([e,a]);direction=np.array([np.cos(e)*np.cos(a),np.sin(e),np.cos(e)*np.sin(a)])
            rgb,mask=render20.raster(points,normals[ids],render20.camera(direction),direction*1.5,np.array([[260.,0,128],[0,260.,128],[0,0,1.]]))
            crop,info=render20.object_crop(rgb,mask/255,256);assert info["found"] and .01<(crop.min(2)<225).mean()<.8
            p=folder/(str(i).zfill(3)+".png");Image.fromarray(crop).save(p);items.append(dict(path=p.relative_to(HERE.parent).as_posix(),sha256=sha(p)))
        out[k]=dict(url=SOURCES[k],source_sha256=sha(HERE/(k+".mpd")),section=roots[k],triangles=len(faces),references=items)
        print("Rendered",k,len(items),flush=True)
    (HERE/"cad.json").write_text(json.dumps(dict(models=out,ldraw_commit=SHA,
        files={n:dict(path=p.relative_to(PROJECT).as_posix(),sha256=sha(p)) for n,p in sorted(resolved.items())}),indent=2))
if __name__=="__main__":main()
