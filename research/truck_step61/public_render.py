"""Generate and compare local renders of the redistributable 31146 repair meshes."""
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ASSETS = HERE.parents[1] / "unity/Assets/Yaneodo/Resources/Lego"
BANK = HERE / "private/render-bank-v1.npz"
CASES = {11: ("normal", "missing", "misplaced"), 40: ("normal", "missing")}


@lru_cache(maxsize=2)
def geometry(step):
    asset = json.loads((ASSETS / f"truck31146-repair-{step}.json").read_text())
    return [(p["id"], np.array(p["vertices"]).reshape(-1, 3)[np.array(p["triangles"]).reshape(-1, 3)],
             np.array(p["base_color"]) * 255) for p in asset["parts"]], asset["motions"]


def render(step, state, yaw, pitch, *, motion=None, lifted=0):
    parts, motions = geometry(step)
    selected = next((m for m in motions if m["key"] == motion), None)
    a,b = np.radians([yaw,pitch])
    right = np.array([np.cos(a),0,np.sin(a)])
    eye = np.array([np.sin(a)*np.cos(b),np.sin(b),-np.cos(a)*np.cos(b)])
    up = np.cross(right,eye)
    projection = np.stack([right,-up,eye]).T
    triangles, colors, tags = [], [], []
    for name, faces, color in parts:
        wedge = name.startswith("s11-gray")
        cover = name == "s40-side-cover"
        tag = 1 if wedge or cover else 2 if name == "s11-long-plate" else 0
        if state == "missing" and (wedge or cover):
            continue
        if state == "misplaced" and tag == 2:
            faces = faces - [0.008,0,0]
        if selected and name in selected["part_ids"]:
            faces = faces + lifted * np.array([selected["start_offset"][k] for k in "xyz"])
        triangles.append(faces @ projection)
        normal = np.cross(faces[:,1]-faces[:,0], faces[:,2]-faces[:,0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1)[:,None],1e-12)
        colors.append(np.clip(color*(.62+.38*np.abs(normal @ [.35,.83,-.42]))[:,None],0,255))
        tags.extend([tag]*len(faces))
    tri=np.concatenate(triangles)
    pts=tri[:,:,:2] * (3800 if step==11 else 7600)
    pts += [240,170] - (np.concatenate([p[1] for p in parts]) @ projection)[:,:,:2].reshape(-1,2).mean(0)*(3800 if step==11 else 7600)
    pts=np.rint(pts).astype(np.int32)
    rgb=np.full((340,480,3),241,np.uint8)
    mask=np.zeros(rgb.shape[:2],np.uint8)
    palette=np.concatenate(colors).astype(int).tolist()
    for i in np.argsort(tri[:,:,2].mean(1)):
        cv2.fillConvexPoly(rgb,pts[i],palette[i])
        cv2.fillConvexPoly(mask,pts[i],tags[i])
    return rgb,mask


def normalize(rgb):
    bg=np.median(np.concatenate([rgb[0],rgb[-1],rgb[:,0],rgb[:,-1]]),axis=0)
    fg=np.max(np.abs(rgb.astype(float)-bg),axis=2)>35
    regions=cv2.connectedComponentsWithStats(fg.astype(np.uint8))[2][1:]
    if not len(regions): return None
    x,y,w,h,area=max(regions,key=lambda row:row[4])
    if area<160 or w<15 or h<12 or area/(w*h)<.17: return None
    roi=rgb[y:y+h,x:x+w].copy()
    roi[~fg[y:y+h,x:x+w]]=241
    return cv2.resize(roi,(128,96),interpolation=cv2.INTER_AREA), (x,y,w,h)


def prepare():
    import os
    from tempfile import NamedTemporaryFile
    bank={}
    for step,states in CASES.items():
        for yaw in (-24,0,24):
            for pitch in ((44,60) if step==11 else (18,35)):
                for state in states:
                    rgb,mask=render(step,state,yaw,pitch)
                    thumb,box=normalize(rgb)
                    x,y,w,h=box
                    key=f"{step}_{yaw}_{pitch}_{state}"
                    bank[key]=thumb
                    # Use target sites on the correctly seated geometry for repair bounds.
                    if state=="normal":
                        bank[key+"_site"]=cv2.resize(mask[y:y+h,x:x+w],(128,96),interpolation=cv2.INTER_NEAREST)
    BANK.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=BANK.parent,suffix=".npz",delete=False) as tmp:
        np.savez_compressed(tmp,**bank)
    os.replace(tmp.name,BANK)


def compare(rgb,step):
    item=normalize(rgb)
    if item is None: return "uncertain",None
    target,box=item
    with np.load(BANK,allow_pickle=False) as bank:
        options=[]
        for k in bank.files:
            if not k.startswith(str(step)+"_") or k.endswith("_site"): continue
            view,state=k.rsplit("_",1)
            sites=bank[view+"_normal_site"]
            delta=np.abs(target.astype(float)-bank[k]).mean(axis=2)
            active=sites>0
            options.append((float(.45*delta.mean()+.55*delta[active].mean()),state,sites))
    options.sort(key=lambda v:v[0])
    score,state,sites=options[0]
    runner=next(v[0] for v in options if v[1]!=state)
    if score>20 or runner-score<1.6: return "uncertain",None
    yy,xx=np.where(sites==(2 if state=="misplaced" else 1))
    x,y,w,h=box
    if not len(xx): return "uncertain",None
    return state,dict(x=float(x+xx.min()*w/128)/rgb.shape[1],y=float(y+yy.min()*h/96)/rgb.shape[0],
                      width=float((np.ptp(xx)+1)*w/128)/rgb.shape[1],height=float((np.ptp(yy)+1)*h/96)/rgb.shape[0])
