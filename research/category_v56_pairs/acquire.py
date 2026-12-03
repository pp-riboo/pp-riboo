"""Bounded public camera acquisition; no private credentials or tracking."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import re
import tempfile
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen
import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
R=HERE.parent
STAGE=HERE/"staging"
STAGE.mkdir(exist_ok=True)
BASE="https://huggingface.co"
SEARCH=["lego","duplo"]
WEB=["enpeicv/so101_test","sihyun77/suho_main_2","love3165303/so100_pick2","Haribot099/so101_60"]
EXCLUDE={"openrob-furg","reisato80","andreaskoepf","rems3n","lerobot","aaronsu11","shreyasgite","aractingi","hrhraj"}

def get(url,limit,h=None):
    with urlopen(Request(url,headers={"User-Agent":"LocalObjectPresenceResearch/1.0",**(h or {})}),timeout=30) as f:
        s=f.read(limit+1)
        if len(s)>limit: raise ValueError("size exceeds bound")
        return s

def read(p): return json.loads(p.read_text(encoding="utf8"))
def save(p,v): p.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding="utf8")
def info(name):
    detail=json.loads(get(BASE+"/api/datasets/"+name,10000000))
    if (detail.get("cardData") or {}).get("license") not in {"apache-2.0","mit","cc-by-4.0","cc0-1.0"} or detail.get("gated") or detail["id"].split("/")[0] in EXCLUDE: return
    rev=detail["sha"]
    root=BASE+"/datasets/"+name+"/resolve/"+rev+"/"
    files=[r["rfilename"] for r in detail.get("siblings",[])]
    videos=[f for f in files if f.startswith("videos/") and f.endswith(".mp4") and re.search("episode[_-][0-9]+",f)]
    camera={}
    for p in videos:
        key=p.rsplit("/",1)[0]
        if any(w in key.lower() for w in ["wrist","gripper","hand","in_hand"]):continue
        camera.setdefault(key,[]).append(p)
    if not camera:return
    task=""
    if "meta/tasks.jsonl" in files:task=get(root+"meta/tasks.jsonl",150000).decode()
    if not any(x in (name+" "+task).lower() for x in ["lego","duplo"]):return
    return {"name":name,"revision":rev,"license":detail["cardData"]["license"],"task":task[:400],"cameras":{k:sorted(v) for k,v in camera.items()}}

def discover():
    candidates=list(WEB)
    for q in SEARCH:
        hits=json.loads(get(BASE+"/api/datasets?search="+q+"&limit=800",6000000))
        fit=[r["id"] for r in hits if "/" in r["id"] and r["id"].split("/")[0] not in EXCLUDE and any(s in r["id"].lower() for s in ["pick","place","so100","so101","in_box","in-box","bin","grab","move","robot","pickup","duplo","remove"])]
        candidates.extend(fit)
    seen=set(); names=[]
    for c in candidates:
        owner=c.split("/")[0]
        if owner not in seen: names.append(c); seen.add(owner)
    def fetch(c):
        try:return info(c)
        except Exception:return None
    with cf.ThreadPoolExecutor(max_workers=10) as ex: rows=[r for r in ex.map(fetch,names[:150]) if r]
    save(STAGE/"sources.json",rows)
    print("sources",len(rows));print([(i,r["name"],[(k,len(v)) for k,v in r["cameras"].items()]) for i,r in enumerate(rows)])

def video(row,cam,ep,code):
    camera=list(row["cameras"])[cam]
    path=row["cameras"][camera][ep]
    root=BASE+"/datasets/"+row["name"]+"/resolve/"+row["revision"]+"/"
    limit=64 if row["name"].split("/")[0] in {"borisedestein","TomeroSama07","aytrus"} else 18
    data=get(root+quote(path,safe="/"),limit*1024*1024)
    with tempfile.TemporaryDirectory(dir=STAGE) as tmp:
        name=Path(tmp)/"scene.mp4";name.write_bytes(data)
        cap=cv2.VideoCapture(str(name));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=float(cap.get(cv2.CAP_PROP_FPS))
        if n<10:raise ValueError("clip too short")
        fractions=[.01,.25,.46,.66,.81,.93,.99]
        frames=[min(n-1,max(0,int(f*n))) for f in fractions]
        for step,ind in enumerate(frames):
            cap.set(cv2.CAP_PROP_POS_FRAMES,ind)
            ok,img=cap.read()
            if not ok:raise ValueError("decode failed")
            im=Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB));im.thumbnail((800,640),Image.Resampling.LANCZOS)
            im.save(STAGE/f"{code}-{step}.png")
        cap.release()
    result=dict(code=code,name=row["name"],revision=row["revision"],license=row["license"],camera_file=path,frames=frames,length=n,fps=fps,video_sha256=hashlib.sha256(data).hexdigest(),task=row["task"])
    save(STAGE/(code+".json"),result)

def fetch(jobs):
    rows=read(STAGE/"sources.json")
    def worker(job):
        idx,cam,ep=job;code=f"s{idx:03d}c{cam}e{ep:03d}"
        if (STAGE/(code+".json")).exists():return code
        try:video(rows[idx],cam,ep,code);return code
        except Exception as e:print("skip",code,type(e).__name__,str(e)[:80],flush=True)
    with cf.ThreadPoolExecutor(max_workers=6) as ex:codes=[c for c in ex.map(worker,jobs) if c]
    print("received",len(codes)); return codes

def sheets(codes,label):
    for pos in range(0,len(codes),6):
        rows=codes[pos:pos+6];sheet=Image.new("RGB",(7*165,len(rows)*136),"white");draw=ImageDraw.Draw(sheet)
        for j,key in enumerate(rows):
            for step in range(7):
                with Image.open(STAGE/f"{key}-{step}.png") as im:
                    im.thumbnail((164,111));sheet.paste(im,(step*165,j*136+19))
                draw.text((step*165,j*136),f"{key}/{step}",fill="black")
        sheet.save(STAGE/f"{label}-{pos//6}.jpg",quality=88)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action");p.add_argument("items",nargs="*");a=p.parse_args()
    if a.action=="discover": discover()
    if a.action=="inspect":
        rows=read(STAGE/"sources.json")
        jobs=[(i,k,0) for i,r in enumerate(rows) for k,c in enumerate(r["cameras"]) if k<2]
        sheets(fetch(jobs),"pilot")
    if a.action=="more":
        jobs=[tuple(map(int,item.split(","))) for item in a.items]
        sheets(fetch(jobs),"more-"+str(len(jobs)))
