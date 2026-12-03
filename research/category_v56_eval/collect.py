"""Discover public, file-licensed photographs for a sealed category evaluation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import random
import re
import sys
import time
import unicodedata
from urllib import parse, request, error

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(1,str(R/"category_v54_external"))
from acquire import fetch, get_photo, read, save, strip

TEMP=HERE/"review"
STAGING=TEMP
CATS={
 "stapler":["Staplers","Staplers by manufacturer","Swingline staplers","Staplers from Germany","Staplers from Japan","Historical staplers","Red staplers"],
 "sharpener":["Pencil sharpeners","Cranked pencil sharpeners","Electric pencil sharpeners","Faber-Castell pencil sharpeners","Staedtler pencil sharpeners","Pencil sharpeners from the GDR"],
 "origami":["Origami animals","Origami objects","Origami birds","Origami flowers","Modular origami","Paper boats","Paper airplanes","Origami crane","Origami dragons"],
 "lego":["Lego minifigures","Lego Mindstorms","Lego Mindstorms NXT","Lego robots","Lego Technic","Lego models of automobiles","Lego models of aircraft","Lego minifigure photography","Lego minifigures by theme","Lego Star Wars minifigures","Lego bricks","Lego photography","Lego at work","Lego Serious Play"],
}
QUERIES=['"lego" "for scale"','"minifigure" "desk"','"lego" "desk"','"minifig" "table"','"lego" "keyboard"','"lego" "forest"','"lego" "grass"','"lego" "beach"','"minifigure" "nature"','"lego" robot laboratory','"minifig" "garden"','"Lego" "dandelion"','"lego" minifigure tree','"lego" minifigure leaf','"lego" "laptop"','"lego" minifigure rocks','"lego" "on my"','"minifigures" "macro"']

def norm(val):
    return re.sub(r"[^\w]+","",unicodedata.normalize("NFKC",val).casefold())

def previous():
    old = []
    for name in ("category_v54_external","v52_photos","category_v55_eval"):
        old.extend(read(R/name/"attribution.json"))
    ids={str(r.get("commons_id",r["id"])) for r in old}
    ids.update(str(j) for j in read(R/"category_v54_external/shortlist.json"))
    return ids,{r.get("original_sha1") for r in old},{norm(r["creator"]) for r in old}

def query(task):
    kind,mode,term=task
    base=dict(action="query",format="json",prop="imageinfo",iiprop="url|sha1|extmetadata|mime",
              iiextmetadatafilter="Artist|LicenseUrl|LicenseShortName|Attribution|Credit",iiurlwidth=500)
    if mode=="cat":base.update(generator="categorymembers",gcmtitle="Category:"+term,gcmtype="file",gcmlimit=50)
    else:base.update(generator="search",gsrsearch=term,gsrnamespace=6,gsrlimit=30)
    items=[]
    for _ in range(4 if mode=="cat" else 1):
        url="https://commons.wikimedia.org/w/api.php?"+parse.urlencode(base)
        for attempt in range(3):
            try:
                with request.urlopen(request.Request(url,headers={"User-Agent":"GuideCategoryResearch/1.0 (offline evaluation of object photographs)"}),timeout=18) as resp:
                    res=json.load(resp)
                break
            except error.HTTPError as exc:
                if exc.code!=429 or attempt==2: raise
                time.sleep(min(60,max(15,int(exc.headers.get("Retry-After","20"))))+1)
        time.sleep(1.35)
        for p in res.get("query",{}).get("pages",{}).values():
            inf=p.get("imageinfo",[{}])[0]
            if inf.get("mime")!="image/jpeg":continue
            def field(k):return strip(inf.get("extmetadata",{}).get(k,{}).get("value",""))
            lic,artist=field("LicenseShortName"),field("Attribution") or field("Artist")
            if not re.fullmatch(r"CC (?:BY(?:-SA)? [1-4]\.0|0)|CC0|Public domain",lic,re.I):continue
            licurl=field("LicenseUrl") or ("https://creativecommons.org/publicdomain/mark/1.0/" if lic=="Public domain" else "")
            if not licurl or not artist or len(artist)>230:continue
            items.append(dict(id=p["pageid"],kind=kind,category=term,title=p["title"][5:],artist=artist,credit=field("Credit")[:250],
                              license=lic,license_url=licurl,source=inf["descriptionurl"],original_sha1=inf["sha1"],original=inf["url"],thumb=inf.get("thumburl","")))
        if not res.get("continue"): break
        base.update(res["continue"])
    return items

def discover():
    prev_id,old_sha,old_creator=previous()
    tasks=[(k,"cat",t) for k,terms in CATS.items() for t in terms]+[("lego","search",t) for t in QUERIES]
    found={r["id"]:r for r in read(TEMP/"catalog.json")} if (TEMP/"catalog.json").exists() else {}
    for task in tasks:
        if sum(r["category"]==task[2] for r in found.values())>=5:continue
        for r in query(task):
            if str(r["id"]) in prev_id or r["original_sha1"] in old_sha or norm(r["artist"]) in old_creator:continue
            found.setdefault(r["id"],r)
        TEMP.mkdir(exist_ok=True)
        save(TEMP/"catalog.json",list(found.values()))
        print(task[2],len(found),flush=True)
    if len(found)<40:raise RuntimeError("Incomplete public catalog")
    TEMP.mkdir(exist_ok=True)
    save(TEMP/"catalog.json",list(found.values()))
    print(dict(Counter(r["kind"] for r in found.values())),flush=True)

def sheets(rows,prefix):
    for start in range(0,len(rows),24):
        small=rows[start:start+24]
        sheet=Image.new("RGB",(960,155*((len(small)+3)//4)),"white")
        d=ImageDraw.Draw(sheet)
        for i,r in enumerate(small):
            path=TEMP/(str(r["id"])+".jpg")
            with Image.open(path) as im:
                im.thumbnail((232,135))
                x,y=(i%4)*240,(i//4)*155
                sheet.paste(im,(x,y))
                d.text((x,y+135),str(r["id"]),fill="black")
        sheet.save(TEMP/(prefix+str(start//24)+".jpg"),quality=90)

def preview(extra,only=None):
    rows=read(TEMP/"catalog.json")
    for k in CATS:
        if only and k!=only:continue
        if extra and k!="lego":continue
        among=[r for r in rows if r["kind"]==k]
        random.Random(56671+extra).shuffle(among)
        if k=="lego":
            among.sort(key=lambda r:(r["category"] not in QUERIES,not any(t in r["title"].lower() for t in ("scale","minifig","desk","table","garden","grass","brick","workshop"))))
        target={"lego":145,"origami":46,"sharpener":50,"stapler":50}[k]
        if extra:target=170
        count=Counter()
        candidates=[]
        for cap in (1,2,3):
            for r in among:
                if r in candidates or count[norm(r["artist"])]>=cap:continue
                if extra and (TEMP/(str(r["id"])+".jpg")).exists():continue
                candidates.append(r);count[norm(r["artist"])]+=1
                if len(candidates)>=target:break
            if len(candidates)>=target:break
        with ThreadPoolExecutor(max_workers=5) as pool:
            ok=list(pool.map(lambda r:get_photo(r,TEMP/(str(r["id"])+".jpg")),candidates))
        accepted=[r for r,flag in zip(candidates,ok) if flag]
        sheets(accepted,k+("more" if extra else ""))
        print(k,"preview",len(accepted),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("discover","preview","more"))
    parser.add_argument("--only",choices=CATS)
    args=parser.parse_args()
    if (HERE/"frozen.json").exists():raise RuntimeError("Holdout already frozen")
    discover() if args.action=="discover" else preview(args.action=="more",args.only)
