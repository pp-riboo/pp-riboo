"""Acquire an external evaluation set of public, file-licensed object photographs."""
import argparse
import hashlib
import html
import io
import json
from pathlib import Path
import re
import time
from urllib import parse, request, error
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageOps

HERE=Path(__file__).resolve().parent
CATEGORIES={
    "origami":["Origami objects","Modular origami","Origami crane","Origami animals","Paper airplanes","Paper boats"],
    "lego":["Lego models of automobiles","Lego vehicles","Lego bricks","Lego sets","Lego trains"],
    "other":["Toy blocks","Wooden toys","Burr puzzles","Soma cubes","Rubik's Cubes","Wooden toy cars"],
}

def read(p):return json.loads(p.read_text(encoding="utf-8"))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding="utf-8")
def strip(value):return ' '.join(html.unescape(re.sub(r'<[^<>]+>',' ',value)).split())

def fetch(url,limit):
    if parse.urlsplit(url).hostname not in ("commons.wikimedia.org","upload.wikimedia.org","thumb.wikimedia.org"):
        raise ValueError("Only Wikimedia hosts are used")
    last=None
    for attempt in range(3):
        try:
            req=request.Request(url,headers={"User-Agent":"GuideCategoryResearch/1.0 (offline public object photograph evaluation)"})
            with request.urlopen(req,timeout=18) as resp:raw=resp.read(limit+1)
            if len(raw)>limit:raise ValueError("Image too large")
            return raw
        except (error.URLError,TimeoutError) as exc:
            last=exc
            if isinstance(exc,error.HTTPError) and exc.code in (403,404,429):break
            time.sleep(1+attempt)
    raise OSError(type(last).__name__)

def category(item):
    label,cat=item
    params=dict(action="query",format="json",generator="categorymembers",gcmtitle="Category:"+cat,
                gcmtype="file",gcmlimit=50,prop="imageinfo",iiprop="url|sha1|extmetadata|mime",
                iiextmetadatafilter="Artist|LicenseUrl|LicenseShortName|Attribution|Credit",iiurlwidth=500)
    try:
        query=json.loads(fetch("https://commons.wikimedia.org/w/api.php?"+parse.urlencode(params),3_000_000))
    except OSError:
        print(cat,"unavailable",flush=True)
        return []
    found=[]
    for page in query.get("query",{}).get("pages",{}).values():
        info=page.get("imageinfo",[{}])[0]
        if info.get("mime")!="image/jpeg":continue
        meta=info.get("extmetadata",{})
        def field(k):return strip(meta.get(k,{}).get("value",""))
        license_name=field("LicenseShortName")
        if not re.fullmatch(r"CC (?:BY(?:-SA)? [1-4]\.0|0)|CC0|Public domain",license_name,re.I):continue
        artist=field("Attribution") or field("Artist")
        if not artist or len(artist)>230:continue
        license_url=field("LicenseUrl") or ("https://creativecommons.org/publicdomain/mark/1.0/" if license_name=="Public domain" else "")
        if not license_url:continue
        found.append(dict(id=page["pageid"],title=page["title"][5:],artist=artist,credit=field("Credit")[:250],
            source=info["descriptionurl"],license=license_name,license_url=license_url,category=cat,label=label,
            original_sha1=info["sha1"],original=info["url"],thumb=info.get("thumburl","")))
    print(cat,len(found),flush=True)
    return found

def discover():
    rows={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for group in pool.map(category,((k,c) for k,v in CATEGORIES.items() for c in v)):
            for r in group:rows.setdefault(r["id"],r)
    save(HERE/"catalog.json",list(rows.values()))

def get_photo(row, dest=None, expected=None):
    dest=dest or HERE/"candidates"/(str(row["id"])+".jpg")
    if dest.is_file():
        if expected and hashlib.sha256(dest.read_bytes()).hexdigest()!=expected:
            raise ValueError("An existing evaluation image differs from its frozen digest")
        return True
    for url in dict.fromkeys([row["thumb"],row["original"]]):
        if not url:continue
        try:
            raw=fetch(url,22_000_000)
            if url==row["original"] and hashlib.sha1(raw).hexdigest()!=row["original_sha1"]:continue
            with Image.open(io.BytesIO(raw)) as image:
                if image.width*image.height>40_000_000:continue
                clean=ImageOps.exif_transpose(image).convert("RGB")
                clean.thumbnail((560,560),Image.Resampling.LANCZOS)
                image=Image.frombytes("RGB",clean.size,clean.tobytes())
                buffer=io.BytesIO()
                image.save(buffer,format="JPEG",quality=93,subsampling=0)
                data=buffer.getvalue()
                if expected and hashlib.sha256(data).hexdigest()!=expected:continue
                dest.write_bytes(data)
            return True
        except (OSError,ValueError):continue
    print("unavailable",row["id"],flush=True)
    return False

def preview():
    ids=read(HERE/"shortlist.json")
    rows=[r for r in read(HERE/"catalog.json") if r["id"] in set(ids)]
    (HERE/"candidates").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        flags=list(pool.map(get_photo,rows))
    for label in CATEGORIES:
        group=[r for ok,r in zip(flags,rows) if ok and r["label"]==label]
        if not group:continue
        canvas=Image.new("RGB",(168*5,147*((len(group)+4)//5)),"white")
        draw=ImageDraw.Draw(canvas)
        for i,r in enumerate(group):
            with Image.open(HERE/"candidates"/(str(r['id'])+'.jpg')) as image:
                image.thumbnail((162,120));x,y=i%5*168,i//5*147;canvas.paste(image,(x,y))
            draw.text((x,y+121),str(r["id"]),fill="black")
        canvas.save(HERE/("review-"+label+".jpg"))
    print("preview downloaded",sum(flags),"/",len(rows))

def restore():
    labels={r["id"]:r["commons_id"] for r in read(HERE/"labels.json")}
    sources={r["id"]:r for r in read(HERE/"catalog.json")}
    for entry in read(HERE/"inputs.json"):
        dest=HERE/entry["image"]
        dest.parent.mkdir(exist_ok=True)
        if not get_photo(sources[labels[entry["id"]]],dest,entry["sha256"]):
            raise RuntimeError("Source rendition has changed or is inaccessible")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["discover","preview","restore"]);args=p.parse_args()
    if (HERE/"frozen.json").exists() and args.action!="restore":
        p.error("This set is frozen. Use restore for missing images.")
    {"discover":discover,"preview":preview,"restore":restore}[args.action]()
