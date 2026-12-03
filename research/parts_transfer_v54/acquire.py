"""Sparse anonymous reads of a CC BY 4.0 MOST archive using a cached public ZIP index."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import re
import struct
import sys
import zlib
from PIL import Image, ImageOps

BASE=Path(__file__).resolve().parent
OLD=BASE.parent/"parts_v47"
SOURCE=BASE.parent/"v52_parts"
spec=importlib.util.spec_from_file_location("most_zip54", OLD/"acquire.py")
archive=importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def write(p,data):
    with p.open("x",encoding="utf8") as fp:
        json.dump(data,fp,indent=2)

def code(s):
    return hashlib.sha256(s.encode()).hexdigest()

def select():
    lock=read(OLD/"split-frozen.json")
    fams=lock["canonical_family_map"]
    prior=read(OLD/"manifest.json")
    for role in ("train","dev","test"):
        prior+=read(SOURCE/f"additional-{role}.json")
    exclude={r["canonical_family"] for r in prior}
    exclude.update(read(SOURCE/"cross-plan.json")["prescribed_ids"])
    used={int(r["source_group"].split(":")[1]) for r in prior
          if re.fullmatch(r"photo:\d+",r["source_group"])}
    buckets=defaultdict(lambda:defaultdict(list))
    # Use the existing cached central directory in place without writes to the parent.
    n=archive.META["central_size"]
    assert all((OLD/"central"/f"{i:09d}.bin").stat().st_size==min(n-i,4*1024**2) for i in range(0,n,4*1024**2))
    archive.write=lambda _path,_data:None
    for r in archive.directory():
        domain,part,_=r["name"].split("/")
        if not part.isdigit() or fams.get(part,part) in exclude or r["compressed"]>480_000:
            continue
        group,_=archive.group(r)
        if domain=="photos" and not re.fullmatch(r"photo:\d+",group):
            continue
        candidates=buckets[part][domain]
        if len(candidates)<130:
            candidates.append(dict(r,source_group=group))
    selected=[]
    counts={"train":0,"fresh":0}
    for part in sorted(buckets,key=lambda k:code("parts54new/"+k)):
        family=fams.get(part,part)
        if family in exclude:
            continue
        bucket=int(code("v47-split:"+family)[:8],16)%100
        role="train" if bucket<70 else "fresh" if bucket>=85 else None
        if not role or counts[role]>=8:continue
        photos=[]
        blocks=set()
        originals=set()
        for r in sorted(buckets[part]["photos"],key=lambda r:code(r["name"])):
            b=int(r["source_group"].split(":")[1])
            origin=archive.group(r)[1]
            if origin not in originals and not any(b+d in used for d in (-1,0,1)):
                photos.append(r);blocks.add(b);originals.add(origin)
            if len(photos)==4:break
        renders=[]
        timestamps=set()
        for r in sorted(buckets[part]["renders"],key=lambda r:code(r["name"])):
            if r["source_group"] not in timestamps:
                renders.append(r);timestamps.add(r["source_group"])
            if len(renders)==4:break
        if min(len(photos),len(renders))<4:continue
        used.update(blocks);exclude.add(family);counts[role]+=1
        for domain,records in (("photo",photos),("render",renders)):
            selected.extend(dict(r,part_id=part,canonical_family=family,split=role,domain=domain) for r in records)
        if min(counts.values())==8:break
    assert selected
    write(BASE/"acquisition-plan.json",selected)
    print("New-family selection", counts,flush=True)

def fetch(r):
    name=r["name"]
    dst=BASE/"images"/(code(name)[:24]+".png")
    # Use Range requests. Retry only transport failures in the public reader;
    # a 429 stops downloads rather than switching routes.
    data=archive.portion(r["local_offset"],r["compressed"]+len(name.encode())+300)
    assert data[:4]==b"PK\x03\x04"
    n,e=struct.unpack_from("<HH",data,26)
    payload=data[30+n+e:30+n+e+r["compressed"]]
    raw=zlib.decompress(payload,-15) if r["method"]==8 else payload
    assert len(raw)==r["uncompressed"] and zlib.crc32(raw)&0xffffffff==r["crc32"]
    with Image.open(BytesIO(raw)) as im:
        rgb=ImageOps.exif_transpose(im).convert("RGB")
        pixels=rgb.tobytes()
        clean=Image.frombytes("RGB",rgb.size,pixels)
        clean.save(dst)
    return {**{k:r[k] for k in ("domain","part_id","canonical_family","split","source_group")},
            "path":dst.relative_to(BASE).as_posix(),"root":BASE.name,
            "sha256":hashlib.sha256(dst.read_bytes()).hexdigest(),
            "pixel_sha256":hashlib.sha256(clean.width.to_bytes(4,"little")+clean.height.to_bytes(4,"little")+pixels).hexdigest(),
            "source_member":name}

def acquire():
    rows=read(BASE/"acquisition-plan.json")
    target=BASE/"additional.json"
    if target.exists():raise FileExistsError(target.name)
    folder=BASE/"images";folder.mkdir(exist_ok=True)
    archive.portion(rows[0]["local_offset"],30)
    with ThreadPoolExecutor(3) as pool:
        results=list(pool.map(fetch,rows))
    seen={r["pixel_sha256"] for r in read(OLD/"manifest.json")}
    for role in ("train","dev","test"):
        seen.update(r["pixel_sha256"] for r in read(SOURCE/f"additional-{role}.json"))
    kept=[]
    for r in results:
        if r["pixel_sha256"] not in seen:
            kept.append(r);seen.add(r["pixel_sha256"])
    write(target,kept)
    print("Kept",len(kept),"new photos/renders")

if __name__=="__main__":
    {"select":select,"acquire":acquire}[sys.argv[1]]()
