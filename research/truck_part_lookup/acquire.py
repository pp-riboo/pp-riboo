"""Fetch a bounded MOST subset for a loose-part-to-manual retrieval check."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import struct
import sys
import zlib
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
R = HERE.parent
spec = importlib.util.spec_from_file_location("most_archive", R/"parts_v47/acquire.py")
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)

IDS = ("2445","3023","3832","4282","3034","3795","3020","4477","60479","3710","3031")


def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()


def plan():
    prior = []
    for f in [R/"parts_v47/manifest.json",R/"parts_transfer_v54/additional.json",
              *(R/"v52_parts"/f"additional-{s}.json" for s in ("train","dev","test"))]:
        prior.extend(json.loads(f.read_text("utf-8")))
    seen = {r.get("source_member") for r in prior}
    seen_groups = {r.get("source_group") for r in prior if r.get("domain")=="photo"}
    archive.write = lambda *_: None
    bins = defaultdict(list)
    for r in archive.directory():
        domain,part,_ = r["name"].split("/")
        if part in IDS and r["compressed"]<450000 and r["name"] not in seen:
            bins[part,domain].append(r)
    selected=[]
    for (part,domain),rows in sorted(bins.items()):
        groups=set()
        originals=set()
        for r in sorted(rows,key=lambda r:hash_bytes(("manual-part-first/"+r["name"]).encode())):
            group,original=archive.group(r)
            if original in originals or (domain=="photos" and group in seen_groups):
                continue
            if domain=="renders" and group in groups:
                continue
            originals.add(original)
            groups.add(group)
            selected.append({**r,"part":part,"role":"reference" if domain=="renders" else "evaluation","group":group})
            if len(originals)>=(8 if domain=="renders" else (10 if part=="3023" else 4 if part!="2445" else 6)):
                break
    assert all(sum(r["part"]==p and r["role"]=="reference" for r in selected)==8 for p in IDS)
    return selected


def fetch(r):
    raw=archive.portion(r["local_offset"],30+len(r["name"].encode())+300+r["compressed"])
    assert raw[:4]==b"PK\x03\x04"
    n,e=struct.unpack_from("<HH",raw,26)
    blob=raw[30+n+e:30+n+e+r["compressed"]]
    content=zlib.decompress(blob,-15) if r["method"]==8 else blob
    assert len(content)==r["uncompressed"] and zlib.crc32(content)&0xffffffff==r["crc32"]
    path=HERE/"images"/(hash_bytes(r["name"].encode())[:18]+".png")
    with Image.open(BytesIO(content)) as im:
        rgb=ImageOps.exif_transpose(im).convert("RGB")
        Image.frombytes("RGB",rgb.size,rgb.tobytes()).save(path)
    return dict(part_id=r["part"],role=r["role"],source_group=r["group"],source_member=r["name"],
                root=HERE.name,path=path.relative_to(HERE).as_posix(),sha256=hash_bytes(path.read_bytes()))


if __name__=="__main__":
    frozen=HERE/"selection.json"
    if not frozen.exists():
        frozen.write_text(json.dumps(plan(),indent=2),encoding="utf-8")
    if sys.argv[1:]==["fetch"]:
        if (HERE/"manifest.json").exists():
            raise FileExistsError("Acquisition already complete")
        rows=json.loads(frozen.read_text("utf-8"))
        (HERE/"images").mkdir(exist_ok=True)
        archive.portion(rows[0]["local_offset"],30)
        with ThreadPoolExecutor(2) as pool:
            out=list(pool.map(fetch,rows))
        (HERE/"manifest.json").write_text(json.dumps(out,indent=2),encoding="utf-8")
        print("Retrieved",len(out),"clean RGB part photos/renders")
