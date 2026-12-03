"""Fetch anonymized evaluation frames of physical PIXIE assemblies at a pinned release."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
SOURCE = RESEARCH / "external_v18/source"

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def write(p, d):
    p.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")

def plan():
    index = read(SOURCE / "PIXIE-dataset-tree.json")
    # Exclude previously acquired or selected PIXIE images (including multiple copies
    # of a name in different model folders). Raw inventory/pose files are catalogues.
    prior = set()
    provenance = []
    for d in RESEARCH.iterdir():
        if not d.is_dir() or d == HERE:
            continue
        candidates = [*d.glob("*acquisition*.json"), *d.glob("*selection*.json"),
                      *d.glob("source/*acquisition*.json"), *d.glob("source/*selection*.json")]
        for p in candidates:
            found = re.findall(r"IMG_\d+\.JPG",p.read_text(encoding="utf-8"),flags=re.IGNORECASE)
            if found:
                prior.update(s.upper() for s in found)
                provenance.append(p.relative_to(RESEARCH).as_posix())
    group = {}
    for obj in index["tree"]:
        path = Path(obj["path"])
        fields = path.parts
        if (len(fields)!=5 or fields[2]!="data" or path.suffix.lower()!=".jpg"
                or path.name.upper() in prior):
            continue
        state = fields[3]
        if state.startswith("color"):
            defect = False
        elif state.startswith("assembly_mistake") and "clutter" not in state:
            defect = True
        else:
            continue
        group.setdefault((fields[1],defect),[]).append(obj)
    rows=[]
    for (model,defect), entries in sorted(group.items()):
        ordered = sorted(entries, key=lambda r: hashlib.sha256(("v57-assembly/"+r["path"]).encode()).hexdigest())
        used = set()
        for row in ordered:
            scenario = Path(row["path"]).parent.name
            if scenario in used:
                continue
            used.add(scenario)
            rows.append(dict(model=model, scenario=scenario, incorrect_assembly=defect,
                             source=row["path"], blob=row["sha"], bytes=row["size"]))
            if len(used)==2:
                break
    write(HERE/"external-plan.json", dict(commit=index["sha"],excluded_names=len(prior),
          checked_prior_lists=provenance, selected=rows,training=False))
    print("Locked",len(rows),"external photographs",flush=True)

def fetch(item):
    r,commit=item
    url="https://raw.githubusercontent.com/ZEISS/PIXIE-dataset/"+commit+"/"+r["source"]
    with urlopen(Request(url,headers={"User-Agent":"public-image-evaluation"}),timeout=45) as response:
        data=response.read(12_000_001)
    assert len(data)==r["bytes"] and hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==r["blob"]
    dest=HERE/"external"/(r["blob"][:16]+".png")
    with Image.open(BytesIO(data)) as im:
        im=ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((768,768), Image.Resampling.LANCZOS)
        Image.frombytes("RGB",im.size,im.tobytes()).save(dest)
    assert not Image.open(dest).getexif()
    return {**r,"path":dest.relative_to(HERE).as_posix(),"sha256":hashlib.sha256(dest.read_bytes()).hexdigest()}

if __name__=="__main__":
    if not (HERE/"external-plan.json").exists():
        plan()
    if "fetch" in sys.argv:
        plan_=read(HERE/"external-plan.json")
        (HERE/"external").mkdir(exist_ok=True)
        with ThreadPoolExecutor(3) as pool:
            rows=list(pool.map(fetch, [(r,plan_["commit"]) for r in plan_["selected"]]))
        write(HERE/"external-manifest.json",rows)
        print("Retrieved",len(rows),flush=True)
