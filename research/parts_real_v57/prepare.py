from collections import Counter,defaultdict
import cv2
import numpy as np
from PIL import Image
from acquire import HERE,R,read,write,CATALOG
import re

def signature(row):
    path=R/row["root"]/row["path"]
    with Image.open(path) as im:
        assert not im.getexif()
        thumb=np.asarray(im.convert("RGB").resize((32,32),Image.Resampling.LANCZOS))
    gray=cv2.cvtColor(thumb,cv2.COLOR_RGB2GRAY).astype("float32")
    freq=cv2.dct(gray)[:8,:8].ravel()[1:]
    return np.packbits(freq>np.median(freq)).tobytes(),thumb.astype("int16")

def near(a,b):
    return (int.from_bytes(a[0],"big")^int.from_bytes(b[0],"big")).bit_count()<=4 and np.abs(a[1]-b[1]).mean()<=8

def main():
    new=read(HERE/"acquired.json")+read(HERE/"acquired-3010.json")
    historical=[{**r,"role":"old45","baseline_exposure":False,"session":r["source_group"]} for r in read(R/"truck_part_lookup/manifest.json")
                if r["role"]=="evaluation"]
    prior_cad={r["source_member"]:r for r in read(R/"truck_part_lookup/manifest.json") if r["role"]=="reference"}
    # Both models get precisely the same catalogue. Train CAD and reference CAD are public
    # gallery data, never photographed test positives.
    rows=historical+new
    seen=set();result=[]
    sigs=defaultdict(list)
    reasons=Counter()
    heldout_groups={r["source_group"] for r in rows if r["role"] in ("old45","additional","test")}
    order={"old45":0,"test":1,"additional":2,"dev":3,"train":4,"cad":5}
    for r in sorted(rows,key=lambda r:order[r["role"]]):
        if r["role"] in ("train","dev") and r["source_group"] in heldout_groups:
            reasons["heldout_recording_block"]+=1
            continue
        k=r["sha256"]
        if k in seen:
            reasons["same_pixels"]+=1
            continue
        seen.add(k)
        if r["role"]!="cad":
            sig=signature(r)
            if any(near(sig,other) for role,other in sigs[r["part_id"]] if role!=r["role"]):
                reasons["cross_role_perceptual_near_duplicate"]+=1
                continue
            sigs[r["part_id"]].append((r["role"],sig))
        result.append(r)
    assert all(sum(r["part_id"]==p and r["role"]=="cad" for r in result)>=16 for p in CATALOG)
    train=[r for r in result if r["role"]=="train"]
    tests=[r for r in result if r["role"] in ("test","old45","additional")]
    train_groups={r["source_group"] for r in train}
    assert not train_groups.intersection(r["source_group"] for r in tests)
    def time_ms(r):
        number=re.search(r"_(\d{10,13})[.]",r["source_member"]).group(1)
        return int(number)*(1000 if len(number)==10 else 1)
    assert not any(a["part_id"]==b["part_id"] and abs(time_ms(a)-time_ms(b))<=120000 for a in train for b in tests)
    counts={role:dict(Counter(r["part_id"] for r in result if r["role"]==role)) for role in order}
    write(HERE/"manifest.json",result)
    write(HERE/"split-audit.json",dict(groups="Original and 30s windows; complete per-design <=120s shutter-gap recording session kept together. Historical 45 whole sessions excluded before near-duplicate check.",counts=counts,excluded=reasons,
          prior_cad_overlaps=sum(r["source_member"] in prior_cad for r in result if r["role"]=="cad"),
          model_catalog=list(CATALOG),evaluation_has_been_scored=False))
    print({k:sum(v.values()) for k,v in counts.items()})

if __name__=="__main__":main()
