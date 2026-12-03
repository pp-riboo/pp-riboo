"""Cache public training-side photographs. Held-out pair frames never enter the cache."""
import argparse
from collections import Counter
import torch
from network import HERE,R,Extractor,cells,digest,read,read_image,write_json


def base():
    rows = []
    for r in read(R/"category_v55/manifest.json")["rows"]:
        rows.append(dict(path=r["path"], label=r["label"], kind=r["label"], group=r["group"],source=r["source"],
                         split=r["split"],boxes=r["boxes"], area=max(((b[2]-b[0])*(b[3]-b[1]) for b in r["boxes"]),default=None)))
    return rows,[]


def extra():
    rows = []
    for r in read(R/"category_v56_controls/manifest.json")["rows"]:
        assert r["kind"] in {"origami","stapler","sharpener"} and r["split"] in {"train","dev"}
        assert digest(R/r["path"])==r["sha256"]
        rows.append(dict(path=r["path"],label=r["label"],kind=r["kind"],source="control-"+r["kind"],
                         group=r["group"],split=r["split"],boxes=[],area=None))
    pairs = []
    for r in read(R/"category_v56_pairs/manifest.json")["rows"]:
        if r["split"]=="holdout":
            continue
        assert r["split"] in {"train","dev"} and r["scope"] in {"whole","region_only"}
        indices = []
        for field,box_name in (("positive","bbox"),("negative","negative_bbox")):
            assert digest(R/r[field])==r[field+"_sha256"]
            b = r[box_name]
            label = "lego" if field=="positive" else ("other" if r["scope"]=="whole" else "unknown")
            indices.append(len(rows))
            rows.append(dict(path=r[field],label=label,kind="pair-"+field,source="video-"+field,group=r["group"],
                split=r["split"],boxes=[b],area=(b[2]-b[0])*(b[3]-b[1]),pair=r["id"],scope=r["scope"]))
        pairs.append(dict(id=r["id"],group=r["group"],split=r["split"],scope=r["scope"],indices=indices))
    assert any(p["split"]=="train" for p in pairs)
    return rows,pairs


def main(part):
    rows,pairs = base() if part=="base" else extra()
    target = HERE/(part+".pt")
    if target.exists():
        raise FileExistsError(target.name)
    paths, groups = {},{}
    for r in (base()[0]+rows if part=="extra" else rows):
        p = (R/r["path"]).resolve()
        assert p.is_relative_to(R) and p.is_file()
        assert groups.setdefault(r["group"],r["split"])==r["split"],r["group"]
        assert paths.setdefault(p,r["split"])==r["split"]
    if part=="extra":
        owners={}
        for r in rows:
            r["sha256"]=digest(R/r["path"])
            assert owners.setdefault(r["sha256"],r["split"])==r["split"]
    rows_file = HERE/(part+"-rows.json")
    write_json(rows_file,dict(rows=rows,pairs=pairs))
    output = {name:[] for name in ("early","middle","valid","prior","region")}
    engine = Extractor("cuda")
    for start in range(0,len(rows),6):
        current = rows[start:start+6]
        ims = [read_image(R/r["path"]) for r in current]
        early,middle,valid,prior = engine.batch(ims)
        region = torch.stack([cells(im.size,r["boxes"]) for im,r in zip(ims,current,strict=True)])
        for key,value in zip(output,(early.half(),middle.half(),valid,prior,region),strict=True):
            output[key].append(value.cpu())
        if start%300==0:
            print(part,start,"/",len(rows),flush=True)
    tensors = {k:torch.cat(v) for k,v in output.items()}
    torch.save(dict(tensors=tensors,rows_sha=digest(rows_file)),target)
    print("Cached",len(rows),"training/development images",dict(Counter(r["split"] for r in rows)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("part",choices=("base","extra"))
    main(parser.parse_args().part)
