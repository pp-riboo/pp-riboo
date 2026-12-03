"""A frozen, external test on actual multi-piece scenes from Brickinspector."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import struct
import sys
import zlib
from PIL import Image
from brickinspector import ROOT, archive, member, read, put

PARTS=["3705","3706","3707","32523","32524","32316","32449","3713"]
RESEARCH=ROOT.parent


def sha(b):
    return hashlib.sha256(b).hexdigest()


def prepare():
    assert not (ROOT/"cross-plan.json").exists()
    expected=sha((ROOT/"frozen.json").read_bytes())
    source,z=archive()
    catalog=read(ROOT/"brickinspector-index.json")["annotations"][0]["member"]
    coco=json.loads(member(source,z.getinfo(catalog)))
    categories={r["id"]:r["name"].split("_")[0] for r in coco["categories"]}
    image_paths={PurePosixPath(r.filename).name:r.filename for r in z.infolist() if "/uncontrolled/" in r.filename}
    available=[r for r in coco["images"] if r["file_name"] in image_paths]
    chosen=sorted(available,key=lambda r:sha(("v52-external-scenes/"+r["file_name"]).encode()))[:12]
    groups=[]
    for im in chosen:
        annos=[r for r in coco["annotations"] if r["image_id"]==im["id"] and r["category_id"] in categories and min(r["bbox"][2:])>=2]
        # Keep ALL annotated items belonging to the eight galleries and a deterministic
        # sample of truly out-of-gallery items. Boxes are COCO xywh in source pixels.
        known=[r for r in annos if categories[r["category_id"]] in PARTS]
        outside=sorted((r for r in annos if categories[r["category_id"]] not in PARTS),
                       key=lambda r:sha(("v52-other/"+str(r["id"])).encode()))[:5]
        items=[dict(id=r["id"],part=categories[r["category_id"]],bbox=r["bbox"]) for r in known+outside]
        groups.append(dict(id=im["id"],w=im["width"],h=im["height"],source=image_paths[im["file_name"]],items=items))
    sys.path.insert(0,str(RESEARCH/"parts_v47"))
    import acquire as original
    original.write=lambda *_:None
    records=defaultdict(list)
    for row in original.directory():
        dom,pid,_=row["name"].split("/")
        if dom=="renders" and pid in PARTS: records[pid].append(row)
    refs=[]
    for p in PARTS:
        picked=[]
        for row in sorted(records[p],key=lambda r:sha(("v52-new-cad/"+r["name"]).encode())):
            original_capture=original.group(row)[0]
            if original_capture in picked:continue
            refs.append(dict(row,part_id=p))
            picked.append(original_capture)
            if len(picked)==6:break
        assert len(picked)==6
    prior={r["canonical_family"] for r in read(RESEARCH/"parts_v47/manifest.json")}
    assert prior.isdisjoint(PARTS)
    put("cross-plan.json",dict(frozen=expected,chosen_before_images=True,prescribed_ids=PARTS,
          rule="Uncontrolled: first twelve available images by sha256(v52-external-scenes/path basename), all in-list boxes, up to 5 out-of-list per photo by annotation ID hash; no score inspection.",
          exact_ground_truth_crop=True,prior_v47_families_excluded=True,refs=refs,scenes=groups,
          evaluation_source="https://www.tramacsoft.com/brickinspector/",cad_source="https://doi.org/10.34808/rcza-jy08"))
    print("prespecified",len(groups),"scenes",sum(len(g["items"]) for g in groups),"boxes",len(refs),"renders")


def acquire():
    assert not (ROOT/"cross-data.json").exists()
    plan=read(ROOT/"cross-plan.json")
    assert plan["frozen"]==sha((ROOT/"frozen.json").read_bytes())
    source,z=archive()
    folder=ROOT/"cross-crops"
    folder.mkdir(exist_ok=True)
    items=[]
    for scene in plan["scenes"]:
        data=member(source,z.getinfo(scene["source"]))
        im=Image.open(io.BytesIO(data)).convert("RGB")
        assert im.size==(scene["w"],scene["h"])
        for row in scene["items"]:
            x,y,w,h=row["bbox"]
            box=(max(0,int(x)),max(0,int(y)),min(im.width,int(x+w+.9999)),min(im.height,int(y+h+.9999)))
            if min(box[2]-box[0],box[3]-box[1])<=0:
                raise ValueError("invalid annotated crop")
            pic=im.crop(box)
            path=folder/f"item-{row['id']}.png"
            Image.frombytes("RGB",pic.size,pic.tobytes()).save(path)
            items.append(dict(scene=scene["id"],id=row["id"],part=row["part"],path=path.relative_to(ROOT).as_posix(),
                          sha256=sha(path.read_bytes()),source_sha256=sha(data),upright_from_published_pixels=True))
    sys.path.insert(0,str(RESEARCH/"parts_v47"))
    import acquire as old
    dest=ROOT/"cross-renders"
    dest.mkdir(exist_ok=True)

    def get(r):
        b=old.portion(r["local_offset"],30+len(r["name"].encode())+200+r["compressed"])
        assert b[:4]==b"PK\x03\x04"
        n,e=struct.unpack_from("<HH",b,26)
        payload=b[30+n+e:30+n+e+r["compressed"]]
        raw=zlib.decompress(payload,-15) if r["method"]==8 else payload
        assert len(raw)==r["uncompressed"] and zlib.crc32(raw)&0xffffffff==r["crc32"]
        im=Image.open(io.BytesIO(raw)).convert("RGB")
        path=dest/(sha(r["name"].encode())[:14]+".png")
        Image.frombytes("RGB",im.size,im.tobytes()).save(path)
        return dict(part=r["part_id"],path=path.relative_to(ROOT).as_posix(),sha256=sha(path.read_bytes()))

    old.portion(plan["refs"][0]["local_offset"],30)
    with ThreadPoolExecutor(max_workers=3) as pool:
        refs=list(pool.map(get,plan["refs"]))
    put("cross-data.json",dict(items=items,refs=refs,plan=sha((ROOT/"cross-plan.json").read_bytes())))
    print("download verified",len(items),len(refs))


def infer():
    from runtime import load_metric, Extractor, lookup, features_for, torch
    sys.path.insert(0,str(ROOT))
    from evaluate import native
    assert not (ROOT/"cross-predictions.json").exists()
    manifest=read(ROOT/"cross-data.json")
    assert manifest["plan"]==sha((ROOT/"cross-plan.json").read_bytes())
    model,gate=load_metric()
    ex=Extractor()
    refs=[features_for([dict(r,root=ROOT.name) for r in manifest["refs"] if r["part"]==key],ex).cuda() for key in PARTS]
    query=features_for([dict(r,root=ROOT.name) for r in manifest["items"]],ex).cuda()
    with torch.inference_mode():
        scores=lookup(model,query,refs)
        baseline=native(query,refs)
    rows=[dict(id=i["id"],scores=s.tolist(),baseline=b.tolist()) for i,s,b in zip(manifest["items"],scores,baseline)]
    put("cross-predictions.json",dict(data=sha((ROOT/"cross-data.json").read_bytes()),freeze=sha((ROOT/"frozen.json").read_bytes()),rows=rows))


def score():
    from runtime import policy,torch
    pred=read(ROOT/"cross-predictions.json")
    assert pred["freeze"]==sha((ROOT/"frozen.json").read_bytes()) and pred["data"]==sha((ROOT/"cross-data.json").read_bytes())
    labels={r["id"]:r["part"] for r in read(ROOT/"cross-data.json")["items"]}
    gate=read(ROOT/"frozen.json")["gate"]
    s=torch.tensor([r["scores"] for r in pred["rows"]])
    raw=torch.tensor([r["baseline"] for r in pred["rows"]])
    names=[labels[r["id"]] for r in pred["rows"]]
    t=torch.tensor([PARTS.index(p) if p in PARTS else -1 for p in names])
    k=(t>=0)
    idx,accepted=policy(s,gate)
    confusions=Counter((p,PARTS[int(i)]) for p,i in zip(names,idx) if p in PARTS and p!=PARTS[int(i)])
    correct_by_part={p:int(((t==j)&(idx==t)).sum()) for j,p in enumerate(PARTS)}
    base_by_part={p:int(((t==j)&(raw.argmax(1)==t)).sum()) for j,p in enumerate(PARTS)}
    totals={p:names.count(p) for p in PARTS}
    summary=dict(scenes=len(read(ROOT/"cross-plan.json")["scenes"]),supplied_boxes=len(t),known=int(k.sum()),other=int((~k).sum()),
                 known_baseline_nearest=int(((raw.argmax(1)==t)&k).sum()),known_learned_nearest=int(((idx==t)&k).sum()),
                 known_accepted_correct=int(((idx==t)&accepted&k).sum()),known_accepted_incorrect=int(((idx!=t)&accepted&k).sum()),
                 known_held=int((~accepted&k).sum()),unknown_false_accept=int((accepted&~k).sum()),
                 counts_by_part=totals,correct_by_part=correct_by_part,gallery_ids=PARTS,
                 known_majority_baseline=max(totals.values()),
                 macro_closed_accuracy=sum(correct_by_part[p]/totals[p] for p in PARTS)/len(PARTS),
                 macro_no_training_closed_accuracy=sum(base_by_part[p]/totals[p] for p in PARTS)/len(PARTS),
                 most_frequent_confusions=[dict(actual=a,predicted=b,count=count) for (a,b),count in confusions.most_common(8)],
                 evidence="manual box provided, real crowded scene, external test only, no in-assembly substitution labels")
    put("cross-results.json",dict(summary=summary,predictions_sha256=sha((ROOT/"cross-predictions.json").read_bytes())))
    print(json.dumps(summary))


if __name__=="__main__":
    dict(prepare=prepare,acquire=acquire,infer=infer,score=score)[sys.argv[1]]()
