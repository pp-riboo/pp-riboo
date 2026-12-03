"""Check source separation and provenance independent of any trained model."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps
from collect import HERE,R,read,save,norm,previous
from finalize import controls_overlap,sha

def signature(im):
    rgb=np.asarray(im.resize((16,16),Image.Resampling.BILINEAR),dtype=np.int16)
    gray=np.asarray(im.resize((9,8),Image.Resampling.BILINEAR).convert("L"))
    bits=np.packbits((gray[:,1:]>gray[:,:-1]).flatten())
    return int.from_bytes(bits.tobytes(),"big"),rgb

def inputs_and_labels():
    lock=read(HERE/"frozen.json")
    assert all(sha(HERE/name)==digest for name,digest in lock["files"].items())
    inputs=read(HERE/"inputs.json")
    labels=read(HERE/"labels.json")
    sources=read(HERE/"sources.json")
    credits=read(HERE/"attribution.json")
    uniques=set()
    prior_ids,prior_sha,prior_author=previous()
    assert len({r["group"] for r in labels})==len(inputs)==len({r["sha256"] for r in inputs})
    counts=Counter()
    for item,lab,src,attr in zip(inputs,labels,sources,credits,strict=True):
        assert item["id"]==lab["id"]==attr["id"]
        path=(HERE/item["image"]).resolve()
        assert path.parent==(HERE/"images").resolve() and sha(path)==item["sha256"]
        author=norm(src["artist"])
        assert author not in uniques and author not in prior_author
        uniques.add(author)
        assert str(src["id"]) not in prior_ids and not controls_overlap(src)
        if lab["source_family"]=="commons":
            assert src["original_sha1"] not in prior_sha and src["source"].startswith("https://commons.wikimedia.org/")
        else:
            assert src["license"]=="Apache-2.0" and src["frame_index"]==0 and len(src["revision"])==40
        assert src["source"]==attr["source"] and src["license_url"]==attr["license_url"]
        with Image.open(path) as raw:
            assert raw.mode=="RGB" and not raw.getexif() and not raw.info.get("icc_profile")
        if lab["label"]=="lego":
            x,y,X,Y=lab["bbox"]
            assert 0<=x<X<=1 and 0<=y<Y<=1 and abs(lab["area_fraction"]-(X-x)*(Y-y))<1e-7
        counts[lab["kind"]]+=1
    assert counts==lock["counts"]
    print("Integrity and source checks",dict(counts),flush=True)

def refs():
    paths={}
    for name in ("category_v54","category_v55"):
        for row in read(R/name/"manifest.json")["rows"]:
            path=(R/row["path"]).resolve()
            assert path.is_relative_to(R.resolve())
            paths[path,None]=True
            if row.get("crop"):paths[path,tuple(row["crop"])]=True
            if row.get("bbox"):
                with Image.open(path) as im:w,h=im.size
                paths[path,tuple(round(a*(w if j%2==0 else h)) for j,a in enumerate(row["bbox"]))]=True
    for name in ("category_v54_external","category_v55_eval","category_v55_deskcheck","category_v55_scenecheck"):
        for row in read(R/name/"inputs.json"):
            paths[(R/name/row["image"]).resolve(),None]=True
    for path in (R/"v52_photos/images").glob("*.png"):paths[path.resolve(),None]=True
    for name in ("category_v56_pairs","category_v56_controls"):
        manifest=R/name/"manifest.json"
        if manifest.exists():
            rows=read(manifest)
            for row in rows["rows"] if isinstance(rows,dict) else rows:
                for key in ("path","positive","negative"):
                    if key in row:paths[(R/row[key]).resolve(),None]=True
    return paths

def overlap():
    data=refs()
    hold=[]
    for row in read(HERE/"inputs.json"):
        with Image.open(HERE/row["image"]) as im:
            hold.append((row["id"],*signature(im)))
    nearest=[]
    for path,crop in data:
        with Image.open(path) as im:
            view=ImageOps.exif_transpose(im).convert("RGB")
            if crop:view=view.crop(crop)
            a,b=signature(view)
        for ident,ah,bh in hold:
            if (a^ah).bit_count()<=5 and np.abs(bh-b).mean()<12:
                nearest.append([ident,path.relative_to(R).as_posix()])
    internal=[]
    for i,(id1,h1,rgb1) in enumerate(hold):
        for id2,h2,rgb2 in hold[:i]:
            if (h1^h2).bit_count()<=5 and np.abs(rgb1-rgb2).mean()<12:
                internal.append([id1,id2])
    report=dict(reference_views=len(data),test_count=len(hold),near_prior=nearest,near_within=internal,
        method="dHash <= 5 bits and mean absolute 16x16 RGB difference below 12")
    save(HERE/"overlap-audit.json",report)
    print("Compared references",len(data),"overlap candidates",len(nearest),len(internal))
    assert not nearest and not internal

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--overlap",action="store_true")
    args=parser.parse_args()
    inputs_and_labels()
    if args.overlap:overlap()
