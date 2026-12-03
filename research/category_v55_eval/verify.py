"""Verify the isolated real-photo benchmark, its credits and region metadata."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from PIL import Image, ImageOps
import numpy as np
from collect import HERE, previous, normalized, read, save


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check():
    lock=read(HERE/"frozen.json")
    assert all(sha(HERE/path)==v for path,v in lock["files"].items())
    inputs=read(HERE/"inputs.json")
    labels=read(HERE/"labels.json")
    credits=read(HERE/"attribution.json")
    sources=read(HERE/"sources.json")
    assert [r["id"] for r in inputs]==[r["id"] for r in labels]==[r["id"] for r in credits]
    assert len({r["id"] for r in inputs})==len({r["sha256"] for r in inputs})==58
    assert len({r["source_group"] for r in labels})==len({normalized(r["creator"]) for r in credits})==58
    assert dict(Counter(r["label"] for r in labels))==lock["counts"]=={"lego":20,"origami":18,"other":20}
    assert dict(Counter(r["source_family"] for r in labels))==lock["source_families"]=={"commons":49,"robot-tabletop":9}
    old_ids,old_hashes,old_authors=previous()
    reviewed_ids=set(read(HERE.parent/"category_v54_external"/"shortlist.json"))
    for item,label,credit,source in zip(inputs,labels,credits,sources,strict=True):
        assert set(item)=={"id","image","sha256"}
        path=HERE/item["image"]
        assert path.resolve().parent==(HERE/"images").resolve() and sha(path)==item["sha256"]
        with Image.open(path) as im:
            assert im.mode=="RGB" and not im.getexif() and not im.info.get("icc_profile") and max(im.size)<=560
        assert credit["source"]==source["source"] and credit["license"]==source["license"]
        assert normalized(credit["creator"]) not in old_authors
        if label["source_family"]=="commons":
            assert source["source"].startswith("https://commons.wikimedia.org/") and source["license_url"]
            assert str(source["id"]) not in old_ids and source["id"] not in reviewed_ids and source["original_sha1"] not in old_hashes
        else:
            assert source["source"].startswith("https://huggingface.co/datasets/") and re.fullmatch("[a-f0-9]{40}",source["revision"])
            assert source["frame_index"]==0 and source["license"]=="Apache-2.0"
            assert credit["license_url"]=="https://www.apache.org/licenses/LICENSE-2.0"
        if label["label"]=="lego":
            x,y,X,Y=label["bbox"]
            assert 0<=x<X<=1 and 0<=y<Y<=1 and abs((X-x)*(Y-y)-label["area_fraction"])<1e-6
            assert isinstance(label["clutter"],bool) and isinstance(label["single_target"],bool)
        else:
            assert "bbox" not in label and "area_fraction" not in label
    small=[r for r in labels if r.get("single_target") and r["clutter"] and r["area_fraction"]<.1]
    assert len(small)==lock["strict_small_under_10pct"]==9
    print("58 independent scenes, all frozen digests, decoded pixels, licenses and 20 region annotations verified.")


def signature(im):
    rgb=np.asarray(im.resize((16,16),Image.Resampling.BILINEAR),dtype=np.int16)
    gray=np.asarray(im.resize((9,8),Image.Resampling.BILINEAR).convert("L"))
    bits=np.packbits((gray[:,1:]>gray[:,:-1]).flatten())
    return int.from_bytes(bits.tobytes(),"big"),rgb


def audit():
    compared={}
    with_manifest=[("v54","category_v54"),("v55","category_v55")]
    for nick,dirname in with_manifest:
        manifest=read(HERE.parent/dirname/"manifest.json")["rows"]
        for row in manifest:
            file=(HERE.parent/row["path"]).resolve()
            assert file.is_relative_to(HERE.parent.resolve())
            compared[file,None]=True
            if row.get("crop"):
                compared[file,tuple(row["crop"])]=True
            if nick=="v55" and row.get("bbox"):
                with Image.open(file) as im:
                    w,h=im.size
                compared[file,tuple(round(z*(w if j%2==0 else h)) for j,z in enumerate(row["bbox"]))]=True
    for r in read(HERE.parent/"category_v54_external"/"inputs.json"):
        compared[(HERE.parent/"category_v54_external"/r["image"]).resolve(),None]=True
    for f in (HERE.parent/"v52_photos"/"images").glob("*"):
        if f.suffix.lower() in (".jpg",".jpeg",".png"):
            compared[f.resolve(),None]=True
    holdout=[]
    for r in read(HERE/"inputs.json"):
        with Image.open(HERE/r["image"]) as im:
            holdout.append((r["id"],*signature(im.convert("RGB"))))
    flagged=[]
    for path,crop in compared:
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im).convert("RGB")
            if crop: im=im.crop(crop)
            fingerprint,thumb=signature(im)
        for iid,bits,rgb in holdout:
            if (bits^fingerprint).bit_count()<=5 and np.abs(thumb-rgb).mean()<12:
                flagged.append(dict(id=iid,reference=path.relative_to(HERE.parent).as_posix(),crop=crop))
    in_set=[]
    for i,(iid,code,rgb) in enumerate(holdout):
        for other,code2,rgb2 in holdout[:i]:
            if (code^code2).bit_count()<=5 and np.abs(rgb-rgb2).mean()<12:
                in_set.append([iid,other])
    report=dict(cross_role_reference_images_or_regions=len(compared),holdout_images=len(holdout),
                method="64-bit directional luminance hash distance <=5 and 16x16 RGB mean absolute difference <12.",
                compared_to="v54 and v55 training/development full images and supplied bounds; previous v54/v52 Commons images",
                matches_with_prior_data=flagged,within_set_near_matches=in_set)
    save(HERE/"overlap-audit.json",report)
    print("Near-duplicate screening",len(compared),len(flagged),len(in_set))
    if flagged or in_set:
        raise ValueError("Potential overlap requires review before interpreting scores")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--overlap",action="store_true")
    options=parser.parse_args()
    check()
    if options.overlap:
        audit()
