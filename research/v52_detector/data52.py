"""Build object-level labels from permitted train and development captures."""
from collections import defaultdict
from pathlib import Path

from runtime52 import ROOT, RESEARCH, np, cv2, read, sha, write
from common50 import bbox, Image

SOURCE = RESEARCH / "target_v50"
PHOTO_MANIFEST = RESEARCH / "v52_photos/records.json"


def scene_records(include_external=True, boxes_only=False):
    lock = read(SOURCE/"data-frozen.json")
    assert sha(SOURCE/"scenes.json") == lock["files"]["scenes.json"]
    rows = []
    for scene in read(SOURCE/"scenes.json"):
        kind=scene["kind"]
        if kind not in ("real", "synthetic_relocated", "synthetic_occluded"):
            continue
        path=SOURCE/scene["image"]
        assert sha(path)==scene["image_sha256"]
        if kind=="real":
            mp=SOURCE/scene["masks"]
            assert sha(mp)==scene["masks_sha256"]
            with np.load(mp,allow_pickle=False) as m:
                mask=m["full"]
            h,w=mask.shape
            objects=[dict(id=scene["source_sequence"],box=bbox(mask))]
        else:
            with Image.open(path) as img:
                w,h=img.size
            meta=scene["augmentation"]
            objects=[dict(id=scene["source_sequence"],box=meta["full_target_bbox"])]
            objects += [dict(id=meta["donor_identity"],box=b) for b in meta["donors"]]
        if not objects[0]["box"]:
            continue
        rows.append(dict(image=path.relative_to(RESEARCH).as_posix(),sha256=scene["image_sha256"],
                         width=w,height=h,domain=kind,split=scene["role"],objects=objects,
                         id="mb"+scene["id"],source_index=scene["source_index"],group=scene["source_sequence"],
                         exhaustive=True))
    manifest=PHOTO_MANIFEST.with_name("records-boxes.json") if boxes_only else PHOTO_MANIFEST
    if include_external and manifest.exists():
        extra=read(manifest)
        if isinstance(extra,dict):
            extra=extra["records"]
        for i, r in enumerate(extra):
            if r["split"] not in ("train","dev","selection","calibration"):
                continue
            path=(RESEARCH/r["image"]).resolve()
            assert path.is_relative_to((RESEARCH/"v52_photos").resolve()) and sha(path)==r["sha256"]
            with Image.open(path) as im:
                assert im.size==(r["width"],r["height"])
            assert all(0<=t["box"][0]<t["box"][2]<=r["width"] and 0<=t["box"][1]<t["box"][3]<=r["height"] for t in r["targets"])
            split="selection" if r["split"]=="dev" else r["split"]
            rows.append(dict(id="public"+str(i),image=r["image"],sha256=r["sha256"],width=r["width"],height=r["height"],
                             domain="real_multi_assembly",group=r["group"],split=split,objects=r["targets"],exhaustive=False))
    return rows


def read_rgb(r):
    with Image.open(RESEARCH/r["image"]) as im:
        return np.array(im.convert("RGB"))

