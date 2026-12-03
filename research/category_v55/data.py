"""Build split-safe whole-photo records and cache frozen visual features locally."""
import argparse
from collections import Counter
import hashlib

import cv2
import numpy as np
import torch

from router import HERE, R, LABELS, Encoders, digest, read, read_image, region_weights, write_json


def signature(im):
    thumb = np.asarray(im.resize((48,48)))
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    dct = cv2.dct(cv2.resize(gray,(32,32)).astype(np.float32))[:8,:8].flatten()[1:]
    return hashlib.sha256(thumb.tobytes()).hexdigest(), int.from_bytes(np.packbits(dct>np.median(dct)).tobytes(),"big")


def base_rows():
    placeholders = {
        "6c770e0726594ba606ce7eb1767b468c7e7138de068efdab7e4f370d8eb4f836",
        "be636cc07fe08ecf8f5cb644c832afc0a04827877e4d848b3e2fa197dd821520",
        "0f62a6ab149198471816cafae55be27147aa1509a08dfa23e65ddacd387e3a57",
    }
    rows = []
    for old in read(R/"category_v54/manifest.json")["rows"]:
        if old["source"] not in {"most","mad","abo","pureland","ycbv"}:
            continue
        if old["source"] == "abo" and digest(R/old["path"]) in placeholders:
            continue
        rows.append({**old, "boxes": [], "bbox": None})
    for old in read(R/"v52_photos/records-boxes.json"):
        w,h = old["width"],old["height"]
        boxes = [[b[0]/w,b[1]/h,b[2]/w,b[3]/h] for t in old["targets"] for b in [t["box"]]]
        rows.append(dict(path=old["image"], label="lego", source="v52_space", group="v52_space/"+old["group"],
                         split=old["split"], boxes=boxes, bbox=boxes[0]))
    return rows


def add_data(rows, filename, source_type):
    for entry in read(filename)["rows"]:
        box = entry.get("bbox")
        boxes = entry.get("boxes") or ([box] if box else [])
        row = {k:entry[k] for k in ("path","label","source","group","split")}
        if source_type == "pairs" and (not box or row["label"] != "lego"):
            raise ValueError("Positive training pair missing a labeled LEGO region")
        if source_type == "controls" and (box or row["label"] not in {"origami","other"}):
            raise ValueError("Invalid control")
        rows.append({**row, "bbox":box, "boxes":boxes})


def manifest():
    rows = base_rows()
    for which in ["pairs","controls"]:
        add_data(rows,R/("category_v55_"+which)/"manifest.json",which)
    selected, seen, train_hashes, owners = [], set(), [], {}
    rejects = Counter()
    for row in sorted(rows, key=lambda r:(r["split"]!="train", not bool(r["boxes"]), r["path"])):
        if row["split"] not in {"train","dev"} or row["label"] not in LABELS:
            raise ValueError("Unexpected label or split")
        path = (R/row["path"]).resolve()
        assert path.is_relative_to(R) and not path.is_relative_to(R/"category_v55_eval")
        assert owners.setdefault(row["group"],row["split"]) == row["split"],row["group"]
        for x,y,x1,y1 in row["boxes"]:
            assert 0 <= x < x1 <= 1 and 0 <= y < y1 <= 1
        pixels, phash = signature(read_image(path))
        if pixels in seen:
            rejects["identical"] += 1
            continue
        if row["split"] == "dev" and any((phash ^ s).bit_count()<=3 for s in train_hashes):
            rejects["dev_near_train"] += 1
            continue
        seen.add(pixels)
        if row["split"] == "train":
            train_hashes.append(phash)
        selected.append({**row,"pixels":pixels,"phash":format(phash,"016x")})
    counts = {s:dict(Counter(r["source"] for r in selected if r["split"]==s)) for s in ("train","dev")}
    write_json(HERE/"manifest.json",dict(rows=selected, counts=counts, removed=rejects))
    print(counts, rejects, flush=True)


def cache():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for feature extraction")
    rows = read(HERE/"manifest.json")["rows"]
    encoder = Encoders("cuda")
    features, gold, linear, tuned = [],[],[],[]
    for start in range(0,len(rows),8):
        batch = rows[start:start+8]
        images = [read_image(R/r["path"]) for r in batch]
        values = encoder.batch(images,[r["bbox"] for r in batch])
        for out, part in zip((features,gold,linear,tuned),values,strict=True):
            out.append(part.cpu().half())
        if start % 400 == 0:
            print("Encoded",start,"/",len(rows),flush=True)
    path = HERE/"features.pt"
    if path.exists():
        raise FileExistsError(path.name)
    torch.save(dict(views=torch.cat(features), gold=torch.cat(gold), linear=torch.cat(linear), tuned=torch.cat(tuned),
        positives=torch.stack([region_weights(r["boxes"]) for r in rows]), manifest_sha=digest(HERE/"manifest.json")),path)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("manifest","cache"))
    args=parser.parse_args()
    {"manifest":manifest,"cache":cache}[args.action]()
