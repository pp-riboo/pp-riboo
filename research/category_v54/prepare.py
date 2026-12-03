"""Build a train/development manifest from the published training-side partitions."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
R = HERE.parent
SEED = 5411
LABELS = ["origami","lego","other"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def order(value):
    return hashlib.sha256(f"{SEED}|{value}".encode()).hexdigest()


def main():
    output = HERE/"manifest.json"
    if output.exists():
        raise FileExistsError("Keep existing manifest")
    rows = []
    def add(path, label, source, group, split, crop=None):
        path = (R/path).resolve()
        rows.append(dict(path=path.relative_to(R).as_posix(), label=label, source=source,
                         group=source+"/"+str(group), split=split, crop=crop))
    # The prior origami split is by public design ID, not image.
    for role, split, limit in [("fit","train",1150),("development","dev",155)]:
        records = [r for r in read(R/"vision_finetune/results/origami/split.json") if r["role"]==role]
        for row in sorted(records,key=lambda v:order(v["path"]))[:limit]:
            add(Path("domain_expansion/origami/extracted")/row["path"],"origami","structural",
                row["model_id"],split)
    for row in read(R/"results/progress-baseline/split.json")["records"]:
        if row["split"] in ("train","val") and row["step"]>1:
            add(row["path"],"origami","pureland",row["sequence"],"dev" if row["split"]=="val" else "train")
    for row in read(R/"parts_v47/manifest.json"):
        if row["domain"]=="photo" and row["split"] in ("train","dev"):
            add(Path("parts_v47")/row["path"],"lego","most",row["canonical_family"],row["split"])
    # Vary context; project the annotated MobileBrick object to a wider crop.
    grouped = defaultdict(list)
    for row in read(R/"alignment_v24/source/real-records.json"):
        grouped[row["sequence"]].append(row)
    for group, frames in grouped.items():
        for row in sorted(frames,key=lambda v:order(v["path"]))[:4]:
            with Image.open(R/row["mask"]) as mask:
                box = mask.convert("L").getbbox()
                if box is None:
                    continue
                w,h = mask.size
            x,y,X,Y = box
            dx,dy=(X-x)*.23,(Y-y)*.23
            add(row["path"],"lego","mobilebrick",group,row["split"],
                [max(0,int(x-dx)),max(0,int(y-dy)),min(w,int(X+dx)),min(h,int(Y+dy))])
    # Whole assembled toys. Keep all images of a given model in one partition;
    # use only the earlier fit portion, never old evaluation photos.
    mad = read(R/"domain_expansion/results/lego/split.json")
    for i, group in enumerate(sorted(mad,key=order)):
        for path in sorted(mad[group]["fit"],key=order)[:22]:
            add(path,"lego","mad",group,"dev" if i<2 else "train")
    for row in read(HERE/"abo/manifest.json")["records"]:
        add(Path("category_v54")/row["path"],"other","abo",row["product_type"],row["split"])
    for role in ("train","dev"):
        image_records = {}
        for line in (R/f"sources_v49/ycbv-{role}.jsonl").read_text().splitlines():
            row = json.loads(line)
            image_records[row["image"]] = row
        for path,row in image_records.items():
            add(Path("sources_v49/ycbv_scene_subset")/path,"other","ycbv",row["scene"],role)

    # Skip exact duplicates and visually near-identical images across partitions.
    # Preference is given to training; dropped dev copies are never reassigned.
    selected, pixel_hashes, train_signatures, owners = [],set(),[],{}
    rejects = Counter()
    for row in sorted(rows,key=lambda v:(v["split"]!="train",order(v["path"]))):
        assert owners.setdefault(row["group"],row["split"]) == row["split"]
        with Image.open(R/row["path"]) as image:
            image=ImageOps.exif_transpose(image).convert("RGB")
            if row["crop"] is not None:
                image=image.crop(row["crop"])
            thumb=image.resize((48,48))
        encoded = np.asarray(thumb)
        pixel=hashlib.sha256(encoded.tobytes()).hexdigest()
        if pixel in pixel_hashes:
            rejects["identical"]+=1
            continue
        small=cv2.resize(cv2.cvtColor(encoded,cv2.COLOR_RGB2GRAY),(32,32)).astype(np.float32)
        low=cv2.dct(small)[:8,:8].flatten()[1:]
        signature=int.from_bytes(np.packbits(low>np.median(low)).tobytes(),"big")
        if row["split"]=="dev" and any((s^signature).bit_count()<=3 for s in train_signatures):
            rejects["development_near_train"]+=1
            continue
        if row["split"]=="train":
            train_signatures.append(signature)
        pixel_hashes.add(pixel)
        selected.append(row)
    counts = {role:dict(Counter(r["label"] for r in selected if r["split"]==role)) for role in ["train","dev"]}
    assert all(set(v)==set(LABELS) for v in counts.values())
    output.write_text(json.dumps(dict(counts=counts,removed=rejects,rows=selected),ensure_ascii=False),encoding="utf-8")
    print(counts,dict(rejects))


if __name__ == "__main__":
    main()
