"""Read only named 31146 images from an explicitly supplied ZIP; keep local RGB object crops."""
import argparse
from collections import Counter
from io import BytesIO
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

import cv2
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
PRIVATE = HERE/"private"
NAME = re.compile(r"wrong_(\d+)(?:\((\d+)\))?-(\d+)\.png", re.I)
DEV = {13, 14, 30}
TEST = {17, 18, 19, 40, 41, 42}


def object_crop(source):
    image = ImageOps.exif_transpose(source).convert("RGB")
    w, h = image.size
    scale = 480/max(w,h)
    frame = np.asarray(image.resize((round(w*scale),round(h*scale))))
    sh, sw = frame.shape[:2]
    # Ignore the far edge of the table and instruction leaflet in this capture setup.
    hsv = cv2.cvtColor(frame,cv2.COLOR_RGB2HSV)
    mask = (hsv[:,:,2] < 118) | ((hsv[:,:,1] > 85) & (hsv[:,:,2] < 215))
    mask[:int(.265*sh)] = False
    mask[int(.84*sh):] = False
    closed = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    count,_,stats,centers = cv2.connectedComponentsWithStats(closed)
    eligible = [i for i in range(1,count) if abs(centers[i,0]/sw-.5)<.44
                and .32<centers[i,1]/sh<.78 and stats[i,4]>.003*sw*sh]
    if not eligible:
        raise ValueError("Truck crop unavailable; supply a closer photo")
    x,y,bw,bh,_ = stats[max(eligible,key=lambda i:stats[i,4])]
    box = [max(0,(x-.09*bw)/sw),max(0,(y-.12*bh)/sh),min(1,(x+1.09*bw)/sw),min(1,(y+1.12*bh)/sh)]
    crop = image.crop(tuple(round(e*s) for e,s in zip(box,(w,h,w,h))))
    crop.thumbnail((720,720), Image.Resampling.LANCZOS)
    return Image.frombytes("RGB",crop.size,crop.tobytes()), box


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    args=p.parse_args()
    folder=PRIVATE/"photos"
    folder.mkdir(exist_ok=True,parents=True)
    rows=[]
    seen=set()
    with zipfile.ZipFile(args.archive) as z:
        for member in z.infolist():
            path=PurePosixPath(member.filename.replace(chr(92),"/"))
            match=NAME.fullmatch(path.name)
            if not match or member.is_dir() or any(s.startswith((".", "__")) for s in path.parts):
                continue
            if member.file_size>35_000_000 or len(rows)>=1000:
                raise ValueError("Unexpected archive dimensions")
            step,case,view=map(int,(match[1],match[2] or 1,match[3]))
            key=f"s{step:02d}-c{case}-v{view}"
            if key in seen:
                raise ValueError("Repeated capture ID")
            seen.add(key)
            with Image.open(BytesIO(z.read(member))) as original:
                crop,box=object_crop(original)
            out=folder/(key+".png")
            crop.save(out)
            rows.append(dict(id=key,step=step,case=case,view=view,
                split="test" if step in TEST else "dev" if step in DEV else "train",
                file=out.relative_to(PRIVATE).as_posix(),box=box,
                sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
    if not rows:
        raise ValueError("No matching image entries")
    rows.sort(key=lambda r:(r["step"],r["case"],r["view"]))
    if len({r["sha256"] for r in rows})!=len(rows):
        raise ValueError("Duplicate image content; group before splitting")
    (PRIVATE/"manifest.json").write_text(json.dumps(rows,indent=2),encoding="utf8")
    print("photos",len(rows),"steps",len({r["step"] for r in rows}),"cases",len({(r["step"],r["case"]) for r in rows}),dict(Counter(r["split"] for r in rows)))


if __name__=="__main__":
    main()
