"""Recover a second real view of the present brick in each previously reviewed station event."""
import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from urllib.parse import quote
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
DATA = RESEARCH / "category_v56_pairs"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def crop(image, coords):
    w, h = image.size
    x, y, X, Y = coords
    box = (round(x*w), round(y*h), round(X*w), round(Y*h))
    if not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
        raise ValueError("Region is outside the upright photograph")
    return image.crop(box)


def collect(pair, *, fixed_time=False):
    row, meta = pair
    assert row["source_id"] == meta["id"] and meta["license"].lower() == "apache-2.0"
    url = f"https://huggingface.co/datasets/{meta['source']}/resolve/{meta['revision']}/{quote(meta['camera_file'])}"
    with urlopen(Request(url, headers={"User-Agent":"LocalBrickPhotoResearch/1"}), timeout=60) as stream:
        data = stream.read(18*1024*1024+1)
    if hashlib.sha256(data).hexdigest() != meta["video_sha256"]:
        raise ValueError("Published video checksum differs")
    with Image.open(RESEARCH/row["positive"]) as source:
        size = source.size
        expected = np.asarray(crop(source.convert("RGB"), row["bbox"]).resize((64,64)), np.float32)
    # These coordinates were reviewed for privacy and never intersected the original privacy mask.
    if meta["privacy_mask"]:
        x,y,X,Y=row["bbox"]
        a,b,A,B=meta["privacy_mask"]
        assert min(X,A)<=max(x,a) or min(Y,B)<=max(y,b)
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        path = Path(td)/"video.mp4"
        path.write_bytes(data)
        cap = cv2.VideoCapture(str(path))
        try:
            offsets=(-round(meta["fps"]),) if fixed_time else (12,-12,7,-7,3,-3)
            for delta in offsets:
                ix = meta["positive_frame"] + delta
                if not 0 <= ix < meta["episode_frames"]:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,ix)
                ok, bgr = cap.read()
                if not ok:
                    continue
                image=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)).resize(size, Image.Resampling.LANCZOS)
                region=crop(image,row["bbox"])
                test=np.asarray(region.resize((64,64)),np.float32)
                diff=float(np.abs(expected-test).mean())
                if not fixed_time and not .12 <= diff <= 12:
                    continue
                ref=HERE/("fixed-references" if fixed_time else "references")/(row["id"]+".png")
                region.save(ref)
                return dict(**row,reference=ref.relative_to(RESEARCH).as_posix(),reference_frame=ix,
                            canonical_present_frame=meta["positive_frame"],difference=round(diff,4),
                            ref_sha256=hashlib.sha256(ref.read_bytes()).hexdigest())
        finally:
            cap.release()
    return {"id":row["id"],"reason":"No separate stable reference in the published time window"}


if __name__ == "__main__":
    records=read(DATA/"manifest.json")["rows"]
    credits={r["id"]:r for r in read(DATA/"attribution.json")}
    fixed=sys.argv[1:]==["--fixed-holdout"]
    if fixed:
        records=[r for r in records if r["split"]=="holdout"]
    (HERE/("fixed-references" if fixed else "references")).mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as threads:
        result=list(threads.map(lambda pair: collect(pair,fixed_time=fixed), [(r,credits[r["id"]]) for r in records]))
    (HERE/("fixed-holdout-inputs.json" if fixed else "episodes.json")).write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("Real present references",sum("reference" in r for r in result),"of",len(records))
