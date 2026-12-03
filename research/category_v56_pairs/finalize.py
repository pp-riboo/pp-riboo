"""Freeze manually checked event pairs. No scoring, fitted thresholds or simulation."""
from collections import Counter
import hashlib
from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image,ImageDraw
from acquire import HERE,R,STAGE,read,save

SPLITS={7:"train",8:"dev",11:"train",22:"train",28:"dev",35:"holdout",37:"train"}
REJECT={"s007c0e018":"similar placement within same lab", "s008c0e030":"packaging sticker",
        "s028c0e017":"repeated start location within same camera",
        **{f"s035c1e{i:03d}":"parked robot partly covers original footprint in final view" for i in (8,14,26,32)}}
OVERRIDE={"s028c0e012":[415,116,482,158]}

def sha(data):return hashlib.sha256(data).hexdigest()
def camera_shift(a,b):
    a,b=[cv2.cvtColor(np.asarray(i),cv2.COLOR_RGB2GRAY) for i in (a,b)]
    corners=cv2.goodFeaturesToTrack(a,maxCorners=450,qualityLevel=.012,minDistance=8)
    pts,ok,err=cv2.calcOpticalFlowPyrLK(a,b,corners,None)
    src=corners.reshape(-1,2)[ok.flatten()==1];dst=pts.reshape(-1,2)[ok.flatten()==1]
    transform,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.0)
    assert transform is not None and int(inliers.sum())>=14
    static=inliers.flatten().astype(bool)
    shift=np.linalg.norm(dst[static]-src[static],axis=1)
    return dict(inlier_features=int(static.sum()),median_static_shift_pixels=round(float(np.median(shift)),3))

def main():
    frozen=HERE/"manifest.json"
    if frozen.exists():raise FileExistsError("already frozen")
    dest=HERE/"photos";dest.mkdir(exist_ok=True)
    sources=[];rows=[];registration_exclusions={}
    used=set()
    for entry in read(STAGE/"annotations.json"):
        code=entry["code"]
        if code in REJECT:continue
        source=read(STAGE/(code+".json"));scene=entry["scene"];role=SPLITS[scene];scope=entry["scope"]
        pos,neg=[Image.open(STAGE/f"{code}-{entry[k]}.png").convert("RGB") for k in ("pos","neg")]
        # The glass window looks toward the exterior in this single held-out
        # camera. A fixed source-level rectangle hides the street on both frames.
        mask=None
        if scene==35:
            mask=[.70,0.,1.,.22]
            for im in (pos,neg):
                ImageDraw.Draw(im).rectangle((int(.70*im.width),0,im.width,int(.22*im.height)),fill=(48,48,48))
        px=OVERRIDE.get(code,entry["pixel_box"])
        box=[round(float(v)/dim,8) for v,dim in zip(px,[pos.width,pos.height]*2)]
        event="pair-"+sha(code.encode())[:10];group="station-"+sha(source["name"].split("/")[0].lower().encode())[:8]
        rec=dict(id=event,group=group,split=role,scope=scope,bbox=box,negative_bbox=box,
                 positive_target_count="one_unobstructed_selected_target",source_id=event,registered=True)
        rec["fixed_camera_check"]=camera_shift(pos,neg)
        if rec["fixed_camera_check"]["median_static_shift_pixels"]>1.5:
            registration_exclusions[event]=rec["fixed_camera_check"]
            for suffix in ("-a.png","-b.png"):
                (dest/(event+suffix)).unlink(missing_ok=True)
            continue
        for im,key in ((pos,"positive"),(neg,"negative")):
            output=dest/(event+("-a.png" if key=="positive" else "-b.png"))
            clean=Image.frombytes("RGB",im.size,im.tobytes());clean.save(output,optimize=False)
            pixel=sha(clean.tobytes()); assert pixel not in used;used.add(pixel)
            rec[key]=output.relative_to(R).as_posix();rec[key+"_sha256"]=sha(output.read_bytes())
        sources.append(dict(id=event,source=source["name"],license=source["license"],revision=source["revision"],camera_file=source["camera_file"],
            url=BASE_URL+source["name"]+"/tree/"+source["revision"],video_sha256=source["video_sha256"],
            episode_frames=source["length"],fps=source["fps"],positive_frame=source["frames"][entry["pos"]],
            negative_frame=source["frames"][entry["neg"]],task=json.loads(source["task"].splitlines()[0]).get("task","") if source.get("task") else "",
            privacy_mask=mask,reviewed_record=code))
        rows.append(rec)
    rows.sort(key=lambda r:r["id"])
    counts=Counter((r["split"],r["scope"]) for r in rows)
    save(HERE/"attribution.json",sources)
    save(HERE/"manifest.json",dict(rows=rows,registration_exclusions=registration_exclusions,counts={role:{scope:counts[role,scope] for scope in ("whole","region_only")} for role in ("train","dev","holdout")}))
    save(HERE/"frozen.json",dict(files={n:sha((HERE/n).read_bytes()) for n in ("manifest.json","attribution.json","annotate.py","finalize.py")},
        groups={role:sorted({r["group"] for r in rows if r["split"]==role}) for role in ("train","dev","holdout")},model_scores_used=False))
    print("frozen",dict(counts),flush=True)

BASE_URL="https://huggingface.co/datasets/"
if __name__=="__main__":main()
