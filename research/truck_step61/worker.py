"""Local 31146 part check against reviewed multi-view reference photos."""
import argparse
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
R59 = HERE.parent / "truck_real_v59"
sys.path.insert(0, str(R59))
from intake import object_crop

cv2.setNumThreads(1)
KEYS = {"truck31146-step-11": 11, "truck31146-step-40": 40}
SIFT = cv2.SIFT_create(nfeatures=1400, contrastThreshold=0.016)
MATCHER = cv2.BFMatcher(cv2.NORM_L2)


def gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def describe(rgb):
    points, descriptors = SIFT.detectAndCompute(gray(rgb), None)
    return np.float32([k.pt for k in points]).reshape(-1,2), descriptors


@lru_cache(maxsize=2)
def reference_keys(step):
    count = 3 if step == 11 else 4
    with np.load(HERE/"private/site-anchors.npz", allow_pickle=False) as data:
        return tuple(k[:-5] for k in data.files if k.endswith("_site") and data[k].shape == (count, 2))


@lru_cache(maxsize=8)
def anchor(key):
    path=HERE/"private"/"site-anchors.npz"
    if not path.exists():
        raise FileNotFoundError("Local reference features are required")
    with np.load(path,allow_pickle=False) as data:
        return (data[key+"_site"],data[key+"_points"],data[key+"_descriptors"],
                tuple(int(x) for x in data[key+"_shape"]))


def register(key, target_points, target_desc, shape):
    xy,points,desc,(h,w) = anchor(key)
    if target_desc is None or len(target_desc)<4:
        return
    pairs = sorted((m for m,n in MATCHER.knnMatch(desc,target_desc,k=2) if m.distance<.74*n.distance),
                   key=lambda m:m.distance)
    seen=set()
    unique=[]
    for m in pairs:
        if m.trainIdx not in seen:
            unique.append(m)
            seen.add(m.trainIdx)
    if len(unique)<10:
        return
    src=points[[m.queryIdx for m in unique]]
    dst=target_points[[m.trainIdx for m in unique]]
    # Select local matches first. A different height plane elsewhere on the
    # vehicle must not drag a small part window away from the hood or chassis.
    delta = np.linalg.norm((src-xy.mean(axis=0))/(w,h),axis=1)
    order=np.argsort(delta)[:60]
    mat,mask=cv2.estimateAffine2D(src[order],dst[order],method=cv2.RANSAC,
                                  ransacReprojThreshold=max(2.8,max(shape)*.012),confidence=.995)
    if mat is None:
        return
    ok=mask.ravel().astype(bool)
    inside=src[order][ok]
    if len(inside)<9 or ok.mean()<.42:
        return
    singular=np.linalg.svd(mat[:,:2],compute_uv=False)
    if np.linalg.det(mat[:,:2])<=0 or singular[0]/singular[1]>2.2:
        return
    coverage=cv2.contourArea(cv2.convexHull(inside))/(h*w)
    near=np.sort(delta[order][ok])
    if coverage<.014 or near[min(3,len(near)-1)]>.27:
        return
    mapped=cv2.transform(xy[None,:,:],mat)[0]
    if mapped.min()<0 or (mapped[:,0]>=shape[1]).any() or (mapped[:,1]>=shape[0]).any():
        return
    score=len(inside)*math.sqrt(ok.mean())/(1+3*near[:4].mean())
    return score,mapped,singular.mean(),len(inside)


def window_stats(rgb,pt,r):
    y,x=np.ogrid[:rgb.shape[0],:rgb.shape[1]]
    disk=(x-pt[0])**2+(y-pt[1])**2<r*r
    if not disk.any():
        return 0.
    values=rgb[disk].astype(float)
    neutral=values.max(axis=1)-values.min(axis=1)<45
    return float(((values.mean(axis=1)>92)&neutral).mean())


def patch40(rgb,pts):
    dst=np.float32([[0,0],[89,0],[89,25],[0,25]])
    mat=cv2.getPerspectiveTransform(pts,dst)
    patch=cv2.warpPerspective(rgb,mat,(90,26)).astype(float)
    red=patch[:,:,0]-patch[:,:,1]
    red_fraction=float((red[4:-4,4:-4]>35).mean())
    # Smooth and exposed sides are both bright red. The exposed stud rings
    # produce strong repeated local intensity changes inside the colored face.
    lum=gray(patch.astype(np.uint8)).astype(np.float32)
    contrast=float(np.percentile(np.abs(lum[:,6:]-lum[:,:-6])[5:-4,4:-4],85))
    return red_fraction,contrast


def evidence(rgb,step):
    matches=[]
    # A phone's gallery resampling and JPEG can move SIFT octave boundaries.
    # Match at native size and at the typical enrollment size, sampling color
    # only on the unscaled input. The same geometry guards apply at both scales.
    for ratio in ([1.,480./max(rgb.shape[:2])] if step==11 and max(rgb.shape[:2])>550 else [1.]):
        scaled=rgb if ratio==1. else cv2.resize(rgb,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
        pts,desc=describe(scaled)
        for key in reference_keys(step):
            reg=register(key,pts,desc,scaled.shape[:2])
            if reg is None:
                continue
            score,xy,scale,inliers=reg
            xy=xy/ratio
            if step==11:
                radius=scale/ratio*min(anchor(key)[3])*.025
                values=[window_stats(rgb,p,radius) for p in xy]
            else:
                values=list(patch40(rgb,xy))
            matches.append(dict(anchor=key,score=float(score),xy=xy,values=values,inliers=inliers))
    return sorted(matches,key=lambda r:-r["score"])


def classify(step,matches):
    if not matches:
        return "uncertain","부품과 주변 차체의 위치를 맞출 수 없습니다. 해당 면을 가까이서 다시 찍어 주세요."
    vals=matches[0]["values"]
    if step==11:
        if max(vals[:2])<.28 and vals[2]>.65:
            return "missing","긴 회색 판 양옆에 설명서의 연회색 삼각 타일이 보이지 않습니다. 두 자리의 색을 확인하고 연회색 타일을 끼워 주세요."
        if min(vals[:2])>.70:
            if vals[2]<.35:
                return "misplaced","긴 회색 판 끝과 양옆 삼각 타일 사이에 빈 검은 돌기가 보입니다. 판 끝을 두 타일 사이까지 옮겨 주세요."
            if vals[2]>.75:
                return "normal","두 연회색 삼각 타일과 그 사이에 맞물린 긴 판 끝을 확인했습니다."
    else:
        red,contrast=vals
        if red>.72 and contrast>10:
            return "missing","보닛 옆면의 빨간 돌기가 드러나 있습니다. 잘못 끼운 돌기 부품이 있으면 빼고 매끄러운 빨간 1×3 타일을 끼워 주세요."
        if red>.72 and contrast<6:
            return "normal","보이는 보닛 옆면에서 빨간 덮개의 매끄러운 면을 확인했습니다."
    return "uncertain","검사할 연결 부위가 충분히 보이지 않습니다. 설명서와 같은 면을 가까이서 다시 찍어 주세요."


def inspect_crop(image,box,key):
    step=KEYS.get(key)
    if step is None:
        raise ValueError("unsupported inspection key")
    rgb=np.asarray(image.convert("RGB"))
    matches=evidence(rgb,step)
    category,reason=classify(step,matches)
    result=base(key,category,reason)
    if category!="uncertain":
        xy=matches[0]["xy"]/np.float32((image.width,image.height))
        lo=(xy.min(axis=0)-.035).clip(0,1)
        hi=(xy.max(axis=0)+.035).clip(0,1)
        extent=np.array(box[2:])-box[:2]
        pos=box[:2]+lo*extent
        size=(hi-lo)*extent
        result["bbox"]=dict(zip(("x","y","width","height"),(float(v) for v in [*pos,*size])))
    return bind_correction(result,step)


def bind_correction(result,step):
    category=result["category"]
    if category=="missing":
        result["correction"]={"slot":"wedge11" if step==11 else "hood40",
            "basis":"reviewed_site_comparison","model_key":f"truck31146-repair-{step}",
            "animation_key":"assemble","part_ids":["s11-gray-left","s11-gray-right"] if step==11 else ["s40-side-cover"]}
    elif category=="misplaced" and step==11:
        result["correction"]={"slot":"plate11","basis":"reviewed_site_comparison","model_key":"truck31146-repair-11",
                              "animation_key":"seat-long-plate","part_ids":["s11-long-plate"]}
    return result


def base(key,category,reason):
    return dict(source="model",model_version="truck-step61",model_key=key,
                category=category,reason=reason,bbox=None,correction=None,
                can_advance=False,real_photo_validated=False,scope="visible_reviewed_site")


def assist(path,key):
    with Image.open(path) as image:
        if not (HERE/"private/site-anchors.npz").is_file():
            from public_render import compare, BANK, prepare
            from PIL import ImageOps
            if not BANK.is_file():
                prepare()
            frame=ImageOps.exif_transpose(image).convert("RGB")
            frame.thumbnail((960,960))
            step=KEYS[key]
            state,box=compare(np.asarray(frame),step)
            reasons={"normal":"확인한 부위가 정상 모형과 일치합니다.",
                     "missing":"표시된 타일 자리가 누락 모형과 일치합니다.",
                     "misplaced":"긴 판이 한 칸 밀린 모형과 일치합니다.",
                     "uncertain":"해당 부위와 각도를 확인할 수 없습니다. 다시 찍어 주세요."}
            result=base(key,state,"공개 3D 기준 · "+reasons[state])
            result.update(bbox=box,reference_source="public_ldraw_render")
            return bind_correction(result,step)
        try:
            crop,box=object_crop(image)
        except ValueError:
            return base(key,"uncertain","차체를 찾지 못했습니다. 조립체를 화면 중앙에 놓고 다시 찍어 주세요.")
    return inspect_crop(crop,box,key)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("assist")
    a.add_argument("--image",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--key",choices=KEYS,required=True)
    args=p.parse_args()
    args.output.write_text(json.dumps(assist(args.image,args.key),ensure_ascii=False),encoding="utf-8")
