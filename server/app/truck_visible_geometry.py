"""Match visible 31146 instances to training-only, part-removal CAD silhouettes."""
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
AREA = ROOT / "research/guide_v40"
ASSETS = ROOT / "unity/Assets/Yaneodo/Resources/Lego"
KEYS = tuple(f"truck31146-step-{i:02}" for i in (1, 2, 3))
INSTANCES = ("truck31146-part-001", "truck31146-part-002", "truck31146-part-003")
DISPLAY_GRID = (72, 72)


@lru_cache(maxsize=1)
def identities():
    assets = json.loads((ASSETS / f"{KEYS[-1]}.json").read_text("utf-8"))
    if assets["model_key"] != KEYS[-1] or not assets["instruction_mapping_reviewed"]:
        raise ValueError("Part-to-instruction mapping is unavailable")
    parts = {r["id"]:Path(r["part_file"]).stem for r in assets["parts"]}
    if tuple(parts[x] for x in INSTANCES) != ("4304", "91988", "2445"):
        raise ValueError("The registered geometry has changed")
    return parts


def pixels(image):
    rgb = image.convert("RGB")
    rgb.thumbnail((384,384))
    return np.asarray(rgb)


@dataclass
class View:
    box: tuple
    masks: np.ndarray
    edges: np.ndarray
    edge_neighborhood: np.ndarray
    image_masks: np.ndarray
    foreground: np.ndarray


def scene(rgb):
    """Plain-background gate. An unrelated object or partial crop can force abstention."""
    data = rgb.astype(np.int16)
    border = np.concatenate((data[0],data[-1],data[:,0],data[:,-1]))
    bg = np.median(border,axis=0)
    if np.percentile(np.abs(border-bg).max(axis=1),95)>18:
        return None
    fg = np.uint8(np.abs(data-bg).max(axis=2)>30)
    count,labels,stats,_ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fg,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))
    if count<2:
        return None
    top = 1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    x,y,w,h,area = (int(n) for n in stats[top])
    ih,iw=fg.shape
    if (min(w,h)<10 or area<145 or x<2 or y<2 or x+w>iw-2 or y+h>ih-2
            or np.count_nonzero(fg & (labels!=top))>max(10,.04*area)):
        return None
    fg = (fg>0)&(labels==top)
    r,g,b = data.transpose(2,0,1)
    red = fg & (r>54) & (r>1.5*g+15) & (r>1.5*b+15)
    value = data.max(axis=2)
    neutral = fg & ~red & ((value-data.min(axis=2))<30)
    masks=np.stack((red,neutral&(value>=72),neutral&(value<72)))
    if masks.any(axis=0).sum()<.86*fg.sum():
        return None
    def grid(a):
        return cv2.resize(np.uint8(a[y:y+h,x:x+w]),DISPLAY_GRID,interpolation=cv2.INTER_NEAREST)>0
    normalized=np.stack([grid(m) for m in masks])
    texture=cv2.resize(np.uint8(value[y:y+h,x:x+w]),DISPLAY_GRID,interpolation=cv2.INTER_LINEAR)
    edges=cv2.Canny(texture,13,33)>0
    near=cv2.dilate(edges.astype(np.uint8),np.ones((3,3),np.uint8))>0
    return View((x,y,w,h),normalized,edges,near,masks,grid(fg))


@dataclass
class Reference:
    key: str
    aspect: float
    foreground: np.ndarray
    color_masks: np.ndarray
    parts: dict


@lru_cache(maxsize=1)
def references():
    """Use the rendering difference and expected color to isolate the visible part."""
    identities()
    records=json.loads((AREA/"records.json").read_text("utf-8"))["records"]
    cameras={}
    for r in records:
        if r["split"]=="train" and r["model_key"] in KEYS and r["kind"]=="missing":
            cameras.setdefault((r["model_key"],r["normal"]),[]).append(r)
    bank=[]
    for (key,path),paired in cameras.items():
        with Image.open(AREA/path) as im:
            normal=pixels(im)
        view=scene(normal)
        if view is None:
            continue
        x,y,w,h=view.box
        parts={}
        for r in paired:
            i=INSTANCES.index(r["part_id"])
            with Image.open(AREA/r["image"]) as im:
                removed=pixels(im)
            difference=(np.abs(normal.astype(np.int16)-removed).max(axis=2)>24)&view.image_masks[i]
            if difference.sum()<45:
                continue
            mask=cv2.resize(difference[y:y+h,x:x+w].astype(np.uint8),DISPLAY_GRID,
                            interpolation=cv2.INTER_NEAREST)
            interior=cv2.erode(mask,np.ones((3,3),np.uint8))>0
            detail=view.edges&interior
            if detail.sum()<8:
                continue
            parts[i]=(mask>0,interior,detail)
        if parts:
            bank.append(Reference(key,w/h,view.foreground,view.masks,parts))
    return bank


def intersection_over_union(a,b):
    return np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))


def match_parts(view,bank,model_key):
    _,_,w,h=view.box
    best={}
    for ref in bank:
        if model_key is not None and ref.key!=model_key:
            continue
        if abs(np.log(w/h/ref.aspect))>.21:
            continue
        global_fit=intersection_over_union(ref.foreground,view.foreground)
        if global_fit<.76:
            continue
        # Require agreement on the other visible colours as anchors too. A
        # shorter grey substitute can have the same aspect after crop resizing.
        # Relative to the red connector, its footprint and length will differ.
        comparable=ref.color_masks.reshape(3,-1).sum(1)>65
        anchored=True
        for i in np.nonzero(comparable)[0]:
            reference=ref.color_masks[i]
            actual=view.masks[i]
            if (intersection_over_union(reference,actual)<.60
                    or not .72<=actual.sum()/reference.sum()<=1.35):
                anchored=False
                break
        if not anchored:
            continue
        for i,(mask,interior,detail) in ref.parts.items():
            shape_fit=intersection_over_union(mask,view.masks[i])
            if shape_fit<.64:
                continue
            # A uniformly coloured rectangle is insufficient even when its outline fits.
            local_edges=view.edges & interior & view.masks[i]
            if local_edges.sum()<8:
                continue
            support=np.count_nonzero(detail&view.edge_neighborhood)/detail.sum()
            if support<.55:
                continue
            quality=.40*global_fit+.40*shape_fit+.20*support
            if quality>=.78 and (i not in best or best[i][0]<quality):
                best[i]=(quality,mask)
    return best


def find_visible_parts(image,model_key=None):
    """Return visible part hypotheses with photographic boxes; no completion/absence claims."""
    if model_key is not None and model_key not in KEYS:
        raise ValueError("Unregistered truck stage")
    rgb=pixels(image)
    view=scene(rgb)
    if view is None:
        return []
    parts=[]
    matches=match_parts(view,references(),model_key)
    x,y,w,h=view.box
    for i,(_,mask) in sorted(matches.items()):
        footprint=cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)
        original=view.image_masks[i][y:y+h,x:x+w] & (cv2.dilate(footprint,np.ones((3,3),np.uint8))>0)
        if original.sum()<45:
            continue
        yy,xx=np.nonzero(original)
        ih,iw=rgb.shape[:2]
        instance=INSTANCES[i]
        parts.append(dict(instance_id=instance,part_number=identities()[instance],basis="stage_visible_geometry",
            bbox=dict(x=float((x+xx.min())/iw),y=float((y+yy.min())/ih),width=float((xx.max()+1-xx.min())/iw),
                      height=float((yy.max()+1-yy.min())/ih))))
    return parts
