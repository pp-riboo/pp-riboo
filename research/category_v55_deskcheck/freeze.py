"""Qualify, de-duplicate and freeze the positive-only tabletop challenge."""
from collections import Counter
from itertools import pairwise
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from acquire import HERE, R, base


# Visually identified contexts, one representative per repeated arrangement
# where possible. The evaluation model was already frozen. No inference is
# used in qualification. Printed IDs, hands/faces and uncertain pixels omitted.
CONTEXT={1021:"plug on wooden desk",1023:"roll of tape",1024:"wrapped pastry",
         1025:"phone packaging and cable",1028:"remote control, glasses and cables",
         1029:"nuts and cable",1030:"wooden ornament",1032:"snowman and spoon",
         1033:"power adapter and cable",1044:"decorative magnet",1045:"radiator valve",
         1046:"spoon on placemat",1047:"power adapter and cable",1048:"figurine and glass ornament",
         1065:"coloured counters",1066:"coloured counters, green background",1068:"product packaging",
         1069:"computer keyboard",1071:"keyboard and small container",1073:"desk pointing device",
         1074:"electrical appliance",1075:"spoon and keyboard",1078:"chocolate packaging",
         1079:"phone packaging and textile toys",1084:"marker and counters"}


def phash(image):
    grey=np.asarray(image.convert("L").resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
    coeff=cv2.dct(grey)[:8,:8].flatten()[1:]
    return int.from_bytes(np.packbits(coeff>np.median(coeff)).tobytes(),"big")


def signature_views(image,box):
    x,y,X,Y=box
    w,h=image.size
    for pad in (0,.10,.25,.45):
        dx,dy=(X-x)*pad,(Y-y)*pad
        boundaries=tuple(round(n) for n in (max(0,x-dx)*w,max(0,y-dy)*h,min(1,X+dx)*w,min(1,Y+dy)*h))
        crop=image.crop(boundaries)
        for orientation in (None,Image.Transpose.ROTATE_90,Image.Transpose.ROTATE_180,
                            Image.Transpose.ROTATE_270,Image.Transpose.FLIP_LEFT_RIGHT):
            yield phash(crop if orientation is None else crop.transpose(orientation))


def union_area(boxes):
    total=0
    xs=sorted({x for a,_,c,_ in boxes for x in (a,c)})
    for a,c in pairwise(xs):
        ys=sorted((b,d) for left,b,right,d in boxes if left<c and right>a)
        end=0
        for b,d in ys:
            total+=(c-a)*max(0,d-max(b,end))
            end=max(end,d)
    return total


def features(image):
    grey=np.asarray(image.convert("L"))
    k,d=cv2.ORB_create(nfeatures=400,fastThreshold=16).detectAndCompute(grey,None)
    return np.array([p.pt for p in k],dtype=np.float32),d,grey.shape


def matching(a,b):
    if a[1] is None or b[1] is None or min(len(a[1]),len(b[1]))<18: return None
    candidates=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(a[1],b[1],k=2)
    pairs=[m for (m,n) in candidates if m.distance < .72*n.distance]
    if len(pairs)<18: return None
    p=np.array([a[0][m.queryIdx] for m in pairs]);q=np.array([b[0][m.trainIdx] for m in pairs])
    _,mask=cv2.findHomography(p,q,cv2.RANSAC,4)
    if mask is None: return None
    accepted=mask.ravel().astype(bool)
    nin=int(accepted.sum())
    if nin<18 or nin/len(pairs)<.55: return None
    area=float(cv2.contourArea(cv2.convexHull(p[accepted]))/np.prod(a[2]))
    if area<.06: return None
    return dict(inliers=nin,coverage=round(area,4))


def main():
    if (HERE/"frozen.json").is_file(): raise SystemExit("Already frozen")
    allrows=[base.read(p) for p in sorted((HERE/"staging").glob("*.json"))]
    assert len(allrows)==len(base.read(HERE/"selection.json")["rows"])+len(base.read(HERE/"additional-selection.json")["rows"])
    old=base.read(R/"category_v54/manifest.json")["rows"]
    catalogue=[r for r in old if r["source"]=="most"]
    part_hashes=[]
    for row in catalogue:
        with Image.open(R/row["path"]) as im:
            part_hashes.append(phash(im))
    curr=base.read(R/"category_v55_pairs/manifest.json")["rows"]
    scene_features={}
    for row in curr:
        if row["source"]!="most_household": continue
        with Image.open(R/row["path"]) as im: scene_features[row["id"]]=features(im)
    previous=[r["source_sha256"] for r in base.read(R/"real_v51_data/sample.json")["rows"]]
    previous_phashes={r["phash"] for r in curr}
    known_source_days=set(base.read(HERE/"additional-selection.json")["prior_catalogue_days"])
    rows=[]; audit={}
    for r in allrows:
        if int(r["id"]) not in CONTEXT or "excluded" in r: continue
        assert r["source_sha256"] not in previous
        day=r["group"].split("/")[-1]
        capture=r.get("public_capture_date_if_available")
        assert day not in known_source_days
        if capture not in (None,day): continue
        box=r["bbox"];area=(box[2]-box[0])*(box[3]-box[1])
        if not 0<area<=.10: continue
        path=R/r["path"]
        with Image.open(path) as image:
            assert not image.info and not image.getexif()
            s=phash(image);roi_hashes=[h for b in r["boxes"] for h in signature_views(image,b)]
            crop_min=min((h^j).bit_count() for h in roi_hashes for j in part_hashes)
            sim=features(image)
        scene_dist=min((s^int(v,16)).bit_count() for v in previous_phashes)
        hits={key:value for key,feat in scene_features.items() if (value:=matching(sim,feat))}
        meta=dict(catalogue_crop_min_distance=crop_min,nearest_training_scene_phash=scene_dist,training_scene_orb_matches=hits)
        audit[r["id"]]=meta
        if min(crop_min,scene_dist)<=3 or hits: continue
        previous_phashes.add(f"{s:016x}")
        rows.append(r)
    images=[];labels=[]
    for r in sorted(rows,key=lambda v:base.order(v["member"])):
        path=R/r["path"]
        i=r["id"];ident="desk-"+i; box=r["bbox"]
        images.append(dict(id=ident,image=path.relative_to(HERE).as_posix(),sha256=r["sha256"]))
        labels.append(dict(id=ident,label="lego",source_group=r["group"],bbox=box,boxes=r["boxes"],
                           area_fraction=(box[2]-box[0])*(box[3]-box[1]),box_union_fraction=union_area(r["boxes"]),
                           single_target=len(r["boxes"])==1,clutter=True,context=CONTEXT[int(i)],
                           source_sha256=r["source_sha256"],annotation_sha256=r["annotation_sha256"]))
    assert images
    base.write(HERE/"inputs.json",images);base.write(HERE/"labels.json",labels)
    base.write(HERE/"qualification.json",dict(acquired=len(allrows),reviewed_candidates=len(CONTEXT),kept=len(images),
              nearest_reference_checks=audit,legacy_catalogue_crops=len(part_hashes),prior_tabletop_frames=len(scene_features),
              surviving_member_ids=[r["id"] for r in rows],other_rejection="No distinct household object, privacy concerns, ambiguous crop, or repeated setup. Original IMG photos mainly feature bare tabletops and towels."))
    # Only freshly generated staging pixels and contact sheets belonging to this check.
    kept={r["id"] for r in rows}
    for r in allrows:
        i=r["id"]
        assert i.isdecimal() and len(i)==4
        if i not in kept: (HERE/"photos"/(i+".png")).unlink(missing_ok=True)
    for p in (HERE/"staging").rglob("review-[0-9][0-9].jpg"):
        assert p.resolve().is_relative_to((HERE/"staging").resolve())
        p.unlink()
    base.sheets(sorted(rows,key=lambda r:r["id"]))
    names=["selection.json","additional-selection.json","qualification.json","inputs.json","labels.json","freeze.py"]
    base.write(HERE/"frozen.json",dict(model_lock=base.sha((R/"category_v55/frozen.json").read_bytes()),
               files={n:base.sha((HERE/n).read_bytes()) for n in names},retained=len(images),predictions_seen=False))
    print("FROZEN",len(images),"single",sum(r["single_target"] for r in labels),
          "days",dict(Counter(r["source_group"] for r in labels)),"cropped hash/scene exclusions",len(audit)-len(images))


if __name__=="__main__":
    main()
