"""Locked geometry evidence diagnostic; no updates to models or acceptance settings."""
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT/"server"),str(ROOT/"research/guide_v40")]
from app.truck_step_geometry import AREA, attach_correction, find_visible_parts
from app.truck_visible_geometry import KEYS, INSTANCES, ASSETS
from infer import assist


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def jpeg(image):
    encoded=BytesIO()
    image.convert("RGB").save(encoded,"JPEG",quality=92)
    encoded.seek(0)
    with Image.open(encoded) as im:
        return im.convert("RGB")


def mesh(part):
    vertices=np.asarray(part["vertices"]).reshape(-1,3)
    faces=np.asarray(part["triangles"]).reshape(-1,3)
    return vertices[faces]


def substitution_frames():
    # Real CAD meshes with the wrong plate recoloured grey and attached at the
    # same end. A matched correct frame uses identical camera, framing and light.
    truck=read(ASSETS/"truck31146-step-03.json")["parts"]
    base,plate,alternative=map(mesh,truck)
    car=read(ASSETS/"car-step-21.json")["parts"]
    short=mesh(next(p for p in car if p["part_file"]=="3795.dat"))
    rgb=np.array([truck[0]["base_color"],truck[1]["base_color"]])*255
    for yaw in range(15,360,45):
        for pitch in (-30,35):
            a,e=np.radians([yaw,pitch])
            view=np.array([np.cos(e)*np.cos(a),np.sin(e),np.cos(e)*np.sin(a)])
            right=np.cross([0,1,0],view)
            right/=np.linalg.norm(right)
            basis=np.stack([right,-np.cross(view,right),view],axis=1)
            extent=np.concatenate([base,plate]).reshape(-1,3)@basis
            center=(extent.min(0)+extent.max(0))/2
            scale=170/max(np.ptp(extent,axis=0)[:2])
            for part_id,material in (("91988",plate),("2445",alternative),("3795",short)):
                placed=material.copy()
                placed+=plate.min((0,1))-placed.min((0,1))
                poly=np.concatenate([base,placed])
                base_colors=np.repeat(rgb,[len(base),len(placed)],axis=0)
                q=poly@basis-center
                normal=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
                normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-12)
                colors=np.uint8(base_colors*(.60+.38*np.abs(normal@np.array([.28,-.45,.84])))[:,None])
                # Sorting both-sided CAD triangles gives an independent raster
                # diagnostic, rather than a second copy of the Unity renders.
                canvas=np.full((448,448,3),[235,241,245],np.uint8)
                xy=np.rint(2*(q[:,:,:2]*scale+112)).astype(np.int32)
                for j in np.argsort(q[:,:,2].mean(1)):
                    cv2.fillConvexPoly(canvas,xy[j],colors[j].tolist(),lineType=cv2.LINE_AA)
                im=Image.fromarray(cv2.resize(canvas,(224,224),interpolation=cv2.INTER_AREA))
                yield yaw,pitch,part_id,jpeg(im)


def check():
    output=HERE/"independent-render-check.json"
    if output.exists():
        raise FileExistsError("Recorded evidence diagnostics are immutable")
    lock=read(HERE/"frozen.json")
    for rel,expected in lock["files"].items():
        assert digest(ROOT/rel)==expected
    predictions=[]
    counts=defaultdict(Counter)
    records=[r for r in read(AREA/"records.json")["records"] if r["model_key"] in KEYS and r["split"]=="test"]
    for row in records:
        with Image.open(AREA/row["image"]) as im:
            photo=jpeg(im)
        key=row["model_key"]
        result=attach_correction(assist(photo,key),photo)
        observed=[r["instance_id"] for r in result["visible_parts"]]
        unknown=[r["instance_id"] for r in find_visible_parts(photo)]
        absent=[row["part_id"]] if row["kind"]=="missing" else []
        c=counts[key]
        c["test_photos"]+=1
        c["incorrectly_reported_absent_instance_as_visible"]+=len(set(absent)&set(observed))
        c["unknown_stage_reported_removed_instance"]+=len(set(absent)&set(unknown))
        if row["kind"]=="normal":
            c["normal"]+=1
            c["normal_with_visible_part"]+=int(bool(observed))
            c["normal_unknown_stage_with_part"]+=int(bool(unknown))
            c["normal_unknown_stage_later_part"]+=len(set(unknown)-set(INSTANCES[:KEYS.index(key)+1]))
            for instance in observed:
                c["normal_visible_"+instance[-3:]]+=1
        if result["correction"]:
            c["specific_missing_correct" if row["kind"]=="missing" and row["part_id"]==INSTANCES[1] else "specific_missing_wrong"]+=1
        predictions.append(dict(id=row["id"],input_kind=row["kind"],parent_category=result["category"],
            visible=observed,without_selected_step=unknown,confirmed_missing=bool(result["correction"])))
    wrong=defaultdict(Counter)
    for yaw,pitch,actual,im in substitution_frames():
        result=attach_correction(assist(im,KEYS[1]),im)
        ids=[r["part_number"] for r in result["visible_parts"]]
        unknown=[r["part_number"] for r in find_visible_parts(im)]
        c=wrong[actual]
        c["frames"]+=1
        c["normal_CNN"]+=int(result["category"]=="normal")
        c["identified_expected_plate"]+=int("91988" in ids)
        c["unknown_stage_identified_expected_plate"]+=int("91988" in unknown)
        c["specific_missing"]+=bool(result["correction"])
    external=ROOT/"research/category_v56_eval"
    paths={r["id"]:r["image"] for r in read(external/"inputs.json")}
    controls=Counter()
    for row in read(external/"labels.json"):
        if row["label"]=="lego":
            continue
        with Image.open(external/paths[row["id"]]) as im:
            outputs=find_visible_parts(im)
        controls["photos"]+=1
        controls["any_truck_part"]+=bool(outputs)
    summary=dict(source_sha256={p.name:digest(p) for p in [ROOT/"server/app/truck_visible_geometry.py",
        ROOT/"server/app/truck_step_geometry.py",Path(__file__),AREA/"records.json"]},
        split="pre-existing v40 test cameras; all reference geometry uses train camera pairs only",
        known_step=dict(counts),alternate_renderer_same_colour_substitutions=dict(wrong),nonlego_public_photos=controls,
        physical_31146_accuracy_measured=False,rows=predictions)
    output.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:summary[k] for k in ("known_step","alternate_renderer_same_colour_substitutions","nonlego_public_photos")},indent=2))


if __name__=="__main__":
    check()
