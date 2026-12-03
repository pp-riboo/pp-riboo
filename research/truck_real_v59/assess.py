"""Test the frozen model on held-out steps and actual camera views."""
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

from vision import HERE, PRIVATE, case, digest, features, inside, load_frozen, match_patch, read, write


def enrollment(rows):
    members={}
    for row in rows:
        group=case(row)
        if group not in members or row["view"]<members[group]["view"]:
            members[group]=row
    return members


def ranked(query,gallery,model):
    ordered=list(gallery)
    g=torch.stack([gallery[key]["global_feat"] for key in ordered])
    q=query["global_feat"]
    if model is not None:
        g,q=model.image_code(g),model.image_code(q)
    scores,indices=(g@q).sort(descending=True)
    return [(ordered[i],float(s)) for i,s in zip(indices,scores)]


def retrieval(rows,model,role):
    bank=enrollment(rows)
    # Enrollment only, after the checksum of the trained weights has been checked.
    gallery={k:features(r) for k,r in bank.items()}
    detail=[]
    counts=Counter()
    for row in rows:
        group=case(row)
        if row["split"]!=role or bank[group]["id"]==row["id"]:
            continue
        ordered=ranked(features(row),gallery,model)
        step=f"s{row['step']:02d}-"
        same=[k for k,_ in ordered if k.startswith(step)]
        counts["queries"]+=1
        counts["step"]+=ordered[0][0].startswith(step)
        counts["case"]+=ordered[0][0]==group
        counts["top3_case"]+=group in [k for k,_ in ordered[:3]]
        if len(same)>1:
            counts["two_variant_queries"]+=1
            counts["two_variant_correct"]+=same[0]==group
        detail.append(dict(id=row["id"],true_case=group,nearest=ordered[:3],
                           given_step_case=same[0],alternatives_in_step=len(same)))
    return dict(counts=dict(counts),gallery_cases=len(bank),detail=detail)


def point_result(q,scores,b):
    index=int(scores.argmax())
    point=q["xy"][index]
    return dict(point=point.tolist(),in_box=bool(inside(point[None],b)[0]))


def location(rows,model):
    rule=read(HERE/"regions.json")["cases"]["s40-c1"]
    subset=sorted([r for r in rows if case(r)=="s40-c1"],key=lambda r:r["view"])
    support=subset[0]
    ref=features(support)
    base_box=rule["views"][str(support["view"])]
    results=[]
    for r in subset:
        q=features(r)
        center=[.5,.5]
        # All test annotations apart from the single declared reference are used only for scoring.
        scores=10*model.region(model.patch_code(q["patch"])).flatten()
        box=rule["views"][str(r["view"])]
        item=dict(id=r["id"],reference_free=point_result(q,scores,box),
                  center_baseline=dict(point=center,in_box=bool(inside(q["xy"].new_tensor([center]),box)[0])))
        if r["id"]!=support["id"]:
            for name,net in [("frozen_patch",None),("trained_patch",model)]:
                item[name]=point_result(q,match_patch(ref,base_box,q,net),box)
        item["review_box"]=box
        results.append(item)
    summary={}
    for name in ("center_baseline","reference_free","frozen_patch","trained_patch"):
        cases=[r[name] for r in results if name in r]
        summary[name]=dict(hits=sum(i["in_box"] for i in cases),total=len(cases))
    return dict(support=support["id"],summary=summary,detail=results)


def preview(samples,rows):
    index={r["id"]:r for r in rows}
    canvas=Image.new("RGB",(840,670),"#f2f2ee")
    for i,r in enumerate(samples["detail"]):
        im=Image.open(PRIVATE/index[r["id"]]["file"]).convert("RGB")
        im=ImageOps.contain(im,(400,240))
        w,h=im.size
        draw=ImageDraw.Draw(im)
        b=r["review_box"]
        draw.rectangle((b[0]*w,b[1]*h,b[2]*w,b[3]*h),outline="#00c593",width=3)
        for key,color in [("reference_free","#ae39fa"),("trained_patch","#ffaf19")]:
            if key in r:
                x,y=r[key]["point"]
                x,y=x*w,y*h
                draw.line((x-6,y,x+6,y),fill=color,width=3)
                draw.line((x,y-6,x,y+6),fill=color,width=3)
        x=420*(i%2);y=315*(i//2)
        canvas.paste(im,(x+(420-w)//2,y+18+(240-h)//2))
        ImageDraw.Draw(canvas).text((x+14,y+275),r["id"]+("  marked reference" if i==0 else "  held query"),fill="#333333")
    ImageDraw.Draw(canvas).text((13,632),"Green: reviewed exposed studs. Purple: no marked example. Orange: matched from marked view 1.",fill="#333333")
    canvas.save(PRIVATE/"stage40-real-test.jpg",quality=90)


@torch.inference_mode()
def main():
    rows=read(PRIVATE/"manifest.json")
    lock=read(PRIVATE/"freeze.json")
    assert digest(PRIVATE/"manifest.json")==lock["inputs"]
    assert all(digest(HERE/k)==v for k,v in lock["code"].items())
    model=load_frozen()
    assessment={}
    for role in ("dev","test"):
        assessment[role]={name:retrieval(rows,net,role) for name,net in [("foundation",None),("trained",model)]}
    assessment["location"]=location(rows,model)
    assessment["weights"]=lock["weights"]
    write(PRIVATE/"results.json",assessment)
    preview(assessment["location"],rows)
    for role in ("dev","test"):
        print(role,{name:obj["counts"] for name,obj in assessment[role].items()})
    print("location",assessment["location"]["summary"])


if __name__=="__main__":
    main()
