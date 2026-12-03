"""Post-freeze paired crop diagnostics on previously reported physical photographs."""
from collections import Counter
import json
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from fit import counts,load_image,write
from recognizer import HERE, IDS, RESEARCH, ShapeRecognizer, family, read
sys.path.insert(0,str(RESEARCH/"assembled_part_model57"))
from adapter import AssembledRecognizer, base, crop_box

def retained_box(image):
    rgb=np.array(image.convert("RGB"))
    h,w=rgb.shape[:2];scale=min(1,360/max(w,h))
    if scale<1:
        rgb=cv2.resize(rgb,(max(4,round(w*scale)),max(4,round(h*scale))),interpolation=cv2.INTER_AREA)
    h,w=rgb.shape[:2]
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype("float32")
    border=np.concatenate((lab[0],lab[-1],lab[:,0],lab[:,-1]))
    delta=np.linalg.norm(lab-np.median(border,axis=0),axis=2).clip(0,255).astype("uint8")
    cut,_=cv2.threshold(delta,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    mask=(delta>max(9,min(40,cut))).astype("uint8")
    n,_,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))
    if n>1:
        x,y,bw,bh,a=stats[1+np.argmax(stats[1:,4])]
        if a>=.028*mask.size and min(bw,bh)>=5:
            px=max(2,round(.05*bw));py=max(2,round(.05*bh))
            return [max(0,x-px)/w,max(0,y-py)/h,min(w,x+bw+px)/w,min(h,y+bh+py)/h]
    return [0.,0.,1.,1.]

def paper_rows():
    dataset=RESEARCH/"assembled_eval57"
    photo=read(dataset/"manifest.json")["photos"][0]
    image=load_image(dataset,photo)
    return [(dict(design=r["design_id"],path=photo["path"],instance=r["instance"]),
             crop_box(image,r["bbox_xyxy_norm"])) for r in photo["regions"]]

def loose_rows():
    result=[]
    for r in read(RESEARCH/"parts_real_v57/manifest.json"):
        if r["role"] in ("old45","additional","test"):
            result.append((dict(design=r["part_id"],path=r["root"]+"/"+r["path"]),load_image(RESEARCH/r["root"],r)))
    return result

def measure(meta,pred):
    summary=counts(meta,pred)
    summary["brick_as_plate_top1"]=sum(r["design"]=="3001" and family(p["top_design"])==1 for r,p in zip(meta,pred))
    summary["brick_as_plate_accepted"]=sum(r["design"]=="3001" and family(p["observed_design"])==1 for r,p in zip(meta,pred))
    summary["plate3020_as_3001_top1"]=sum(r["design"]=="3020" and p["top_design"]=="3001" for r,p in zip(meta,pred))
    summary["plate3020_as_3001_accepted"]=sum(r["design"]=="3020" and p["observed_design"]=="3001" for r,p in zip(meta,pred))
    summary["non3001_as_3001_accepted"]=sum(r["design"]!="3001" and p["observed_design"]=="3001" for r,p in zip(meta,pred))
    return summary

@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    new=ShapeRecognizer()
    old=AssembledRecognizer("candidate")
    result={}
    for name,rows in (("previous_two_bricks",paper_rows()),("previous_loose",loose_rows())):
        meta,photos=zip(*rows)
        oldpred=old.predict_many(photos)
        newpred=new.predict_many(photos)
        output={k:measure(meta,p) for k,p in (("v57",oldpred),("v58",newpred))}
        output["per_part"]={k:{m:measure([r for r in meta if r["design"]==k],
               [v for r,v in zip(meta,pred) if r["design"]==k]) for m,pred in (("v57",oldpred),("v58",newpred))}
               for k in sorted({r["design"] for r in meta})}
        if name=="previous_two_bricks":
            boxes=[retained_box(im) for im in photos]
            fractions=[round((x2-x1)*(y2-y1),4) for x1,y1,x2,y2 in boxes]
            recrop=new.predict_many([crop_box(im,box) for im,box in zip(photos,boxes)])
            greys=new.predict_many([im.convert("L").convert("RGB") for im in photos])
            oldsingle=base.decide(old.net(base.normalize(torch.stack([base.prep(im) for im in photos]).cuda())), IDS, old.gate)
            output.update(v57_retained_area_fractions=fractions,v58_if_given_v57_inner_rectangle=measure(meta,recrop),
                          v58_if_grayscale=measure(meta,greys),v57_single_orientation=measure(meta,oldsingle),
                          v57_top1_designs=Counter(p["top_design"] or "unknown" for p in oldpred),
                          v58_top1_designs=Counter(p["top_design"] or "unknown" for p in newpred),
                          individual=[dict(instance=r["instance"],old=o,new=n) for r,o,n in zip(meta,oldpred,newpred)])
        result[name]=output
        print(name,output["v57"],output["v58"])
    write(HERE/"diagnostics.json",result)

if __name__=="__main__":
    main()
