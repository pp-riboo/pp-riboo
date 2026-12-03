"""Score two frozen models on the same real photographs, without training or tuning."""
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from model import HERE,ROOT,OLD,prior,read,write,sha,Segment,Features
from train import dataset,predict,metrics,locations

@torch.inference_mode()
def main():
    lock=read(HERE/"frozen.json")
    assert all(sha(HERE/p)==digest for p,digest in lock["files"].items())
    v29=read(OLD/"results/frozen.json")
    arm=v29["selected_arm"]
    ck=OLD/"results"/(arm+".pt")
    assert arm=="multi" and sha(ck)==v29["checkpoints"][arm]
    prev=prior.Net().cuda().eval()
    weight=torch.load(ck,map_location="cpu",weights_only=True)
    prev.load_state_dict(weight["state"])
    net=Segment().cuda().eval()
    selected=torch.load(HERE/"model.pt",map_location="cpu",weights_only=True)
    net.load_state_dict(selected["state"])
    features=Features()
    held=dataset("test",features)
    oldrows={r["image"]:r for r in read(OLD/"results"/(arm+"-predictions.json"))}
    s,m=predict(net,held["x"])
    _,m0=predict(prev,held["x"][:,:20])
    y=held["y"].cpu().numpy().astype(bool)
    target=held["m"].cpu().numpy()[:,0]
    s0=np.asarray([oldrows[r["image"]]["score"] for r in held["rows"]])
    t0,t=weight["threshold"],selected["threshold"]
    def stats(ix):
        return dict(v29=metrics(y[ix],s0[ix],t0),v57=metrics(y[ix],s[ix],t),
             v29_location=locations(m0[ix],target[ix],y[ix],s0[ix],t0),v57_location=locations(m[ix],target[ix],y[ix],s[ix],t))
    classes=[r["category"] for r in held["rows"]]
    report=dict(held_MAD=stats(np.arange(len(classes))),per_category={k:stats(np.where(np.array(classes)==k)[0]) for k in sorted(set(classes))})
    pred=[]
    for i,r in enumerate(held["rows"]):
        yy,xx=np.unravel_index(m[i].argmax(),m[i].shape)
        x0,y0,x1,y1=held["boxes"][i]
        x,ypos=(x0+(xx+.5)*(x1-x0)/40)/320,(y0+(yy+.5)*(y1-y0)/40)/320
        pred.append(dict(image=r["image"],sha256=r["sha256"],category=r["category"],label=r["label"],mask=r["mask"],
                    v29_warning=bool(s0[i]>=t0),v57_warning=bool(s[i]>=t),v57_score=float(s[i]),v29_score=float(s0[i]),
                    point=[x,ypos],peak_hits=bool(target[i,yy,xx]) if r["label"] else None))
    print("Historical real test",report,flush=True)
    write(HERE/"held-predictions.json",pred)
    # Different camera and object sizes: canonical reference only, no camera pose,
    # test photos or defective-state templates in reference bank or threshold calibration.
    pixie=read(HERE/"external-manifest.json"); external=[]
    canonical=ROOT/"research/external_v18/renders"
    for name in sorted({r["model"] for r in pixie}):
        refs=sorted((canonical/name).glob("*.png"))[::3]
        assert len(refs)==24
        control=torch.stack([features.input(p,[r for r in refs if r!=p])[0][:20] for p in refs]).cuda()
        raw,_=predict(prev,control)
        center=np.median(raw)
        scale=max(.25,(np.quantile(raw,.75)-np.quantile(raw,.25))/1.349)
        for r in (r for r in pixie if r["model"]==name):
            path=HERE/r["path"]
            assert sha(path)==r["sha256"]
            x,box=features.input(path,refs)
            a,_=predict(net,x[None].cuda())
            b,_=predict(prev,x[None,:20].cuda())
            prev_score=float((b[0]-center)/scale)
            external.append(dict(image=r["path"],sha256=r["sha256"],work=name,scenario=r["scenario"],label=r["incorrect_assembly"],
                v29_warning=prev_score>=t0,v29_score=prev_score,v57_warning=bool(a[0]>=t),v57_score=float(a[0])))
    def external_metrics(key,threshold):
        a=metrics([r["label"] for r in external],[r[key] for r in external],threshold)
        a["incorrect_assembly"]=a.pop("missing")
        return a
    report["new_real_PIXIE"]=dict(v29=external_metrics("v29_score",t0),v57=external_metrics("v57_score",t),
                                  origin="16 non-overlapping release images in already studied scenarios; canonical 24 renders per model, model ID supplied; no error mask, part number, or user-supplied crop")
    write(HERE/"external-predictions.json",external);write(HERE/"evaluation.json",report)
    print("New physical set",report["new_real_PIXIE"],flush=True)
    examples(pred)

def examples(pred):
    rows=[]
    for cat in ("Elephant","Pig"):
        for k in (0,1):
            matches=[r for r in pred if r["category"]==cat and r["label"]==k]
            rows.append(min(matches,key=lambda r:r["sha256"]))
    sheet=Image.new("RGB",(440*2,240*2+32),"white")
    draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(rows):
        x=(i%2)*440; y=(i//2)*240
        with Image.open(ROOT/row["image"]) as im:
            photo=ImageOps.contain(ImageOps.exif_transpose(im).convert("RGB"),(440,185))
        if row["label"]:
            with Image.open(ROOT/row["mask"]) as truth:
                target=np.uint8(np.asarray(truth.convert("L").resize(photo.size,Image.Resampling.NEAREST))>0)
            outlines,_=cv2.findContours(target,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            rgb=np.array(photo)
            cv2.drawContours(rgb,outlines,-1,(0,230,120),2)
            photo=Image.fromarray(rgb)
        left=x+(440-photo.width)//2;top=y+25
        sheet.paste(photo,(left,top))
        if row["v57_warning"]:
            px,py=row["point"]
            px=left+px*photo.width;py=top+py*photo.height
            draw.ellipse((px-7,py-7,px+7,py+7),outline="red",width=3)
        draw.text((x+9,y+6),row["category"]+" | Real photograph | GT: "+("missing" if row["label"] else "complete"),fill="black")
        label="below warning threshold"
        if row["v57_warning"]:
            label="warning (red)"+(" | peak in annotated area" if row["peak_hits"] else " | peak outside annotated area") if row["label"] else "false warning (red)"
        draw.text((x+9,y+213),"v57: "+label,fill="black")
    draw.text((10,484),"Green outline = published missing area | MAD-Real, Zhou et al., CC BY-NC-SA 4.0 | Selected by hash",fill="black")
    sheet.save(HERE/"real-photo-examples.jpg",quality=89)

if __name__=="__main__":
    main()
