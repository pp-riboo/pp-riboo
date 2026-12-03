"""Join immutable boxes with OMR flight-vehicle renders and make a label QA view."""
import json
from pathlib import Path
import hashlib
from PIL import Image, ImageDraw, ImageFont
from annotate import HERE

def read(p):return json.loads((HERE/p).read_text(encoding="utf-8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def example(row,models):
    im=Image.open(HERE.parent/row["image"]).copy()
    colors={"918":"#51e0ba","924":"#ffd46a","928":"#ff9483"}
    d=ImageDraw.Draw(im)
    for t in row["targets"]:
        if not t["known_cad"]:continue
        x,y,x2,y2=t["box"];col=colors[t["id"]]
        d.rectangle((x,y,x2,y2),outline=col,width=3)
        text="LL "+t["id"]
        d.rectangle((x,y-18,x+55,y),fill=col);d.text((x+4,y-15),text,fill="black")
    canvas=Image.new("RGB",(im.width,im.height+46),"#161a20")
    canvas.paste(im,(0,46));draw=ImageDraw.Draw(canvas)
    draw.text((12,8),"Manually annotated target boxes | LEGO Classic Space",fill="white")
    draw.text((12,25),"Real photograph 62512156. Labels for training, not model predictions.",fill="#becad7")
    canvas.save(HERE/"annotated-62512156.png")
    image=Image.new("RGB",(3*256,3*256),"white");d=ImageDraw.Draw(image)
    for x,k in enumerate(("918","924","928")):
        for y,ix in enumerate((18,36,51)):
            p=HERE.parent/models[k]["references"][ix]["path"]
            image.paste(Image.open(p),(x*256,y*256))
            d.text((x*256+5,y*256+4),k+" OMR",fill="black")
    image.save(HERE/"omr-review.jpg")

def main():
    records=read("records-boxes.json");models=read("cad.json")["models"]
    for row in records:
        for t in row["targets"]:
            if t["known_cad"]:
                links=models[t["id"]]["references"]
                assert len(links)==72
                t["templates"]=[v["path"] for v in links];t["reference"]=t["templates"][38]
    (HERE/"records.json").write_text(json.dumps(records,indent=2))
    example(next(r for r in records if r["id"]=="62512156"),models)
    (HERE/"freeze.json").write_text(json.dumps({"files":{n:sha(HERE/n) for n in [
        "records-boxes.json","records.json","cad.json","attribution.json","annotated-62512156.png"]},
        "selection":"Manual photo and CAD inspection only, no benchmark images, labels or learned scores.",
        "targets":[918,924,928],"sessions_disjoint":True},indent=2))
if __name__=="__main__":main()
