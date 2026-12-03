"""Create supervised, assembly-only training annotations from verified physical photographs."""
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
V52 = RESEARCH / "v52_photos"
# Boxes are absolute XYXY in the originals previously checked against each ship.
SHIPS = {
    "62512150": {
        "3034": (347,278,478,320), "3939": (197,392,345,465),
        "3939p91": (166,434,304,496), "3032": (237,368,359,419),
    },
    "62512161": {
        "3034": (446,211,580,262), "3939": (346,337,471,412),
        "3939p91": (330,378,463,447), "3032": (371,237,419,347),
    },
    "10220876": {
        "3034": (482,31,637,104), "3939": (290,174,440,273),
        "3939p91": (248,217,422,313),
    },
}
REASON = {
    "3001": "Two rows of four standard studs; tall brick sidewall; physically connected to a much larger DUPLO brick. Green and yellow are distinct physical instances.",
    "3034": "918 rear fin top grey plate. OMR line 117, design 3034, positioned at (0,-192,190) above the vertical tail.",
    "3939": "918 transparent yellow sloped front windscreen. OMR line 86, 3939, colour 46.",
    "3939p91": "918 blue sloped nose with Classic Space emblem. OMR line 76, 3939p91, colour 1; recorded separately from the unprinted shape.",
    "3032": "918 transparent yellow 4 by 6 cockpit roof on movable hinge. OMR line 133, 3032, colour 46. Omitted where roof colour differs.",
}

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def region(design, instance, bounds, original_box):
    x0,y0,x1,y1 = original_box
    left,top,right,bottom = bounds
    assert x0 <= left < right <= x1 and y0 <= top < bottom <= y1
    return {"design_id":design, "instance_id":instance,
            "bbox_xyxy":[round((left-x0)/(x1-x0),6),round((top-y0)/(y1-y0),6),
                         round((right-x0)/(x1-x0),6),round((bottom-y0)/(y1-y0),6)]}

def main():
    credits = {r["id"]:r for r in read(V52/"attribution.json")}
    old = {r["id"]:r for r in read(V52/"records.json")}
    photos = []
    stack = HERE/"sources/stack.png"
    w,h = Image.open(stack).size
    assert (w,h)==(1000,750)
    # Written explicitly so replay uses the original Commons credit even if scout results vary.
    photos.append({"id":"commons-stack","group":"stack-duplo","role":"train","path":"sources/stack.png",
                   "sha256":digest(stack),"author":"Anonimage","license":"CC BY-SA 4.0",
                   "license_url":"https://creativecommons.org/licenses/by-sa/4.0/",
                   "source_url":"https://commons.wikimedia.org/wiki/File:Briques_de_Lego_et_Duplo_empil%C3%A9es_.jpg",
                   "changes":"orientation normalized, resized, metadata removed; manual boxes added",
                   "regions":[region("3001","stack-yellow",(295,159,529,382),(0,0,w,h)),
                              region("3001","stack-green",(394,255,690,482),(0,0,w,h))]})
    for pid, boxes in SHIPS.items():
        record,credit = old[pid],credits[pid]
        assert credit["creator"]=="Joris"
        bounds = next(t["box"] for t in record["targets"] if t["id"]=="918")
        source = RESEARCH/record["image"]
        assert digest(source) == record["sha256"]
        path = HERE / f"sources/ship-{pid}.png"
        with Image.open(source) as image:
            crop = image.convert("RGB").crop(bounds)
            Image.frombytes("RGB",crop.size,crop.tobytes()).save(path)
        photos.append({"id":"ship-"+pid,"group":"common-photographer-918","role":"train",
                       "path":path.relative_to(HERE).as_posix(),"sha256":digest(path),
                       "source_url":credit["source"],"author":credit["creator"],"license":credit["license"],
                       "license_url":credit["license_url"],
                       "changes":"RGB ship crop; original metadata removed; manually verified part boxes",
                       "v52_original_role":record["split"],
                       "regions":[region(design,"ship918-"+design,box,bounds) for design,box in boxes.items()]})
    data={"schema":"assembled-parts-v57.1","coordinates":"normalized xyxy relative to path",
          "scope":"Training only. Three photos of set 918 share a photographer; all are grouped together as potentially the same physical ship.",
          "omr":{k:read(V52/"cad.json")["models"]["918"][k] for k in ["url","source_sha256","section"]},
          "evidence":REASON,"photos":photos}
    (HERE/"manifest.json").write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    samples=[]
    for p in photos:
        src=Image.open(HERE/p["path"])
        for r in p["regions"]:
            w,h=src.size
            x,y,u,v=r["bbox_xyxy"]
            crop=src.crop((round(x*w),round(y*h),round(u*w),round(v*h)))
            crop.thumbnail((175,110))
            panel=Image.new("RGB",(185,132),"white")
            panel.paste(crop,(2,1))
            ImageDraw.Draw(panel).text((2,112),p["id"]+"  "+r["design_id"],fill="black")
            samples.append(panel)
    sheet=Image.new("RGB",(185*3,132*((len(samples)+2)//3)),"white")
    for i,p in enumerate(samples):
        sheet.paste(p,(i%3*185,i//3*132))
    sheet.save(HERE/"regions.jpg")

if __name__=="__main__":
    main()
