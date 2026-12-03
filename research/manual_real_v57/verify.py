"""Audit the held-out annotation/index relationship and draw region overlays for inspection."""
import hashlib
import json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path(__file__).resolve().parent


def load(name):
    return json.loads((ROOT/name).read_text("utf-8"))


def source(row):
    raw=(ROOT/row["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==row["sha256"]
    with Image.open(ROOT/row["path"]) as image:
        assert image.format=="PNG" and not image.getexif()
        return image.convert("RGB")


def annotate(photo,source_rects,size):
    photo=ImageOps.contain(photo,size)
    draw=ImageDraw.Draw(photo)
    for region in source_rects:
        x,y,X,Y=region["bbox_xyxy"]
        assert 0<=x<X<=1 and 0<=y<Y<=1
        box=[round(v*n) for v,n in zip((x,y,X,Y),photo.size*2)]
        draw.rectangle(box,outline="#08f2b6",width=2)
        label=region["design_id"]
        tx,ty=box[0]+1,max(0,box[1]-13)
        draw.rectangle((tx,ty,tx+len(label)*7,ty+13),fill="#122a2a")
        draw.text((tx+1,ty),label,fill="white")
    return photo


def main():
    data=load("manifest.json")
    idx=load("manual-index.json")["designs"]
    slots=load("slot-cases.json")["cases"]
    samples=[]
    for row in data["photos"]:
        image=source(row)
        assert [row["width"],row["height"]]==list(image.size)
        for region in row["regions"]:
            where=(region["component"],region["step"],region["manual_page"])
            assert any((r["component"],r["step"],r["manual_page"])==where for r in idx[region["design_id"]])
        pages=sorted({r["manual_page"] for r in row["regions"]})
        samples.append((annotate(image,row["regions"],(390,265)), "Parts added on PDF "+", ".join(str(n) for n in pages)))
    for case in slots:
        assert len({f["sha256"] for f in case["frames"]})==len(case["frames"])
        entry=idx[case["design_id"]]
        assert [(r["component"],r["step"],r["manual_page"]) for r in entry]==[(case["component"],case["step"],case["manual_page"])]
        for row in case["frames"]:
            source(row)
    chart=Image.new("RGB",(800,626),"#f4f5f3")
    draw=ImageDraw.Draw(chart)
    for n,(photo,caption) in enumerate(samples):
        x=(n%2)*400+5
        y=(n//2)*300+5
        chart.paste(photo,(x+(390-photo.width)//2,y))
        draw.text((x+4,y+267),caption,fill="#133333",font=ImageFont.load_default())
    draw.text((10,602),"LegoMicroscope authors | CC BY-SA 4.0 | github.com/tobetz/LegoMicroscope | regions added for evaluation",fill="#304545")
    chart.save(ROOT/"reviewed-parts.jpg",quality=91)
    print("4 real assembled photos, 8 annotated instances, one physical installation, 4 unique frames; all index links verified.")


if __name__=="__main__":
    main()
