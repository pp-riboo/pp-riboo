"""Visualize verified whole-photo matches; independent labels are only used for scoring."""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent


def panel(photo, frame, version):
    image = ImageOps.contain(photo.convert("RGB"), (480,350))
    draw = ImageDraw.Draw(image)
    key = "v57-sam-candidate" if version == "v57" else "v58-expanded-candidate"
    result = frame["outputs"][key]
    pairs = result["correct_pairs"]
    for i, region in enumerate(frame["regions"]):
        x,y,X,Y = region["bbox_xyxy_norm"]
        verified = str(i) in pairs
        box = (x*image.width,y*image.height,X*image.width,Y*image.height)
        draw.rectangle(box,outline=("#21e99d" if verified else "#ffc654"),width=2)
    panel = Image.new("RGB",(495,405),"#f6f5f0")
    panel.paste(image,((495-image.width)//2,19+(350-image.height)//2))
    ImageDraw.Draw(panel).text((12,378), f"{version}    correct part + position: {len(pairs)} / {len(frame['regions'])}",fill="#171820")
    return panel


def main():
    sheet = Image.new("RGB",(990,1286),"#f6f5f0")
    data = [("new-photographer",HERE.parent/"assembled_photos58",0),("actual-manual",HERE,0),
            ("previous-manual",HERE.parent/"manual_real_v57",1)]
    for line,(dataset,parent,index) in enumerate(data):
        frame = json.loads((HERE/f"{dataset}-results.json").read_text(encoding="utf8"))["frames"][index]
        with Image.open(parent/frame["photo"]) as im:
            for col,version in enumerate(("v57","v58")):
                sheet.paste(panel(im,frame,version),(495*col,line*405))
    draw = ImageDraw.Draw(sheet)
    draw.text((14,1218),"Verified parts: green = identified and localized. Yellow = missed. Last row: prior microscope photo, part 3023.",fill="#171820")
    draw.text((14,1242),"Photos: Leif Jørgensen / Wikimedia Commons and LegoMicroscope contributors. CC BY-SA 4.0.",fill="#171820")
    sheet.save(HERE/"real-assembly-comparison.jpg",quality=92)


if __name__ == "__main__":
    main()
