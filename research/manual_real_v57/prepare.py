"""Build a fixed annotated external evaluation set from author-published optical LEGO builds."""
import hashlib
import json
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile

import pymupdf
from PIL import Image

ROOT = Path(__file__).resolve().parent
REV = "0e6623f4b63189a9c3a7b7cf77c4ef41cf0bd191"
BASE = f"https://raw.githubusercontent.com/tobetz/LegoMicroscope/{REV}/"
PDF = "Just_Plans_and_Parts/Mikroscope_plan.pdf"
DOC = "Lego_Package/EN_Manual discovery kit.docx"
UPSTREAM = "https://github.com/tobetz/LegoMicroscope"
PAGE = BASE+PDF


def get(path):
    with urlopen(BASE + quote(path), timeout=40) as response:
        return response.read()


def region(design, box, component, step, page, note):
    return dict(design_id=design, pixels_xyxy=box, component=component, step=step,
                manual_page=page, evidence=note)


# Coordinate rectangles were drawn in the upright, resized camera photos. No model outputs used.
CASES = [
    ("low-step-4", "PDF", 31, 4, [
        region("3023",(452,238,800,459),"low-power objective",4,31,"White 1x2 plate with two studs; added to upright support in this step."),
        region("3010",(125,284,491,1060),"low-power objective",3,30,"Left white 1x4 full-height brick, four studs and visible sidewall."),
        region("3010",(859,128,1352,818),"low-power objective",3,30,"Opposite white 1x4 full-height brick with four exposed studs."),
    ]),
    ("high-step-2", "PDF", 36, 4, [
        region("3023",(341,281,604,454),"high-power objective",2,36,"Lower yellow-green 1x2 plate seen from below, single central pin and two stud sockets. Manual colour varies."),
    ]),
    ("low-later", "DOC", None, "image1.jpeg", [
        region("3022",(206,502,489,712),"low-power objective",6,33,"Left interior white 2x2 plate, four exposed studs and footprint between the long edges."),
        region("3022",(530,362,764,553),"low-power objective",6,33,"Right interior white 2x2 plate in the same subassembly."),
    ]),
    ("ocular-step-8", "PDF", 61, 6, [
        region("3009",(328,709,1055,875),"ocular",8,61,"Front 1x6 brick with six exposed studs and end seams."),
        region("3008",(974,35,1176,858),"ocular",8,61,"Right 1x8 side brick with eight exposed studs between two corners."),
    ]),
]


def save_photo(image, path):
    rgb=image.convert("RGB")
    rgb.thumbnail((1400,1400))
    clean=Image.frombytes("RGB",rgb.size,rgb.tobytes())
    clean.save(path,"PNG")
    assert not Image.open(path).getexif()
    return rgb.size


def write_json(name, data):
    (ROOT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


def main():
    out=ROOT/"photos";out.mkdir(exist_ok=True)
    raw_pdf,raw_doc=get(PDF),get(DOC)
    pdf=pymupdf.open(stream=raw_pdf,filetype="pdf")
    dataset=[]
    with ZipFile(BytesIO(raw_doc)) as book:
        for name,container,page,index,annotations in CASES:
            source=PDF if container=="PDF" else DOC
            if container=="PDF":
                ref=pdf[page-1].get_images(full=True)[index][0]
                raw=pdf.extract_image(ref)["image"]
                member=f"page {page}, image xref {ref}"
            else:
                member="word/media/"+index
                raw=book.read(member)
            path=out/(name+".png")
            with Image.open(BytesIO(raw)) as image:
                w,h=save_photo(image,path)
            regions=[]
            for row in annotations:
                a=dict(row)
                x,y,X,Y=a.pop("pixels_xyxy")
                assert 0<=x<X<=w and 0<=y<Y<=h
                a.update(bbox_xyxy=[x/w,y/h,X/w,Y/h],manual_url=PAGE+f"#page={a['manual_page']}")
                regions.append(a)
            dataset.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                source=f"{UPSTREAM}/blob/{REV}/"+quote(source),source_member=member,width=w,height=h,
                                regions=regions,role="external_evaluation_only",full_inventory_annotated=False))
    write_json("manifest.json",dict(source_project=UPSTREAM,commit=REV,manual_url=PAGE,
               license="https://creativecommons.org/licenses/by-sa/4.0/",
               photo_source_sha256={PDF:hashlib.sha256(raw_pdf).hexdigest(),DOC:hashlib.sha256(raw_doc).hexdigest()},
               observation="Physical authors' photographs of assembled subassemblies. Figures stripped of manuals, captions, and EXIF.",
               bbox_format="normalized left,top,right,bottom in original upright displayed camera photo",
               independence="One author's microscope project. Multiple pieces in a photo and related objectives are correlated.",
               photos=dataset))


if __name__=="__main__":
    main()
