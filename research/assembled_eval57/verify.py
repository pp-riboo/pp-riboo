"""Prepare the evaluation-only annotations of actual joined 2 x 4 bricks."""
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw

HERE=Path(__file__).resolve().parent
PHOTO=HERE/"two-brick-assemblies.png"
FILE_PAGE="https://commons.wikimedia.org/wiki/File:Lego-all-combinations-of-two_bricks.jpg"
ORIGINAL="https://upload.wikimedia.org/wikipedia/commons/8/84/Lego-all-combinations-of-two_bricks.jpg"
PIXELS=[(79,46,127,74),(289,118,338,146),(68,193,116,220),(284,189,331,217),
        (60,357,87,406),(163,360,191,410),(59,509,86,558),(264,511,290,560)]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    with Image.open(PHOTO) as src:
        im=src.convert("RGB")
        assert not src.getexif() and im.size==(802,760)
    regions=[]
    draw=ImageDraw.Draw(im)
    for i,(x,y,X,Y) in enumerate(PIXELS):
        regions.append(dict(design_id="3001",bbox_xyxy=[x,y,X,Y],
             bbox_xyxy_norm=[x/im.width,y/im.height,X/im.width,Y/im.height],
             color="red",instance=f"top-of-pair-{i+1}",manual_page=None))
        draw.rectangle((x,y,X-1,Y-1),outline=(40,236,190),width=2)
        draw.text((x,y-12),str(i+1),fill="white",stroke_width=1,stroke_fill="black")
    im.save(HERE/"reviewed.jpg",quality=90)
    doc=dict(scope="Strict external evaluation only; one photographed layout, eight manually localized top bricks. Other bricks unmarked. No published instruction page or missing labels.",
        bbox_convention="bbox_xyxy contains integer half-open source pixels; bbox_xyxy_norm gives additional normalized coordinates.",
        author="Paul Henning",date="2012-07-30",source=FILE_PAGE,original=ORIGINAL,
        original_sha256="70772f663ff93470031f60ab9dbe46ca5ed162a97652e20a680e436548eca8ab",
        license="Author expressly released original photograph into the public domain; fallback unconditional grant where that release is unavailable.",
        source_design_basis="The photographer identifies all specimens as combinations of two 4-by-2 LEGO bricks. Each annotated top brick has a distinct outer edge and eight studs. 3001 denotes the standard unprinted 2x4 brick design family; mold variants and individual color-specific element numbers are not distinguished.",
        catalog="https://www.bricklink.com/v2/catalog/catalogitem.page?P=3001",
        photos=[dict(path=PHOTO.name,project_relative_path=PHOTO.relative_to(HERE.parents[1]).as_posix(),
                    sha256=digest(PHOTO),width=im.width,height=im.height,regions=regions)])
    (HERE/"manifest.json").write_text(json.dumps(doc,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
