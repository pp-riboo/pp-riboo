"""Fetch CC-licensed real-photo candidates from the official Google Open Images train browser."""
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from PIL import Image, ImageDraw, ImageOps
from discover import HERE, dump, get

ROOT = HERE.parent
BROWSER = "https://storage.googleapis.com/openimages/web_v7/visualizer/oidv7_data/"
S3 = "https://open-images-dataset.s3.amazonaws.com/train/"
KINDS = {"sharpener":"02ddwp","stapler":"025fsf","origami":"0drh_"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pixels(raw):
    with Image.open(io.BytesIO(raw)) as photo:
        im = ImageOps.exif_transpose(photo).convert("RGB")
        im.thumbnail((800,800), Image.Resampling.LANCZOS)
        return Image.frombytes("RGB", im.size, im.tobytes())


def sheets(rows):
    for old in HERE.glob("review-*.jpg"):
        old.unlink()
    for j in range(0,len(rows),20):
        canvas=Image.new("RGB",(1100,800),"#ddd")
        draw=ImageDraw.Draw(canvas)
        for i,row in enumerate(rows[j:j+20]):
            im=Image.open(ROOT/row["path"])
            im.thumbnail((216,168))
            x,y=i%5*220,i//5*200
            canvas.paste(im,(x+(220-im.width)//2,y))
            draw.text((x+2,y+170),f"{j+i:03d} {row['kind']} {row['id'][:7]}",fill="black")
        canvas.save(HERE/f"review-{j//20:02d}.jpg",quality=91)


def download(item):
    kind,mid,image_id=item
    record_url=BROWSER+f"all_annotations/{image_id[:3]}/{image_id}.jspb"
    ann=json.loads(get(record_url))
    credit=ann[9]
    if len(credit)<7 or not re.fullmatch(r"https?://creativecommons.org/licenses/by/(2.0|2.5|3.0|4.0)/?",credit[6]):
        return
    # Require a positive human verification or a sourced box, not a machine-only tag.
    if not any(v[0]=="/m/"+mid and v[1]==1 and v[3] in (1,2) for v in (ann[3] or [])) and not any(v[0]=="/m/"+mid for v in (ann[4] or [])):
        return
    raw=get(S3+image_id+".jpg",35_000_000)
    im=pixels(raw)
    output=HERE/"photos"/("oi-"+image_id+".png")
    im.save(output)
    return dict(id=image_id,kind=kind,label="origami" if kind=="origami" else "other",source="openimages",
                group="oi/"+sha(credit[2].lower().encode())[:12],
                path=output.relative_to(ROOT).as_posix(),sha256=sha(output.read_bytes()),raw_sha256=sha(raw),
                credit=dict(title=credit[0],author=credit[1],author_profile=credit[2],source_page=credit[4],license=credit[6],
                            image_uri=S3+image_id+".jpg",annotation_uri=record_url))


def main():
    (HERE/"photos").mkdir(exist_ok=True)
    items=[]
    for kind,mid in KINDS.items():
        url=BROWSER+f"images_selections.train.all_annotations.mid_m_{mid}.jspb"
        group=json.loads(get(url))[0][0][1][0][0]
        assert group[0]=="/m/"+mid
        items.extend((kind,mid,ident) for ident in group[1][0])
    with ThreadPoolExecutor(max_workers=9) as pool:
        rows=[r for r in pool.map(download,items) if r]
    rows.sort(key=lambda x:(x["kind"],x["id"]))
    dump(HERE/"candidates.json",rows)
    sheets(rows)
    print(Counter(r["kind"] for r in rows))


if __name__=="__main__":
    main()
