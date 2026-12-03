"""Fetch bounded CRC-checked ranges of new real public training-side scenes."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen
import hashlib
import io
import json
import re
import struct
import time
import xml.etree.ElementTree as ET
import zlib

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
R = HERE.parent
DEST = HERE / "photos"
MOST = "https://mostwiedzy.pl/en/open-research-data/tagged-images-with-lego-bricks,202309140833448152311-0/download"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def order(key):
    return sha(("household-pairs-5501:" + key).encode())


def build_plan():
    mobile = read(R/"alignment_v19/source/mobilebrick-index.json")
    known = read(R/"alignment_v24/source/real-records.json")
    groups = {r["sequence"]:r["split"] for r in known}
    seen = {(r["sequence"],Path(r["path"]).name) for r in known}
    photo = defaultdict(list)
    for item in mobile["rows"]:
        name = item["name"]
        if "/image/" not in name or not name.endswith(".jpg"):
            continue
        group, filename = name.split("/image/")
        if group in groups and group.startswith("train/") and (group,filename) not in seen:
            photo[group].append(name)
    rows = []
    for role, limit in (("train",36),("dev",9)):
        candidates = [g for g in photo if groups[g]==role and len(photo[g])>=3]
        for group in sorted(candidates,key=order)[:limit]:
            frames = sorted(photo[group])
            for fraction in (.11,.51,.88):
                name = frames[round((len(frames)-1)*fraction)]
                rows.append(dict(source="mobilebrick",member=name,group="mobilebrick/"+group,
                                 split=role,annotation=name.replace("/image/","/mask/")[:-4]+".png"))
    index = read(R/"real_v51_data/inventory.json")
    name_set = {r["name"] for r in index}
    existing = set(read(R/"real_v51_data/sample-selection.json")["filenames"])
    excluded_days = set(read(R/"real_v51_data/split-lock.json")["holdout_days"])
    known_train_days = {r["capture_day"] for r in read(R/"real_v51_data/train-loose.json")}
    by_day = defaultdict(list)
    for item in index:
        name = item["name"]
        m = re.fullmatch(r"photos/(\d+)/IMG_(\d{8})_(\d{6})\.jpg",name,re.I)
        if not m or m[2] in excluded_days or name in existing or item["compressed"]>4_300_000:
            continue
        xml = str(Path(name).with_suffix(".xml").as_posix())
        if xml in name_set:
            by_day[m[2]].append((name,m[3],int(m[1]),xml))
    new_days = sorted(set(by_day) - known_train_days,key=order)
    dev_days = set([day for day in new_days if len(by_day[day])>=15][:2])
    for day, dated in sorted(by_day.items()):
        # Sample different arrangements and spread across capture times, with
        # a preference for frames with several foreground items.
        windows = set()
        limit = 13 if day in dev_days else 12
        for name,clock,count,xml in sorted(dated,key=lambda t:(t[2]==1,order(t[0]))):
            window = (clock[:2],int(clock[2:4])//2)
            if window in windows:
                continue
            windows.add(window)
            rows.append(dict(source="most_household",member=name,group="most_household/"+day,
                             split="dev" if day in dev_days else "train",annotation=xml))
            if len(windows)>=limit:
                break
    for i,row in enumerate(rows):
        row["id"] = f"{i:04}"
    return rows, mobile


def ranged(url, row):
    start = row["offset"]
    size = 4096 + row["compressed"]
    for attempt in range(3):
        try:
            request = Request(url,headers={"Range":f"bytes={start}-{start+size-1}"})
            with urlopen(request, timeout=25) as response:
                assert response.status==206 and response.headers["Content-Range"].startswith(f"bytes {start}-")
                chunk = response.read(size+1)
            assert len(chunk)==size and chunk[:4]==b"PK\x03\x04"
            n,e=struct.unpack_from("<HH",chunk,26)
            compression = struct.unpack_from("<H",chunk,8)[0]
            header = 30+n+e
            assert header<=4096 and chunk[30:30+n].decode()==row["name"]
            member = chunk[header:header+row["compressed"]]
            assert compression in (0,8)
            data = zlib.decompress(member,-15) if compression==8 else member
            assert len(data)==row["size"] and zlib.crc32(data)&0xffffffff==row["crc"]
            return data
        except Exception:
            if attempt==2:
                raise
            time.sleep(attempt+1)


def get(row, indices, urls):
    marker = HERE/"staging"/(row["id"]+".json")
    if marker.exists():
        return read(marker)
    index = indices[row["source"]]
    url = urls[row["source"]]
    ann = ranged(url,index[row["annotation"]])
    rgb = ranged(url,index[row["member"]])
    with Image.open(io.BytesIO(rgb)) as image:
        w,h = image.size
        if row["source"]=="mobilebrick":
            with Image.open(io.BytesIO(ann)) as mask:
                assert mask.size==(w,h)
                box = mask.convert("L").getbbox()
                if box is None:
                    raise ValueError("Empty projection")
                boxes = [box]
        else:
            root = ET.fromstring(ann)
            if (int(root.findtext("size/width")),int(root.findtext("size/height")))!=(w,h):
                marker.write_text(json.dumps({**row,"excluded":"annotation_size_mismatch"}))
                return read(marker)
            objs = root.findall("object")
            if not objs or any((o.findtext("name") or "").strip().lower()!="lego" for o in objs):
                write(marker,{**row,"excluded":"unverified_xml_object_class"})
                return read(marker)
            boxes = []
            for obj in objs:
                box = [int(float(obj.findtext("bndbox/"+key))) for key in ("xmin","ymin","xmax","ymax")]
                boxes.append((max(0,box[0]-1), max(0,box[1]-1), min(w,box[2]+1), min(h,box[3]+1)))
        assert boxes and all(0<=x<X<=w and 0<=y<Y<=h for x,y,X,Y in boxes)
        normalized = [[x/w,y/h,X/w,Y/h] for x,y,X,Y in boxes]
        # Resize in original encoded orientation of annotations, never transpose
        # RGB alone using EXIF. The output stores pixel bytes only.
        rgb_image = image.convert("RGB")
        rgb_image.thumbnail((800,800),Image.Resampling.LANCZOS)
        clean = Image.frombytes("RGB",rgb_image.size,rgb_image.tobytes())
    png = DEST/(row["id"]+".png")
    clean.save(png)
    info = dict(**row, label="lego",path=png.relative_to(R).as_posix(),size=clean.size,
                source_sha256=sha(rgb), annotation_sha256=sha(ann),sha256=sha(png.read_bytes()),
                boxes=normalized,bbox=max(normalized,key=lambda b:(b[2]-b[0])*(b[3]-b[1])))
    write(marker,info)
    return info


def sheets(rows):
    # Keep the independent image review decoupled from any model output.
    for page in range((len(rows)+19)//20):
        sheet = Image.new("RGB",(1000,4*218),"white")
        draw = ImageDraw.Draw(sheet)
        for i,r in enumerate(rows[20*page:20*page+20]):
            x,y = i%5*200,i//5*218
            with Image.open(R/r["path"]) as im:
                im.thumbnail((198,198))
                sheet.paste(im,(x,y))
                for a,b,c,d in r["boxes"]:
                    draw.rectangle((x+a*im.width,y+b*im.height,x+c*im.width,y+d*im.height), outline="lime",width=1)
            draw.text((x+2,y+199),r["id"]+" "+r["source"],fill="black")
        sheet.save(HERE/"staging"/f"review-{page:02}.jpg",quality=87)


def main():
    if (HERE/"manifest.json").is_file():
        raise SystemExit("Completed reviewed subset. To verify, use finalize.py.")
    DEST.mkdir(exist_ok=True)
    (HERE/"staging").mkdir(exist_ok=True)
    plan,mobile = build_plan()
    dest = HERE/"selection.json"
    if dest.exists():
        assert read(dest)==plan
    else:
        write(dest,plan)
    indices = {"mobilebrick":{r["name"]:r for r in mobile["rows"]},
               "most_household":{r["name"]:r for r in read(R/"real_v51_data/inventory.json")}}
    urls = {"mobilebrick":mobile["url"],"most_household":MOST}
    print("Planned",len(plan),"new RGB and annotation pairs",flush=True)
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = [pool.submit(get,r,indices,urls) for r in plan]
        rows = []
        for i,f in enumerate(as_completed(futures),1):
            rows.append(f.result())
            if i%25==0:
                print("Acquired",i,flush=True)
    sheets(sorted((r for r in rows if "excluded" not in r),key=lambda r:r["id"]))


if __name__=="__main__":
    main()
