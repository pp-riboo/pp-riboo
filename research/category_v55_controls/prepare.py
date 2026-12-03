"""Prepare real training/development controls from previously assigned source splits."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import time
import urllib.request
import zlib

from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent
PRIOR = RESEARCH / "sources_v49"
BASE = "https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/"
VOLUMES = ["ycbv_train_real.z01", "ycbv_train_real.zip"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def stable(value):
    return hashlib.sha256(value.encode()).hexdigest()


def ranged(volume, start, end):
    if volume not in VOLUMES or not 0 <= start <= end < start + 1600000:
        raise ValueError("Invalid public train archive range")
    request = urllib.request.Request(BASE + volume + f"?part55={start}", headers={
        "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
    for trial in range(3):
        try:
            with urllib.request.urlopen(request, timeout=35) as response:
                assert response.status == 206
                assert response.headers["Content-Range"].startswith(f"bytes {start}-{end}/")
                data = response.read(end - start + 2)
            assert len(data) == end - start + 1
            return data
        except OSError:
            if trial == 2:
                raise
            time.sleep(1 + trial)


def rgb_entries(chunk):
    """Bounded windows on the ZIP64 central directory; keep only complete RGB entries."""
    cursor = 0
    while (cursor := chunk.find(b"PK\x01\x02", cursor)) >= 0 and cursor + 46 <= len(chunk):
        header = struct.unpack_from("<4s6H3L5H2L", chunk, cursor)
        nl, el, cl = header[10:13]
        p = cursor + 46
        cursor = p + nl + el + cl
        if cursor > len(chunk):
            break
        name = chunk[p:p+nl].decode()
        if not re.fullmatch(r"train_real/\d{6}/rgb/\d{6}\.png", name):
            continue
        fields = [header[9], header[8], header[16], header[13]]
        extra = chunk[p+nl:p+nl+el]
        i = 0
        while i + 4 <= len(extra):
            kind, n = struct.unpack_from("<2H", extra, i)
            block = extra[i+4:i+4+n]
            i += 4+n
            if kind == 1:
                k = 0
                for j, width in enumerate((8,8,8,4)):
                    if fields[j] == (0xffff if j == 3 else 0xffffffff):
                        fields[j] = int.from_bytes(block[k:k+width], "little")
                        k += width
        yield dict(member=name, crc=header[7], method=header[4], raw_size=fields[0],
                   size=fields[1], offset=fields[2], disk=fields[3])


def ycb_selection():
    sizes = {v["path"]: v["size"] for v in read(PRIOR / "ycbv-tree.json")}
    size = sizes[VOLUMES[-1]]
    tail = ranged(VOLUMES[-1], size-65557, size-1)
    pos = tail.rfind(b"PK\x05\x06")
    header = struct.unpack_from("<4s4H2LH", tail, pos)
    start, length = header[6], header[5]
    if tail[pos-20:pos-16] == b"PK\x06\x07":
        _, disk, offset, _ = struct.unpack_from("<4sLQL", tail, pos-20)
        raw = ranged(VOLUMES[disk], offset, offset+55)
        zip64 = struct.unpack("<4sQ2H2L4Q",raw)
        assert zip64[5] == 1
        start, length = zip64[9], zip64[8]
    width = 900000
    indexes = [start + (length-width) * j // 23 for j in range(1,24)]
    by_scene = defaultdict(list)
    def scan(offset):
        return list(rgb_entries(ranged(VOLUMES[1], offset, offset+width-1)))
    with ThreadPoolExecutor(max_workers=5) as pool:
        for entries in pool.map(scan,indexes):
            for entry in entries:
                scene = entry["member"].split("/")[1]
                if int(scene) > 3:
                    by_scene[scene].append(entry)
    chosen = []
    for i,scene in enumerate(sorted(by_scene, key=stable)):
        group = sorted({x["member"]:x for x in by_scene[scene]}.values(),key=lambda x:x["member"])
        if len(group) < 50:
            continue
        for j in range(3):
            row = group[(len(group)-1)*j//2].copy()
            row.update(scene=scene, split="dev" if i%5 == 0 else "train")
            chosen.append(row)
    return chosen


def clean_image(im, dest):
    # A fresh pixel-only RGB image discards original EXIF, profiles, and text chunks.
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((768,768), Image.Resampling.LANCZOS)
    Image.frombytes("RGB", im.size, im.tobytes()).save(dest)


def get_scene(row):
    scene, stem = row["scene"], Path(row["member"]).stem
    ident = f"y{scene}-{stem}"
    image_file = HERE / "photos" / (ident+".png")
    if not image_file.exists():
        offset, size, volume = row["offset"], row["size"], VOLUMES[row["disk"]]
        # Individual PNG members and their local header fit a single bounded range.
        raw = ranged(volume, offset, offset+size+511)
        h = struct.unpack_from("<4s5H3L2H", raw)
        assert h[0] == b"PK\x03\x04"
        pos = 30+h[9]+h[10]
        data = raw[pos:pos+size]
        assert len(data)==size and row["method"] in (0,8)
        if row["method"] == 8:
            data=zlib.decompress(data,-15)
        assert len(data)==row["raw_size"] and zlib.crc32(data)==row["crc"]
        with Image.open(io.BytesIO(data)) as im:
            clean_image(im, image_file)
    return dict(id=ident, path=image_file.relative_to(RESEARCH).as_posix(),label="other",
                source="ycbv",group=f"ycbv/{scene}",split=row["split"],crop=None,
                source_member=row["member"],source_crc32=row["crc"])


def ycb():
    index = HERE/"ycb-selection.json"
    if not index.exists():
        save(index,ycb_selection())
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows=list(pool.map(get_scene,read(index)))
    save(HERE/"ycb-candidates.json",rows)
    return rows


def origami():
    prior={r["path"] for r in read(RESEARCH/"category_v54/manifest.json")["rows"]}
    base="domain_expansion/origami/extracted/"
    rows=read(RESEARCH/"vision_finetune/results/origami/split.json")
    chosen=[]
    for role,split,n in [("fit","train",112),("development","dev",38)]:
        group_seen=set()
        for row in sorted((x for x in rows if x["role"]==role), key=lambda v:stable(v["path"])):
            source=base+row["path"]
            group="structural/"+str(row["model_id"])
            if source in prior or group in group_seen:
                continue
            group_seen.add(group)
            ident="p"+row["sha256"][:10]
            dest=HERE/"photos"/(ident+".png")
            with Image.open(RESEARCH/source) as im:
                clean_image(im,dest)
            chosen.append(dict(id=ident,path=dest.relative_to(RESEARCH).as_posix(),
                label="origami",source="structural",group=group,split=split,crop=None,
                source_sha256=row["sha256"]))
            if len(group_seen)>=n:
                break
    save(HERE/"origami-candidates.json",chosen)
    return chosen


def sheets(rows,kind):
    for start in range(0,len(rows),20):
        chunk=rows[start:start+20]
        canvas=Image.new("RGB",(1000,760),"#eee")
        draw=ImageDraw.Draw(canvas)
        for i,row in enumerate(chunk):
            im=Image.open(RESEARCH/row["path"])
            im.thumbnail((194,160))
            x,y=i%5*200,i//5*190
            canvas.paste(im,(x+(200-im.width)//2,y))
            draw.text((x+4,y+162),f"{start+i:03d} {row['id']}",fill="black")
        canvas.save(HERE/f"{kind}-review-{start//20:02d}.jpg",quality=88)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("source",choices=["ycb","origami"])
    args=parser.parse_args()
    (HERE/"photos").mkdir(exist_ok=True)
    rows=ycb() if args.source=="ycb" else origami()
    sheets(rows,args.source)
    print(Counter(x["split"] for x in rows),len(set(x["group"] for x in rows)))


if __name__=="__main__":
    main()
