"""Select anonymous CC BY part photos in previously unused capture blocks."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import io
import json
import re
import struct
import sys
import zlib
from PIL import Image

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "parts_v47"
sys.path.insert(0, str(DATA))
import acquire as legacy


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def choose():
    old = read(DATA / "manifest.json")
    eligible = {r["part_id"]: r for r in old if r["domain"] == "photo"
                and r["part_id"] not in {"3022","3031","41682","99206"}}
    old_blocks = {r["source_group"] for r in old}
    records = defaultdict(list)
    # The published v47 acquisition code parses the complete, locally cached central directory.
    # Redirect its inventory summary to this experiment, leaving the parent unchanged.
    legacy.write = lambda _path, _value: None
    for row in legacy.directory():
        domain, pid, name = row["name"].split("/")
        if domain != "photos" or pid not in eligible or row["compressed"] > 650_000:
            continue
        block, original = legacy.group(row)
        if not re.fullmatch(r"photo:\d+",block) or block in old_blocks:
            continue
        if any(f"photo:{int(block.split(':')[1])+i}" in old_blocks for i in [-1,1]):
            continue
        records[pid].append(dict(row, part_id=pid, split=eligible[pid]["split"],
                                 canonical_family=eligible[pid]["canonical_family"],
                                 original_group=original, source_group=block, domain="photo"))
    chosen, taken = [], set()
    for pid in sorted(records):
        count = 0
        for row in sorted(records[pid], key=lambda v: legacy.sha(("extra52/"+v["name"]).encode())):
            block = int(row["source_group"].split(":")[1])
            if any(block+i in taken for i in [-1,0,1]):
                continue
            chosen.append(row)
            taken.add(block)
            count += 1
            if count == 2:
                break
    save(HERE/"selection.json",chosen)
    print("selected by role", {s:sum(r["split"]==s for r in chosen) for s in ["train","dev","test"]}, flush=True)


def fetch(row):
    name = row["name"]
    length = row["compressed"] + 30 + len(name.encode()) + 100
    buf = legacy.portion(row["local_offset"],length)
    assert buf[:4]==b"PK\x03\x04"
    n,e = struct.unpack_from("<HH",buf,26)
    off = 30+n+e
    payload = buf[off:off+row["compressed"]]
    raw = zlib.decompress(payload,-15) if row["method"]==8 else payload
    assert len(raw)==row["uncompressed"] and zlib.crc32(raw)&0xffffffff==row["crc32"]
    with Image.open(io.BytesIO(raw)) as im:
        im = im.convert("RGB")
        pixels = im.tobytes()
        clean = Image.frombytes("RGB",im.size,pixels)
        p = HERE/"images"/(legacy.sha(name.encode())[:20]+".png")
        clean.save(p)
    return dict(part_id=row["part_id"],canonical_family=row["canonical_family"],split=row["split"],
                domain="photo",source_member=name,source_group=row["source_group"],original_group=row["original_group"],
                pixel_sha256=legacy.sha(clean.width.to_bytes(4,"little")+clean.height.to_bytes(4,"little")+pixels),
                path=p.relative_to(HERE).as_posix(),sha256=legacy.sha(p.read_bytes()),source_sha256=legacy.sha(raw))


def get(split):
    (HERE/"images").mkdir(exist_ok=True)
    out = HERE/("additional-"+split+".json")
    if out.exists():
        raise SystemExit("already recorded")
    candidates=[r for r in read(HERE/"selection.json") if r["split"]==split]
    old={r["pixel_sha256"] for r in read(DATA/"manifest.json")}
    for p in HERE.glob("additional-*.json"):
        old.update(r["pixel_sha256"] for r in read(p))
    kept=[]
    if candidates:
        legacy.portion(candidates[0]["local_offset"],30)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in pool.map(fetch,candidates):
            if row["pixel_sha256"] not in old:
                kept.append(row)
                old.add(row["pixel_sha256"])
            if len(kept)%25==0: print(split,len(kept),flush=True)
    save(out,kept)
    print(split,"kept",len(kept),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="choose":
        choose()
    else:
        get(sys.argv[1])
