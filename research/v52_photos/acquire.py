"""Restore just the reviewed, licensed camera frames, without keeping original EXIF."""
import hashlib
import io
import json
from pathlib import Path
from urllib import parse,request
from PIL import Image,ImageOps

HERE=Path(__file__).resolve().parent
ORIGINAL={"33963475","33554926","33130400"}

def retrieve(row):
    url=row["url"] if row["id"] in ORIGINAL else row["thumb"]
    if parse.urlsplit(url).hostname not in ("upload.wikimedia.org","thumb.wikimedia.org"):
        raise ValueError("Use only the official source")
    r=request.Request(url,headers={"User-Agent":"LEGO-photo-research/1.0 (academic image research)"})
    with request.urlopen(r,timeout=35) as resp: raw=resp.read(12_000_001)
    assert len(raw)<12_000_001
    if row["id"] in ORIGINAL:
        assert hashlib.sha1(raw).hexdigest()==row["sha1"]
    with Image.open(io.BytesIO(raw)) as frame:
        frame=ImageOps.exif_transpose(frame).convert("RGB")
        frame.thumbnail((960,960),Image.Resampling.LANCZOS)
        clean=Image.frombytes("RGB",frame.size,frame.tobytes())
        data=io.BytesIO();clean.save(data,format="PNG")
        return data.getvalue()

def main():
    rows=json.loads((HERE/"records-boxes.json").read_text())
    catalog={r["id"]:r for r in json.loads((HERE/"catalog.json").read_text())}
    for r in rows:
        path=HERE/"images"/(r["id"]+".png")
        raw=path.read_bytes() if path.is_file() else retrieve(catalog[r["id"]])
        if hashlib.sha256(raw).hexdigest()!=r["sha256"]:
            raise ValueError("Source/encoding changed for "+r["id"])
        if not path.is_file():
            path.parent.mkdir(exist_ok=True);path.write_bytes(raw)
    print(len(rows),"reviewed photographs present")
if __name__=="__main__":main()
