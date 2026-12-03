"""Offline split, source, content, registration, privacy and full-frame checks."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parent
R=HERE.parent
def read(path):return json.loads(path.read_text(encoding="utf-8"))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    lock=read(HERE/"frozen.json")
    for n,h in lock["files"].items():assert sha(HERE/n)==h
    rows=read(HERE/"manifest.json")["rows"]
    sources={r["id"]:r for r in read(HERE/"attribution.json")}
    assert len(sources)==len(rows)
    groups={};files=set();pixels=set();origins=set()
    for r in rows:
        source=sources[r["id"]]
        assert r["negative_bbox"]==r["bbox"] and all(0<=v<=1 for v in r["bbox"])
        assert groups.setdefault(r["group"],r["split"])==r["split"]
        origin=(source["source"],source["camera_file"])
        assert origin not in origins;origins.add(origin)
        assert source["license"]=="apache-2.0" and source["positive_frame"]!=source["negative_frame"]
        assert source["negative_frame"]>source["positive_frame"]
        assert r["fixed_camera_check"]["median_static_shift_pixels"]<=1.5
        size=None
        for key in ("positive","negative"):
            path=(R/r[key]).resolve();assert path.is_relative_to(HERE/"photos") and sha(path)==r[key+"_sha256"]
            assert path not in files;files.add(path)
            with Image.open(path) as im:
                assert im.mode=="RGB" and not im.info and len(im.getexif())==0
                h=hashlib.sha256(im.tobytes()).hexdigest()
                assert h not in pixels; pixels.add(h)
                if size:assert size==im.size
                size=im.size
    assert set((HERE/"photos").glob("*.png"))==files
    print("Verified",len(rows),"camera event pairs,",len(groups),"publishers, and",len(files),"pixel-only RGB photos")

if __name__=="__main__":main()
