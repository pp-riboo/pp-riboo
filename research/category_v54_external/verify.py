"""Read-only integrity and provenance checks for the external category evaluation."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parent
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(name):return json.loads((HERE/name).read_text("utf-8"))

def main():
    lock=read("frozen.json")
    assert all(digest(HERE/p)==d for p,d in lock["files"].items())
    inp=read("inputs.json");labels=read("labels.json");credits=read("attribution.json")
    assert len({r['id'] for r in inp})==len(inp)==54
    assert [r['id'] for r in inp]==[r['id'] for r in labels]==[r['id'] for r in credits]
    assert dict(Counter(r['label'] for r in labels))=={'origami':18,'lego':18,'other':18}
    assert len({r['source_group'] for r in labels})==54
    for row,credit in zip(inp,credits):
        path=HERE/row['image']
        assert path.resolve().parent==(HERE/"images").resolve() and digest(path)==row["sha256"]
        assert credit["source"].startswith("https://commons.wikimedia.org/") and credit["license_url"] and credit["creator"]
        with Image.open(path) as photo:
            assert photo.mode=="RGB" and not photo.getexif() and not photo.info.get("icc_profile") and max(photo.size)<=560
    print("54 decoded images, 54 source groups, source/label and pixel checksums verified.")

if __name__=="__main__":main()
